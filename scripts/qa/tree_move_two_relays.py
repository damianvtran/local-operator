#!/usr/bin/env python3
"""Real-path rig: ``lop sessions move`` carries a whole subagent TREE between two relays.

Usage (from the worktree root)::

    .venv/bin/python scripts/qa/tree_move_two_relays.py [--only move,queue,live-hub,…]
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
``large``   67 small settled children, 65 in the roster (the other 2 have an origin record
            and a ledger receipt in the parent dir), moved for real; digests compared.
``short-roster``   68 direct children, 3 in the roster: all move with equal digests, the
            other 65 are ids in the JSON ``subagents.unlisted`` and ONE count line in the
            text preview and receipt; one of them opens by id (``lop exec --resume``) on B.
``imposter``   the roster names another session: one whose records name a different parent
            (refused, nothing changes, named), one with no parent record (stays, named).
``damaged-roster``   an unparseable roster: refused, nothing changes.
``live-hub``   a scripted model inside the running parent calls the REAL ``hub`` (list, peek,
            resume) and ``wait`` on the old job id: the resumed run's result, one job row.
            An unmoved control tree does the same on A first.
``queue``   a child launched by the real ``task`` tool is inside a bash call: refused without
            ``--queue``; with it the move waits, the job is recorded completed, and a child
            that stays is named in the queue receipt.
``lost-rollback``   B fails after staging every member and its first rollback message is
            dropped (REQUIRED to have been sent): A unlocks with no relay restart and B's
            copies go.
``crash-leftovers``   KNOWN-DEFERRED: B's relay is killed with the tree staged, before it
            sends anything. A unlocks while B is down and a retry works (both required);
            the deferred defect is that B's 7-day sweep keeps abandoned child copies.
``second-hop``   a tree that arrived on B moves again: back to A, and on to a third device C.
``nested-resumed``   the root resumes a grandchild (real ``hub`` tool) after its lead
            settled, then the tree moves.
``lead-gone``   ``lop sessions cleanup`` removes the settled lead; the nested child still
            moves, whether or not the root's roster lists it.
``round-trip``   such a tree goes A -> B -> A and every remaining member opens by id; also
            with a lead that stayed on A because B already had a session with its id.
``torn-registry``   one broken line in the lineage registry: a tree is refused before
            anything changes, naming the file and line; deleting that line lets the same
            move through. A childless session moves while the line is still there.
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
   ``subagents.unlisted`` (ids, or rows with ``session_id``) is what the unlisted cases read.
4. The capability is advertised in ``wire.LINK_CAPABILITIES``.
5. Settled children look like real ones: their lane receipt is WITHDRAWN on settle
   (``harness/subagent.py``), so only the stopped child carries a ledger receipt; the
   tree is discoverable through the parent's roster (absolute ``session_dir``), and
   every child has ``origin.json`` = ``subagent`` with ``parent=<launcher id>``.
6. ``live-hub`` and ``queue`` load :data:`SCRIPTED_MODEL` through ``sitecustomize`` on
   ``PYTHONPATH``: it wraps ``MockClient.stream``. ``lost-rollback`` wraps
   ``tree_move.write_roster`` and ``LinkTransport.ask`` in B's relay.

ISOLATION (AGENTS.md "Isolating a run"). This orchestrator never imports
``local_operator``: every product call is a subprocess with ``env`` built from scratch
(HOME, LOCAL_OPERATOR_CONFIG_DIR, cwd all under :func:`rig_root`; no
``LOP_*`` / ``CMUX_*`` inherited). Every long-lived child starts its own process group;
teardown kills each group by exact pgid and then sweeps any process carrying this run's
unguessable owner stamp (``/proc/<pid>/environ``), so a runtime a resume spawned dies too.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import re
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from smoke_team_session_upgrade import (  # noqa: E402
    OWNER_ENV,
    owned_processes,
    reap_owned,
)
from smoke_wheel import _free_loopback_port, _reap, _tail  # noqa: E402

PYTHON = REPO / ".venv" / "bin" / "python"
LOP = REPO / ".venv" / "bin" / "lop"
TIMEOUT = 120
TREE_CAP = "session-move-tree-v1"  # == wire.SESSION_MOVE_TREE_V1 / tree_move.TREE_MOVE_CAPABILITY


class RigError(Exception):
    pass


class KnownDeferred(RigError):
    """The ONE defect a case is allowed to show; anything else it raises still fails."""


def require(cond: Any, detail: str) -> None:
    if not cond:
        raise RigError(detail)


def until(
    label: str, check: Callable[[], Any], timeout: float = TIMEOUT, interval: float = 0.2
) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(interval)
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


#: How long A may take to unlock a move whose rollback never arrived.
UNLOCK_WAIT = 90

#: B fails after EVERY member is staged and before ``ready``, and the rollback frame it
#: sends is lost. ``write_roster`` is the last tree step before ``ready.json``. The frame is
#: dropped at the transport, so it is lost however the product decides to send it.
LOST_ROLLBACK_SHIM = """
import os, signal, sys
from local_operator.network import mobility as _mob, tree_move as _tree
def _say(text):
    print("RIG-LOST " + text, file=sys.stderr, flush=True)
_dropped = []
def _write_roster(staging, roster):
    _say("failed staging=" + ",".join(sorted(p.name for p in staging.parent.iterdir())))
    if VARIANT == "unsent":
        os.kill(os.getpid(), signal.SIGKILL)
    raise OSError("rig: injected failure between staging and ready")
_real_ask = _mob.LinkTransport.ask
def _ask(self, frame, **kwargs):
    if frame.get("phase") != "rollback":
        return _real_ask(self, frame, **kwargs)
    if not _dropped:
        _dropped.append(1)
        _say("dropped rollback")
        raise _mob.Moved("unreachable", "rig: the rollback was lost")
    answer = _real_ask(self, frame, **kwargs)
    _say("delivered rollback")
    return answer
_tree.write_roster, _mob.LinkTransport.ask = _write_roster, _ask
_say("armed")
"""

#: ``sitecustomize`` for a product process: the mock provider (``--hosting test``) also
#: follows two markers. ``[[rig-calls:<b64 json>]]`` issues those tool calls one per step,
#: so the REAL tools run inside a REAL turn; ``[[rig-say:TEXT]]`` is the final answer. All
#: other text, ``[bash:N]`` included, stays with the product's own mock.
SCRIPTED_MODEL = r"""
import base64, importlib.util, json, re, sys
_TARGET = "local_operator.providers.clients"

def _patch(mod):
    real = mod.MockClient.stream
    async def stream(self, request, *args, **kwargs):
        msgs = [m for m in request.wire_messages() if not getattr(m, "_ephemeral", False)]
        talk = ("user", "assistant", "system")
        users = [i for i, m in enumerate(msgs) if m.role == "user"]
        asked = [i for i in users if "[[rig-calls:" in msgs[i].text]
        # The newest user message that carries a marker, not simply the newest one: the
        # runtime can add a session-state message after the prompt.
        said = [i for i in users if "[[rig-say:" in msgs[i].text]
        last = msgs[said[-1]].text if said else ""
        ran = bool(said) and any(m.role not in talk for m in msgs[said[-1] + 1:])
        usage = mod.Usage(input_tokens=10, output_tokens=5)
        if asked:
            raw = re.search(r"\[\[rig-calls:([A-Za-z0-9+/=]+)\]\]", msgs[asked[-1]].text).group(1)
            calls = json.loads(base64.b64decode(raw))
            done = sum(1 for m in msgs[asked[-1] + 1:] if m.role not in talk)
            yield mod.StreamStartEvent(response_id="rig")
            if done < len(calls):
                call = calls[done]
                cid = f"rig_{asked[-1]}_{done}"
                yield mod.StreamToolCallDelta(index=0, id=cid, name=call["name"])
                yield mod.StreamToolCallDelta(index=0, argument_delta=json.dumps(call["args"]))
            else:
                yield mod.StreamTextDelta(delta="RIG-SCRIPT-DONE")
            yield mod.StreamUsageEvent(usage=usage)
            why = "toolUse" if done < len(calls) else "stop"
            yield mod.StreamEndEvent(stop_reason=why, usage=usage)
            return
        say = re.search(r"\[\[rig-say:([^\]]+)\]\]", last)
        if say and (ran or "[bash:" not in last):  # a bash step runs first (product mock)
            yield mod.StreamStartEvent(response_id="rig")
            yield mod.StreamTextDelta(delta=say.group(1))
            yield mod.StreamUsageEvent(usage=usage)
            yield mod.StreamEndEvent(stop_reason="stop", usage=usage)
            return
        async for event in real(self, request, *args, **kwargs):
            yield event
    mod.MockClient.stream = stream

class _Finder:
    def find_spec(self, name, path=None, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module
        def exec_module(module):
            run(module)
            _patch(module)
        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, _Finder())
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
        self.network_id = ""
        #: Staging folders an EARLIER scenario left; reported there, not blamed on the next.
        self.old_residue: set[str] = set()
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
            # ``auto``: the scripted model's tool calls (hub, task, bash) have nobody to
            # approve them; approvals are not what this rig tests.
            "values:\n  hosting: test\n  model_name: mock-model\n  tool_approval_mode: auto\n"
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


def pair(a: Device, b: Device, name: str = "treelab") -> None:
    """Real ceremony: init on A, invite, automated join on B, A confirms the code."""
    net = json.loads(a.lop("network", "init", name, "--no-start", "--json").stdout)
    a.device_id = net["device_id"]
    a.network_id = str(net.get("network_id") or net.get("network") or name)
    a.start_relay()
    add_device(a, b)


def add_device(a: Device, b: Device) -> None:
    """Invite ``b`` into A's network, confirm the code, and give it exactly NODE_RIGHTS."""
    # ``drive`` like a real node; its row on A is then narrowed/widened to exactly
    # NODE_RIGHTS below. (A forward move needs no right on B, so B grants nothing.)
    invite = json.loads(
        a.lop(
            "network",
            "invite",
            "--network",
            a.network_id,
            "--role",
            "drive",
            "--no-credential-offers",
            "--json",
        ).stdout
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
            f"device-{b.name.lower()}",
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
    b.network_id = a.network_id
    b.start_relay()
    grant_node_rights(a, b)
    until("the inviter sees the new peer", lambda: sees(a, b))
    print(f"MESH paired: {a.name}={a.device_id} {b.name}={b.device_id} network={a.network_id}")


def sees(dev: Device, peer: Device) -> bool:
    return peer.device_id in dev.lop("network", "peers", "--json", ok=False).stdout


def grant_node_rights(a: Device, b: Device) -> None:
    """Set ``b``'s row on ``a`` to exactly NODE_RIGHTS: what a pull FROM ``a`` needs."""
    # Every pull frame is authorised on the SOURCE against the destination's member
    # row, so B's row on A is set to EXACTLY the rights a real node holds there. If
    # the tree move needs anything else, the move refuses and that is a finding.
    row = json.loads(
        a.lop(
            "network", "member", "grant", a.network_id, b.device_id, *NODE_RIGHTS, "--json"
        ).stdout
    )
    extra = sorted(set(row.get("capabilities") or []) - set(NODE_RIGHTS))
    if extra:
        row = json.loads(
            a.lop("network", "member", "revoke", a.network_id, b.device_id, *extra, "--json").stdout
        )
    held = sorted(row.get("capabilities") or [])
    require(
        held == sorted(NODE_RIGHTS),
        f"{b.name}'s row on {a.name} is {held}, wanted {sorted(NODE_RIGHTS)}",
    )
    print(f"{b.name}'s rights on {a.name}: {held} (revoked: {extra})")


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
from local_operator.guardrails.provenance import read_lineage
from local_operator.harness.comms import SubagentComms
from local_operator.harness.jobs import AsyncJob
from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
from local_operator.session import subagent_ledger as ledger
from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR, read_roster_sidecar
from local_operator.session.session import (
    _compact_subagent_record,
    _subagent_job_row,
    _write_roster_sidecar_if_changed,
)
from tests.unit.harness.test_comms import FakeChild, FakeJobs, FakeParent

spec = json.loads(sys.argv[1])
sessions = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]) / "sessions"
parent = spec["parent"]
jobs = FakeJobs()
comms = SubagentComms(FakeParent(jobs))
job_rows = []
import shutil

def team_id(name):
    from local_operator.teams import TeamRegistry
    return str(TeamRegistry(sessions.parent).get_team_by_name(name).id)

for child in spec["children"]:
    cdir = sessions / child["id"]
    if child.get("clone_from"):
        # Cheap synthetic child for the LARGE tree: a real exec session's bytes under
        # a fresh id (locks and run-scoped sidecars are not copied).
        shutil.copytree(sessions / child["clone_from"], cdir,
                        ignore=shutil.ignore_patterns(".*", "tail-anchor.v1.json",
                                                      "origin.json"))
    # The launcher's own writer and shape (harness/subagent.py).
    if child.get("marked", True):
        mark_session_origin(cdir, ORIGIN_SUBAGENT, label=child["label"], agent=child["role"],
                            parent=child["launched_by"])
    if child["big_mb"]:
        pad = cdir / "scratchpad"; pad.mkdir(exist_ok=True)
        with open(pad / "dataset.bin", "wb") as fh:
            for _ in range(child["big_mb"]):
                fh.write(os.urandom(1024 * 1024))
        (pad / "notes.md").write_text("findings\n", encoding="utf-8")
    jid = child["job_id"]
    if child.get("no_transcript"):
        (cdir / "transcript.jsonl").unlink()
    if not child.get("in_roster", True):
        # Roster-less child: its own records are the only proof of who started it.
        # ``receipt`` adds the ledger receipt in the PARENT's directory some have too.
        if child.get("receipt"):
            ledger.write_stop_receipt(sessions / parent, ledger.build_stop_payload(
                job_id=jid, label=child["label"], child_session_id=child["id"],
                parent_session_id=parent, deliberate=True, actor="parent",
                mechanism="hub-cancel", reason="receipt-only child"))
        continue
    jobs.add(jid, status="running")
    comms.record_launch(jid, child["label"], prompt=f"Do the {child['label']} work.",
                        launch_message_id=f"subagent-launch:{jid}",
                        # What a real launch records (harness/subagent.py). Without the
                        # role a resume starts a generic ``task`` child.
                        agent_role=child["role"], depth=2 if child["parent_job"] else 1,
                        team_name=child.get("team", ""),
                        team_lineage=(team_id(child["team"]),) if child.get("team") else (),
                        **({"parent_job_id": child["parent_job"]} if child["parent_job"] else {}))
    comms.attach(jid, FakeChild(), cdir)
    comms.record_outcome(jid, child["outcome"])
    comms.detach(jid)
    jobs.jobs[jid].status = child["outcome"]
    now = time.time()
    job_rows.append(_subagent_job_row(AsyncJob(
        id=jid, type="task", status=child["outcome"], label=child["label"],
        start_time=now - 60, started_at=now - 60, settled_at=now - 5,
        # As a real launch records them. ``logical_id`` is the child's ABSOLUTE folder and
        # is what folds a resumed run into the old row, so the destination has to rewrite
        # it like the records' ``session_dir``. Left null, even an unmoved tree fails.
        logical_id=str(cdir), agent_role=child["role"], model_label="test/mock-model")))
    if child["outcome"] == "cancelled":
        # A deliberate stop leaves its receipt in the CHILD dir naming the child.
        ledger.write_stop_receipt(cdir, ledger.build_stop_payload(
            job_id=jid, label=child["label"], child_session_id=child["id"],
            parent_session_id=child["launched_by"], deliberate=True, actor="parent",
            mechanism="hub-cancel", reason="no longer needed"))
records = [_compact_subagent_record(r) for r in comms.snapshot()]
payload = {"version": 1, "generation": 1, "jobs": job_rows, "records": records, "accounting": []}
path = sessions / parent / SUBAGENT_ROSTER_SIDECAR
_write_roster_sidecar_if_changed(path, payload, None)
back = read_roster_sidecar(path)
expected = sum(1 for c in spec["children"] if c.get("in_roster", True))
assert back and len(back["records"]) == expected, (len(back["records"]), expected)
# Membership is decided by the child's OWN records, so prove both were really written.
rows = read_lineage(sessions.parent, strict=True)
for c in spec["children"]:
    marker = sessions / c["id"] / "origin.json"
    if not c.get("marked", True):
        assert not marker.exists() and c["id"] not in rows, c["id"]
        continue
    assert json.loads(marker.read_text())["parent"] == c["launched_by"], c["id"]
    assert rows[c["id"]]["parent"] == c["launched_by"], c["id"]
print(json.dumps({"roster": str(path), "records": len(back["records"])}))
"""


def seed_tree(dev: Device, tag: str, big_mb: int, nested_in_roster: bool = True) -> dict[str, Any]:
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
            "in_roster": nested_in_roster,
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


def seed_wide_tree(
    dev: Device,
    tag: str,
    n_children: int,
    n_roster: int,
    receipts: bool = False,
    extra: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """``n_children`` small DIRECT children, the first ``n_roster`` of them in the roster.

    Every child has real origin records naming the parent (checked by ``SEED``).
    ``receipts`` also gives each unlisted child a ledger receipt in the parent's folder.
    ``extra`` rows override the defaults, for a child that is deliberately odd; they are
    returned under ``children`` but are NOT ``members``.
    """
    parent = exec_session(dev, f"[{tag}] parent: coordinate a wide fan-out")
    template = exec_session(dev, f"[{tag}] child template")
    ids = [template] + [secrets.token_hex(6) for _ in range(n_children - 1)]

    def row(i: int, sid: str) -> dict[str, Any]:
        return {
            "key": f"c{i:02d}",
            "label": f"worker-{i:02d}",
            "role": "task",
            "outcome": "completed",
            "big_mb": 0,
            "launched_by": parent,
            "parent_job": None,
            "id": sid,
            "job_id": f"job-{tag}-{i:02d}",
            "clone_from": template if sid != template else "",
            "in_roster": i < n_roster,
            "receipt": receipts,
        }

    children = [row(i, sid) for i, sid in enumerate(ids)]
    odd = [
        {**row(n_children + i, secrets.token_hex(6)), "in_roster": True, **over}
        for i, over in enumerate(extra or [])
    ]
    seeded = dev.py(
        SEED,
        # The template is cloned from first, so odd children precede nothing they need.
        json.dumps({"parent": parent, "children": children + odd}),
        extra_env={"PYTHONPATH": str(REPO)},
    )
    print(
        f"[{dev.name}] seeded wide tree {tag}: parent={parent} children={len(children)} "
        f"odd={len(odd)} roster_records={seeded['records']}"
    )
    return {
        "parent": parent,
        "children": {c["key"]: c for c in children + odd},
        "members": [parent] + ids,
        "unlisted": [c["id"] for c in children if not c["in_roster"]],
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
    names = {p.name for p in staging.iterdir()} if staging.is_dir() else set()
    return sorted(names - dev.old_residue)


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
def desktop_server(
    dev: Device, extra_env: dict[str, str] | None = None
) -> Iterator[tuple[int, str]]:
    port, token = _free_loopback_port(), secrets.token_urlsafe(32)
    proc = dev.spawn(
        "serve",
        [str(LOP), "serve", "--host", "127.0.0.1", "--port", str(port)],
        {"LOCAL_OPERATOR_DESKTOP_TOKEN": token, **(extra_env or {})},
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

    # The shape a naive parent check would refuse: the ROOT's roster lists the grandchild,
    # whose own record names its lead.
    nested, lead = tree["children"]["nested"]["id"], tree["children"]["lead"]["id"]
    listed = {Path(r["session_dir"]).name for r in roster_of(a, tree["parent"])["records"]}
    named = json.loads((a.sessions / nested / "origin.json").read_text())["parent"]
    print(
        f"  root roster lists nested={nested in listed}; its own record names lead={named == lead}"
    )
    require(nested in listed and named == lead, "the nested child is not seeded as real ones are")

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
    open_by_id(b, nested)
    hub_resume_on(b, tree, "nested")


def each_half(halves: dict[str, Callable[[], None]]) -> None:
    """Run independent halves of a case; one failing never hides the other's result."""
    failures = []
    for name, half in halves.items():
        try:
            half()
            print(f"  {name}: PASS")
        except RigError as err:
            print(f"  {name}: FAIL {err}")
            failures.append(f"{name}: {str(err).splitlines()[0]}")
    require(not failures, "; ".join(failures))


def compare_tree(tree: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> None:
    """Every member's travelled bytes equal, reported as a count (wide trees)."""
    bad = [
        s
        for s in tree["members"]
        if not before.get(s) or not after.get(s) or before[s]["digest"] != after[s]["digest"]
    ]
    total = len(tree["members"])
    print(f"  digests compared on both sides: {total - len(bad)}/{total} equal")
    require(not bad, f"{len(bad)} member digests differ or are missing on B, e.g. {bad[:3]}")


def require_unlisted(label: str, body: dict[str, Any], expected: list[str]) -> None:
    """The JSON ``subagents`` block names every child the roster cannot show."""
    block = body.get("subagents")
    if not isinstance(block, dict):
        raise RigError(f"{label}: no JSON 'subagents' block")
    rows = block.get("unlisted")
    got = {str(r.get("session_id") if isinstance(r, dict) else r) for r in rows or []}
    print(f"  {label}: subagents.unlisted names {len(got & set(expected))}/{len(expected)}")
    require(
        got == set(expected),
        f"{label}: subagents.unlisted has {len(got)} ids, wanted {len(expected)} "
        f"(block keys {sorted(block)})",
    )


def refused_untouched(
    a: Device, b: Device, watched: list[str], before: dict[str, Any], receipt: dict[str, Any]
) -> None:
    """A refusal that changed nothing: same raw bytes on A, nothing on B."""
    require(not receipt.get("ok"), "the move was not refused")
    require(not receipt.get("changed"), "the refusal says something changed")
    after = digests(a, watched)
    moved = [s for s in watched if not after[s] or after[s]["raw"] != before[s]["raw"]]
    require(not moved, f"A changed although the move was refused: {moved[:3]}")
    require(not present(b, watched), f"B holds {present(b, watched)[:3]}")
    require(not staging_residue(b), f"B staging residue: {staging_residue(b)}")


def scenario_large(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_wide_tree(a, "lg", n_children=67, n_roster=65, receipts=True)
    before = digests(a, tree["members"])
    preview = move(a, b, tree["parent"], "--dry-run")
    receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt (67 children, 65 roster records)", receipt)
    require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")
    left_on_a = present(a, tree["members"])
    require(not left_on_a, f"A still holds {len(left_on_a)} member dirs, e.g. {left_on_a[:3]}")
    compare_tree(tree, before, digests(b, tree["members"]))
    require(not staging_residue(b), f"B staging residue: {staging_residue(b)}")
    require_unlisted("preview", preview, tree["unlisted"])
    require_unlisted("receipt", receipt, tree["unlisted"])


def rows_of(dev: Device, sid: str) -> list[dict[str, Any]]:
    """The message payloads of a session's transcript, oldest first."""
    out = []
    path = dev.sessions / sid / "transcript.jsonl"
    for line in path.read_text(errors="replace").splitlines() if path.is_file() else []:
        with contextlib.suppress(ValueError):  # a row still being appended
            payload = json.loads(line).get("payload") or {}
            if payload.get("role"):
                out.append(payload)
    return out


def text_of(payload: dict[str, Any]) -> str:
    return "\n".join(str(c.get("text") or "") for c in payload.get("content") or [])


def answered(dev: Device, sid: str, text: str) -> bool:
    """Whether an assistant row follows the user row carrying ``text``."""
    seen = False
    for payload in rows_of(dev, sid):
        if payload["role"] == "user" and text in text_of(payload):
            seen = True
        elif seen and payload["role"] == "assistant" and text_of(payload).strip():
            return True
    return False


def open_by_id(dev: Device, sid: str) -> None:
    """Open ``sid`` with ``lop exec --resume`` and get an answer from a real turn.

    Not the desktop message route: that one lists conversations only and answers 404 for
    any subagent's id, moved or not.
    """
    text = f"rig open {uuid4().hex[:8]}"
    run = dev.lop("exec", "--resume", sid, text, ok=False)
    require(run.returncode == 0, f"{sid} does not open on {dev.name}: {_tail(run.stderr)}")
    require(answered(dev, sid, text), f"{sid} opened on {dev.name} but did not answer")
    print(f"  {sid} opened by id on {dev.name} and answered")


def one_count_line(label: str, text: str, count: int) -> None:
    hits = [ln.strip() for ln in text.splitlines() if re.search(rf"\b{count}\b", ln)]
    print(f"  {label}: {len(hits)} line(s) with {count}: {[h[:200] for h in hits]}")
    require(len(hits) == 1, f"{label}: wanted ONE line with the count {count}, got {len(hits)}")


def scenario_short_roster(a: Device, b: Device, args: argparse.Namespace) -> None:
    """Real shape: the roster is far shorter than the disk, and every child is direct."""
    tree = seed_wide_tree(a, "sr", n_children=68, n_roster=3)
    before = digests(a, tree["members"])
    preview = move(a, b, tree["parent"], "--dry-run")
    receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt (68 children, 3 roster records)", receipt)
    require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")
    left_on_a = present(a, tree["members"])
    require(not left_on_a, f"{len(left_on_a)} of 69 member dirs were left on A")
    compare_tree(tree, before, digests(b, tree["members"]))
    require_unlisted("preview", preview, tree["unlisted"])
    require_unlisted("receipt", receipt, tree["unlisted"])
    open_by_id(b, tree["unlisted"][-1])
    # The text surfaces need a move of their own: ``--json`` prints no sentences.
    other = seed_wide_tree(a, "st", n_children=68, n_roster=3)
    digest = move(a, b, other["parent"], "--dry-run")["working_set"]["scope_digest"]
    base = ("sessions", "move", other["parent"], "--to", b.device_id)
    shown = a.lop(*base, "--dry-run", ok=False)
    one_count_line("text preview", shown.stdout + shown.stderr, 65)
    done = a.lop(*base, "--confirm-working-set", digest, "--no-engage-on-arrival", ok=False)
    require(done.returncode == 0, f"text move failed: {_tail(done.stderr)}")
    one_count_line("text receipt", done.stdout + done.stderr, 65)


def imposter_of_another_parent(a: Device, b: Device) -> None:
    stranger = exec_session(a, "[im] another conversation")
    theirs = seed_wide_tree(
        a, "ic", 3, 3, extra=[{"label": "someone-elses", "launched_by": stranger}]
    )
    imposter = theirs["children"]["c03"]["id"]
    watched = [*theirs["members"], imposter]
    before = digests(a, watched)
    receipt = move(a, b, theirs["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt (roster names another parent's child)", receipt)
    refused_untouched(a, b, watched, before, receipt)
    require(imposter in json.dumps(receipt), "the refusal does not name the session")


def imposter_without_parent(a: Device, b: Device) -> None:
    orphan = seed_wide_tree(a, "iu", 3, 3, extra=[{"label": "no-parent", "marked": False}])
    unproven = orphan["children"]["c03"]["id"]
    watched = [*orphan["members"], unproven]
    before = digests(a, watched)
    receipt = move(a, b, orphan["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt (roster names a session with no parent record)", receipt)
    require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")
    after = digests(a, [unproven])[unproven]
    require(after and after["raw"] == before[unproven]["raw"], f"{unproven} did not stay on A")
    require(not present(b, [unproven]), f"{unproven} was carried to B")
    require(unproven in json.dumps(receipt), "the receipt does not name the session that stays")
    require(not present(a, orphan["members"]), "the rest of the tree did not leave A")
    compare_tree(orphan, before, digests(b, orphan["members"]))


def scenario_imposter(a: Device, b: Device, args: argparse.Namespace) -> None:
    """The roster names a session that is not provably this parent's child."""
    each_half(
        {
            "another parent's child": lambda: imposter_of_another_parent(a, b),
            "no parent record": lambda: imposter_without_parent(a, b),
        }
    )


def scenario_damaged_roster(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_wide_tree(a, "dr", 3, 3)
    roster = a.sessions / tree["parent"] / "subagent-roster.v1.json"
    whole = roster.read_bytes()
    damaged = whole[: len(whole) // 2]
    roster.write_bytes(damaged)
    before = digests(a, tree["members"])
    receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt (unparseable roster)", receipt)
    refused_untouched(a, b, tree["members"], before, receipt)
    # Outside the content digest, so it needs its own check.
    same = roster.read_bytes() == damaged
    # Put back: ``sessions cleanup`` removes nothing while ANY roster is unreadable, which
    # would break the later cases that need the real retention pass.
    roster.write_bytes(whole)
    require(same, "the damaged roster was rewritten")


def scripted(*calls: tuple[str, dict[str, Any]]) -> str:
    """A prompt that makes the scripted model issue these REAL tool calls, one per step."""
    body = json.dumps([{"name": name, "args": args} for name, args in calls])
    return f"[[rig-calls:{base64.b64encode(body.encode()).decode()}]]"


def scripted_env(dev: Device) -> dict[str, str]:
    """Environment that loads :data:`SCRIPTED_MODEL` into every product process it reaches."""
    folder = dev.root / "scripted-model"
    folder.mkdir(exist_ok=True)
    (folder / "sitecustomize.py").write_text(SCRIPTED_MODEL)
    return {"PYTHONPATH": str(folder)}


def tool_results(dev: Device, sid: str, name: str) -> list[str]:
    return [text_of(p) for p in rows_of(dev, sid) if p.get("tool_name") == name]


def roster_of(dev: Device, parent: str) -> dict[str, Any]:
    return json.loads((dev.sessions / parent / "subagent-roster.v1.json").read_text())


def live_hub(dev: Device, tree: dict[str, Any]) -> None:
    """hub list/peek/resume then wait, called by a model inside the parent on ``dev``."""
    child = tree["children"]["c01"]
    token, old = f"RESUMED-{uuid4().hex[:8]}", child["job_id"]
    prompt = scripted(
        ("hub", {"op": "list"}),
        ("hub", {"op": "peek", "to": [old]}),
        ("hub", {"op": "resume", "to": [old], "message": f"continue [[rig-say:{token}]]"}),
        ("wait", {"job_id": old, "wait_ms": 60_000}),
        ("hub", {"op": "list"}),
    )
    run = dev.lop(
        "exec", "--yolo", "--resume", tree["parent"], prompt, extra_env=scripted_env(dev), ok=False
    )
    require(run.returncode == 0, f"the parent did not run: {_tail(run.stderr)}")
    hub, waited = tool_results(dev, tree["parent"], "hub"), tool_results(
        dev, tree["parent"], "wait"
    )
    require(len(hub) == 4 and len(waited) == 1, f"tool results: hub={len(hub)} wait={len(waited)}")
    for label, text in zip(
        ("list", "peek", "resume", "wait", "list after"), [*hub[:3], *waited, hub[3]]
    ):
        print(f"  {label}: {' | '.join(text.splitlines())[:420]}")
    require(old in hub[0], "hub list does not show the child")
    require("Hello from the mock provider" in hub[1], "hub peek does not show the child's work")
    require(answered(dev, child["id"], token), "the child did not run again")
    roster = roster_of(dev, tree["parent"])
    mine = [r for r in roster["records"] if Path(r["session_dir"]).name == child["id"]]
    jobs = [j for j in roster["jobs"] if j.get("label") == child["label"]]
    lines = [ln for ln in hub[3].splitlines() if child["label"] in ln]
    counts = f"records={len(mine)} jobs={len(jobs)} hub list={len(lines)}"
    print(f"  rows for the child: {counts}; job ids {[j.get('id') for j in jobs]}")
    problems = []
    if token not in waited[0]:
        problems.append("wait on the OLD job id did not return the resumed run's result")
    if not len(mine) == len(jobs) == len(lines) == 1:
        problems.append(f"the child has {counts}, wanted one of each")
    require(not problems, "; ".join(problems))


def scenario_live_hub(a: Device, b: Device, args: argparse.Namespace) -> None:
    """The hub and wait TOOLS, called by a model inside the running parent on B.

    A CONTROL tree does the same on A without ever moving, so a failure can be pinned on
    the move or on how any reopened parent treats an old job id.
    """
    print("  CONTROL (never moved, on A):")
    try:
        live_hub(a, seed_wide_tree(a, "lc", 2, 2))
        print("  CONTROL: PASS")
    except RigError as err:
        print(f"  CONTROL: FAIL {err}")
    tree = seed_wide_tree(a, "lh", 2, 2)
    receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")
    print("  MOVED (on B):")
    live_hub(b, tree)


#: How long the busy child's one bash call lasts (the mock caps a sleep at a minute).
BUSY_SECONDS = 45


def scenario_queue(a: Device, b: Device, args: argparse.Namespace) -> None:
    """A child launched by the real ``task`` tool is mid-turn when the move is asked for."""
    tree = seed_wide_tree(a, "qu", 1, 1, extra=[{"label": "gone", "no_transcript": True}])
    parent, stays = tree["parent"], tree["children"]["c01"]["id"]
    token = f"FINISHED-{uuid4().hex[:8]}"
    prompt = scripted(
        (
            "task",
            {"label": "busy-child", "prompt": f"work [bash:{BUSY_SECONDS}] [[rig-say:{token}]]"},
        )
    )
    with desktop_server(a, scripted_env(a)) as (port, bearer):
        status, body = http(
            port,
            bearer,
            f"/v1/desktop/sessions/{parent}/messages",
            {"request_id": str(uuid4()), "text": prompt},
        )
        require(status == 200, f"the parent did not start on A: HTTP {status} {body}")

        def busy_child() -> str:
            # The tool-call row lands only when its batch ends, so the proof that the
            # turn is under way is the child's own ``sleep`` process, found by owner stamp.
            pids = ",".join(map(str, owned_processes(a.env[OWNER_ENV])))
            running = subprocess.run(
                ["ps", "-o", "args=", "-p", pids], capture_output=True, text=True
            )
            if f"sleep {BUSY_SECONDS}" not in running.stdout:
                return ""
            records = [r for r in roster_of(a, parent)["records"] if r["label"] == "busy-child"]
            return Path(records[0]["session_dir"]).name if records else ""

        child = until("the child is inside its bash call", busy_child, timeout=40)
    print(f"  child {child} is running a real turn under {parent}")
    refused = move(a, b, parent, "--yes", "--no-engage-on-arrival")
    summarize("receipt (no --queue)", refused)
    require(not refused.get("ok") and not refused.get("changed"), "a running child was not refused")
    require(not answered(a, child, token), "the turn ended before the refusal: rig too slow")
    require(not present(b, [parent, child]), "B gained a member during the refusal")

    child_named = child in json.dumps(refused)
    print(f"  the refusal names the running child: {child_named}")
    preview = move(a, b, parent, "--dry-run")
    left = [r.get("session_id") for r in (preview.get("subagents") or {}).get("left") or []]
    print(f"  preview subagents.left={left}")
    require(left == [stays], f"the preview's subagents.left is {left}, wanted [{stays}]")
    # Text mode: the person at the terminal has to read who stays BEFORE the tree goes.
    queued = a.lop(
        "sessions",
        "move",
        parent,
        "--to",
        b.device_id,
        "--no-engage-on-arrival",
        "--queue",
        "--confirm-working-set",
        preview["working_set"]["scope_digest"],
        ok=False,
    )
    still_here = present(a, [parent, child]) == [parent, child]
    said = queued.stdout + queued.stderr
    print("  --queue says:\n" + textwrap.indent(said.strip()[:1200], "    | "))
    require(queued.returncode == 0, f"--queue refused (exit {queued.returncode})")
    named_first = stays in said
    print(f"  at the queue receipt: tree still on A={still_here}, names {stays}={named_first}")
    require(still_here, "the tree left A before the child's turn ended")
    until(
        "the queued move completes",
        lambda: not present(a, [parent, child]) and len(present(b, [parent, child])) == 2,
        timeout=180,
    )
    require(token in "".join(map(text_of, rows_of(b, child))), "the child's turn was cut short")
    records = [r for r in roster_of(b, parent)["records"] if r["label"] == "busy-child"]
    jobs = [j for j in roster_of(b, parent)["jobs"] if j["label"] == "busy-child"]
    states = ([r.get("outcome") for r in records], [j.get("status") for j in jobs])
    print(f"  recorded on B: outcome={states[0]} job status={states[1]}")
    require(states == (["completed"], ["completed"]), f"the child is recorded as {states}")
    require(present(a, [stays]) == [stays], f"{stays} did not stay on A")
    require(named_first, f"the queue receipt does not name {stays}, which stays on A")


HANDOFF = r"""
import json, os, sys
from pathlib import Path
from local_operator.session.placement import handoff_in_flight
root = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
print(json.dumps({s: bool(handoff_in_flight(root, s)) for s in json.loads(sys.argv[1])}))
"""


def lost_rollback(a: Device, b: Device, variant: str) -> None:
    """``once``: B's first rollback message is lost. ``unsent``: B dies before sending any."""
    tree = seed_wide_tree(a, f"l{variant[0]}", 2, 2)
    before = digests(a, tree["members"])
    log_path = b.root / "relay.log"
    # The relay log is appended to: read only what this variant writes.
    skip = len(log_path.read_text(errors="replace")) if log_path.is_file() else 0
    b.start_relay(f"VARIANT = {variant!r}\n" + LOST_ROLLBACK_SHIM)
    relay = a.relay_proc
    if relay is None:
        raise RigError("A has no relay (rig bug)")

    def shim_log() -> list[str]:
        text = log_path.read_text(errors="replace")[skip:]
        return [ln for ln in text.splitlines() if "RIG-LOST" in ln]

    def unlocked() -> bool:
        return not any(a.py(HANDOFF, json.dumps(tree["members"])).values())

    try:
        asked = time.monotonic()
        receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
        summarize(f"receipt after {time.monotonic() - asked:.0f}s", receipt)
        fired = [ln for ln in shim_log() if "RIG-LOST failed" in ln]
        require(fired, "the fault between staging and ready never fired")
        missing = [s for s in tree["members"] if s not in fired[-1]]
        require(not missing, f"the fault fired before {missing} was staged")
        # B is NOT restarted before this: for ``once`` that would close the link, which
        # unlocks A by itself; for ``unsent`` A has to unlock while B is still down.
        started = time.monotonic()
        with contextlib.suppress(RigError):
            until("A unlocks", unlocked, timeout=UNLOCK_WAIT)
        free, took = unlocked(), time.monotonic() - started
        dropped = sum("RIG-LOST dropped" in ln for ln in shim_log())
        delivered = sum("RIG-LOST delivered" in ln for ln in shim_log())
        print(
            f"  A unlocked={free} {took:.1f}s after the receipt; "
            f"rollback messages dropped={dropped} delivered={delivered}"
        )
        after = digests(a, tree["members"])
        same = all(after[s] and after[s]["raw"] == before[s]["raw"] for s in tree["members"])
        require(not receipt.get("ok"), "the move reported success")
        require(same, "A changed after the failed move")
        require(free, f"A is still locked {UNLOCK_WAIT}s after the failed move")
        require(a.relay_proc is relay and relay.poll() is None, "A's relay died or was restarted")
        require(not present(b, tree["members"]), "B opened a copy of an unfinished move")
        if variant == "once":
            require(dropped >= 1, "B never sent a rollback, so none was lost")
            require(not staging_residue(b), f"B kept copies: {staging_residue(b)}")
            open_by_id(a, tree["parent"])
        else:
            require(not dropped and not delivered, "B sent a rollback before it died")
            require(b.relay_proc is not None and b.relay_proc.poll() is not None, "B did not die")
            crash_leftovers(a, b, tree, before)
    finally:
        b.start_relay()


def crash_leftovers(a: Device, b: Device, tree: dict[str, Any], before: dict[str, Any]) -> None:
    """What B's killed relay left in staging: abandoned, and then retried.

    Nothing removes it at once, and that is the product's rule for any copy without a
    journal entry: ``mobility.sweep_staging`` drops it at 7 days. So the leftovers are
    aged past that and B restarted; then put back as they were and the move retried.
    """
    staging, stash = b.config / "network" / "staging", b.root / "stash"
    print(f"  B died with staging={staging_residue(b)}")
    shutil.copytree(staging, stash)
    old = time.time() - 8 * 86400
    for path in [*staging.rglob("*"), *staging.iterdir()]:
        os.utime(path, (old, old))
    b.start_relay()
    with contextlib.suppress(RigError):
        until("B sweeps the aged copies", lambda: not staging_residue(b), timeout=15)
    kept = staging_residue(b)
    print(f"  8 days on, after B's restart: staging={kept}")
    b.stop_relay()
    shutil.rmtree(staging)
    stash.rename(staging)
    b.start_relay()
    until("A sees B again", lambda: sees(a, b))
    retry = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize("retry over the leftovers", retry)
    require(retry.get("ok"), f"RETRY FAILED: {retry.get('code')}: {retry.get('message')}")
    compare_tree(tree, before, digests(b, tree["members"]))
    require(not present(a, tree["members"]), "A still holds a member after the retry")
    require(not staging_residue(b), f"the retry left {staging_residue(b)} in staging")
    if kept:
        raise KnownDeferred(f"abandoned child copies are never swept: {kept}")


def scenario_lost_rollback(a: Device, b: Device, args: argparse.Namespace) -> None:
    """B fails with the whole tree staged and its first rollback message is lost."""
    lost_rollback(a, b, "once")


def scenario_crash_leftovers(a: Device, b: Device, args: argparse.Namespace) -> None:
    """KNOWN-DEFERRED: B's relay is killed with the whole tree staged, before any message."""
    lost_rollback(a, b, "unsent")


def hop(src: Device, dst: Device, tree: dict[str, Any]) -> dict[str, Any]:
    """One forward move issued on ``src``: every member lands, equal, and leaves ``src``."""
    before = digests(src, tree["members"])
    receipt = move(src, dst, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize(f"receipt {src.name} -> {dst.name}", receipt)
    require(
        receipt.get("ok"),
        f"{src.name} -> {dst.name} FAILED: {receipt.get('code')}: {receipt.get('message')}",
    )
    require(not present(src, tree["members"]), f"{src.name} still holds a member")
    compare_tree(tree, before, digests(dst, tree["members"]))
    require(not staging_residue(dst), f"{dst.name} staging residue: {staging_residue(dst)}")
    return receipt


def subagents_on(dev: Device) -> set[str]:
    """Every session on ``dev`` marked as a subagent that has a transcript to open."""
    found = set()
    for marker in dev.sessions.glob("*/origin.json"):
        if (marker.parent / "transcript.jsonl").is_file():
            if json.loads(marker.read_text()).get("origin") == "subagent":
                found.add(marker.parent.name)
    return found


def all_open(devices: list[Device], seen: dict[str, set[str]]) -> None:
    """Open every subagent a case left behind, on whichever device now holds it.

    A move takes each member's writer lease; one the relay never released shows up only
    here, as a session that refuses to open. The relays keep running, so nothing frees it.
    """
    for dev in devices:
        stop_all_sessions(dev)  # a session's own idle runtime would refuse a second opener
        todo = sorted(subagents_on(dev) - seen[dev.name])
        text = f"rig after {uuid4().hex[:8]}"

        def opens(sid: str) -> str:
            run = dev.lop("exec", "--resume", sid, text, ok=False)
            if run.returncode == 0 and answered(dev, sid, text):
                return ""
            return f"{sid}: {(_tail(run.stderr).splitlines() or ['no answer'])[-1][:200]}"

        with ThreadPoolExecutor(max_workers=6) as pool:
            bad = [line for line in pool.map(opens, todo) if line]
        print(f"  subagents now on {dev.name}: {len(todo) - len(bad)}/{len(todo)} open by id")
        require(
            not bad, f"{len(bad)} subagents on {dev.name} do not open, e.g. {bad[0] if bad else ''}"
        )


def use_after_hops(dev: Device, tree: dict[str, Any], child: str) -> None:
    hub = hub_on(dev, tree, child)
    print(f"  hub on {dev.name}: {len(hub['list'])} rows, peek {child}: {hub['peek']}")
    require(not hub["peek"]["error"], f"hub peek failed: {hub['peek']['error']}")
    stale = [d for d in hub["session_dirs"] if not str(d).startswith(str(dev.sessions))]
    require(not stale, f"roster still points at another device: {stale}")
    hub_resume_on(dev, tree, child)


def scenario_second_hop(a: Device, b: Device, args: argparse.Namespace) -> None:
    """A tree that arrived is a tree that can leave: back to A, and on to a third device."""

    def back() -> None:
        tree = seed_tree(a, "hb", 1)
        hop(a, b, tree)
        hop(b, a, tree)
        open_by_id(a, tree["children"]["nested"]["id"])
        use_after_hops(a, tree, "nested")

    def onward() -> None:
        c = Device(a.root.parent, "C", a.env[OWNER_ENV])
        try:
            # B hosts this pairing: rights are held per device, and only an admin of the
            # network may grant them, so A cannot let C take sessions from B.
            pair(b, c, "hoplab")
            # A short roster, so the unlisted children's OWN records must survive hop one.
            tree = seed_wide_tree(a, "hc", 4, 2)
            hop(a, b, tree)
            hop(b, c, tree)
            use_after_hops(c, tree, "c00")
        finally:
            c.stop_relay()

    each_half({"A-B-A": back, "A-B-C": onward})


def scenario_nested_resumed(a: Device, b: Device, args: argparse.Namespace) -> None:
    """The root itself resumes a grandchild whose lead has settled; then the tree moves."""
    tree = seed_tree(a, "nr", 1)
    nested, token = tree["children"]["nested"], f"RESUMED-{uuid4().hex[:8]}"
    ask = {"op": "resume", "to": [nested["job_id"]], "message": f"go on [[rig-say:{token}]]"}
    prompt = scripted(("hub", ask), ("wait", {"job_id": nested["job_id"], "wait_ms": 60_000}))
    run = a.lop(
        "exec", "--yolo", "--resume", tree["parent"], prompt, extra_env=scripted_env(a), ok=False
    )
    require(run.returncode == 0, f"the root did not run: {_tail(run.stderr)}")
    require(answered(a, nested["id"], token), "the nested child did not run again (rig bug)")
    marker = json.loads((a.sessions / nested["id"] / "origin.json").read_text())
    names = {tree["parent"]: "root", tree["children"]["lead"]["id"]: "lead"}
    print(f"  after the resume its origin.json names the {names.get(marker.get('parent'))}")
    hop(a, b, tree)
    open_by_id(b, nested["id"])


def without_lead(tree: dict[str, Any]) -> dict[str, Any]:
    lead = tree["children"]["lead"]["id"]
    return {
        **tree,
        "members": [s for s in tree["members"] if s != lead],
        "children": {k: c for k, c in tree["children"].items() if k != "lead"},
    }


def lead_gone(dev: Device, tag: str, *, nested_in_roster: bool) -> dict[str, Any]:
    """A tree whose settled lead was removed by the REAL retention pass."""
    tree = seed_tree(dev, tag, 1, nested_in_roster)
    lead, rest = tree["children"]["lead"]["id"], without_lead(tree)
    old = time.time() - 3 * 86400
    for path in [*(dev.sessions / lead).rglob("*"), dev.sessions / lead]:
        os.utime(path, (old, old))
    ran = dev.lop("sessions", "cleanup", "--yes", "--delegated-max-age-hours", "2", ok=False)
    kept = present(dev, rest["members"])
    print(
        f"  retention pass exit={ran.returncode}: lead removed={not present(dev, [lead])}, "
        f"others kept={len(kept)}/{len(rest['members'])}"
    )
    require(
        not present(dev, [lead]) and kept == rest["members"],
        f"retention did not remove exactly the lead (rig bug): {_tail(ran.stdout + ran.stderr)}",
    )
    return rest


def scenario_lead_gone(a: Device, b: Device, args: argparse.Namespace) -> None:
    """The nested child outlives its lead, which retention has removed."""

    def go(tag: str, listed: bool) -> None:
        tree = lead_gone(a, tag, nested_in_roster=listed)
        hop(a, b, tree)
        open_by_id(b, tree["children"]["nested"]["id"])

    each_half(
        {
            "nested in the root's roster": lambda: go("gl", True),
            "nested not in it": lambda: go("gu", False),
        }
    )


def scenario_round_trip(a: Device, b: Device, args: argparse.Namespace) -> None:
    """A tree that lost its lead goes A -> B -> A and every remaining subagent is back."""

    def there_and_back(tree: dict[str, Any]) -> None:
        hop(a, b, tree)
        hop(b, a, tree)
        for sid in tree["members"]:
            open_by_id(a, sid)

    def id_taken() -> None:
        tree = seed_tree(a, "rt", 1)
        stay = [tree["children"][k]["id"] for k in ("lead", "nested")]
        lead = stay[0]
        # An unrelated conversation on B already has the lead's id, so the lead stays on A,
        # and so does its nested child: B must not file it under a stranger's session.
        (b.sessions / exec_session(b, "[rt] unrelated")).rename(b.sessions / lead)
        on_a, on_b = digests(a, stay), digests(b, [lead])[lead]
        rest = {**tree, "members": [s for s in tree["members"] if s not in stay]}
        receipt = hop(a, b, rest)
        left = {r["session_id"]: r["reason"] for r in receipt["subagents"]["left"]}
        print(f"  left on A: {left}")
        require(set(left) == set(stay), f"the receipt names {left}, wanted {stay}")
        hop(b, a, rest)
        now_a, now_b = digests(a, stay), digests(b, [lead])[lead]
        same_a = all(now_a[s] and now_a[s]["raw"] == on_a[s]["raw"] for s in stay)
        same_b = bool(now_b) and now_b["raw"] == on_b["raw"]
        print(f"  lead and nested on A unchanged={same_a}; B's own session unchanged={same_b}")
        require(same_a and same_b, "a session that should have stayed was changed or moved")
        for sid in tree["members"]:
            open_by_id(a, sid)

    each_half(
        {
            "lead removed, nested listed": lambda: there_and_back(
                lead_gone(a, "rl", nested_in_roster=True)
            ),
            "lead removed, nested unlisted": lambda: there_and_back(
                lead_gone(a, "ru", nested_in_roster=False)
            ),
            "lead's id taken on B": id_taken,
        }
    )


def scenario_torn_registry(a: Device, b: Device, args: argparse.Namespace) -> None:
    """One broken line in A's lineage registry: unsafe for a tree, harmless without one."""
    tree, single = seed_wide_tree(a, "tr", 2, 2), exec_session(a, "[tr] no subagents")
    before = digests(a, tree["members"])
    registry = a.config / "guardrails" / "lineage.jsonl"
    require(registry.is_file(), f"no lineage registry at {registry} (rig bug)")
    # Mid-file, so its number is neither the first line's nor the row count.
    lines = registry.read_bytes().splitlines(keepends=True)
    torn, at = b'{"child": "torn\n', len(lines) // 2
    registry.write_bytes(b"".join([*lines[:at], torn, *lines[at:]]))
    number = at + 1

    def childless() -> None:
        hop(a, b, {"parent": single, "children": {}, "members": [single]})
        open_by_id(b, single)

    def with_subagents() -> None:
        receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
        summarize("receipt (with subagents)", receipt)
        refused_untouched(a, b, tree["members"], before, receipt)
        said = str(receipt.get("message"))
        # The path itself holds digits, so it is cut out before looking for the number.
        has_path = str(registry) in said
        has_line = re.search(rf"\b{number}\b", said.replace(str(registry), "")) is not None
        print(f"  the refusal names the registry={has_path} and line {number}={has_line}")
        # Its advice, followed to the letter whether or not it was given: back up the
        # file, delete that one line, ask for the same move again.
        shutil.copy2(registry, registry.with_suffix(".jsonl.bak"))
        now = registry.read_bytes().splitlines(keepends=True)
        require(now[number - 1] == torn, f"line {number} is no longer the broken one")
        registry.write_bytes(b"".join(now[: number - 1] + now[number:]))
        hop(a, b, tree)
        print("  after deleting that line the same move succeeded")
        require(has_path and has_line, "the refusal does not say which file and line to repair")

    try:
        each_half({"childless": childless, "with subagents": with_subagents})
    finally:
        registry.write_bytes(registry.read_bytes().replace(torn, b""))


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
    # Each poll is a fresh CLI process, and ``lop stop`` exits once the signal is sent.
    # On a loaded host that takes far longer than a quiet one, so wait generously and
    # poll slowly rather than spawning a process every fifth of a second.
    until(
        f"{dev.name} has no live session process",
        lambda: not live(),
        timeout=4 * TIMEOUT,
        interval=1.0,
    )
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
            "team": TEAM,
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
    # The role text rides the resumed run's brief (``subagent._effective_prompt``).
    brief = [text_of(r) for r in rows_of(b, tree["children"]["one"]["id"]) if r["role"] == "user"][
        -1
    ]
    print(
        f"  resumed brief: edited text={'Version TWO' in brief} old text={'Version one' in brief}"
    )
    require("Version TWO" in brief, "the resumed child does not run the edited role text")


#: Cases whose result is reported but never sets the exit code (manager brief).
KNOWN_DEPENDENCY = {"role"}
#: Reported on its own line, never as PASS. Only :class:`KnownDeferred` is excused here: a
#: locked source, a changed session or a broken retry in the same case is a plain FAIL.
KNOWN_DEFERRED = {"crash-leftovers"}


SCENARIOS = {
    "move": scenario_move,
    "large": scenario_large,
    "short-roster": scenario_short_roster,
    "imposter": scenario_imposter,
    "damaged-roster": scenario_damaged_roster,
    "live-hub": scenario_live_hub,
    "queue": scenario_queue,
    "lost-rollback": scenario_lost_rollback,
    "crash-leftovers": scenario_crash_leftovers,
    "second-hop": scenario_second_hop,
    "nested-resumed": scenario_nested_resumed,
    "lead-gone": scenario_lead_gone,
    "round-trip": scenario_round_trip,
    "torn-registry": scenario_torn_registry,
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
            for dev in devices:
                dev.old_residue |= set(staging_residue(dev))
            seen = {dev.name: subagents_on(dev) for dev in devices}
            try:
                try:
                    SCENARIOS[name](a, b, args)
                finally:
                    # Raises over the case's own error on purpose: a session nobody can
                    # open is the worse result, and the case's error stays chained to it.
                    all_open(devices, seen)
                verdict = "PASS"
                why = ""
                if name in KNOWN_DEFERRED:
                    verdict, why = "KNOWN-DEFERRED", "defect not seen: remove the marker"
            except KnownDeferred as err:
                print(f"  KNOWN-DEFERRED: {err}")
                verdict, why = "KNOWN-DEFERRED", str(err)
            except RigError as err:
                print(f"  FAIL: {err}")
                if isinstance(err.__context__, RigError):
                    print(f"  and before that: {err.__context__}")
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
        print(f"  {name:<15} {verdict:<4} {why}")
    excused = ("PASS", "KNOWN-DEFERRED")
    failed = [r for r in results if r[1] not in excused and r[0] not in KNOWN_DEPENDENCY]
    print("RESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
