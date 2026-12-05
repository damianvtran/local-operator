"""The session arm's completion verifier: config, and the guest inspection tool.

The verifier itself is generic (``Session.verify_completion``,
``harness/verifier.py``). This module is only what the OSWorld session arm adds
so the check can SEE a remote deliverable: an in-process ``inspect_command``
tool that runs read-only commands on the guest, and the arm's own switch.

WHY A SEPARATE CHANNEL FROM ``run_command``. The arm's own command path is the
action server (an MCP server declared ``ownTurnOnly``: children never inherit
it, and the manager refuses a call carrying a child's job id), and it takes the
bridge's ``_lock`` -- which ``ActionBridge.call`` HOLDS for the whole finish
branch, i.e. exactly while the verifier runs. Routing the verifier through it
would deadlock and would also make the measured surface reachable from a
child. ``inspect_command`` is therefore lock-free, lives only in the verifier
child, and is refused outside the verification window. Inside the window the
worker's turn is parked in ``call``, so the guest is quiescent apart from the
verifier's own reads.

READ-ONLY ON THE GUEST IS TWO HONEST MODES, recorded per verification as
``readonly_enforcement`` and never conflated:

* ``sandboxed`` -- a probe at the first inspection proved ``bwrap`` runs a
  command with exactly :data:`SANDBOX_GUARANTEES`: a read-only bind of ``/``,
  no network (which also hides abstract sockets), private PID and IPC
  namespaces (it cannot signal the desktop's processes), a new session (no
  terminal injection), and the path-based X11/ICE/D-Bus/user-runtime socket
  directories hidden under empty tmpfs with ``DISPLAY``/``DBUS_*``/
  ``XAUTHORITY``/``XDG_RUNTIME_DIR`` unset (it cannot type into apps or
  change settings over the session bus). The probe checks the write, the PID
  isolation and the hidden sockets; a probe that fails ANY of them is
  ``audit``. Every command is then wrapped the same way. Review round 1 (R1)
  found the first version bound only the filesystem while recording
  "no mutation" -- ``pkill``, ``gsettings set`` and ``xdotool`` would have
  reached the desktop. Nothing is SWEPT in this mode, so a command's
  ``mutation_detected`` is ``None`` (not measured), never ``False``.
* ``audit`` -- no working sandbox. Once the verification round ends
  (:meth:`VerifierInspector.finalize_round`), a single sweep checks for files
  under ``$HOME`` and ``/tmp`` created or modified since the round's first
  guest inspection, recorded on a ``verifier_audit_sweep`` event as
  ``changed_files`` / ``mutation_detected``. It cannot see deletions or
  non-file state (a killed process, a changed setting). This DETECTS some
  mutation; it does not prevent it, and nothing here calls it read-only.
  Desktop applications write in the background too (autosave, recent-files),
  so a hit is a fact about the window, not proof the verifier wrote.

In BOTH modes obvious writes are refused lexically first (:func:`obvious_write`):
in ``sandboxed`` mode that is belt and braces, in ``audit`` the only gate.

``/tmp`` is deliberately NOT replaced by a tmpfs in the sandbox (the design
note's ``--tmpfs /tmp``): task deliverables live there often enough that
hiding them would make the check blind exactly where it must look.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import math
import re
import shlex
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, NamedTuple

from local_operator.harness.verifier import (
    CANCEL_JOIN_S,
    DEFAULT_LOCAL_TOOL_ALLOWANCE,
    NOT_DISPATCHED_DETAIL,
    VerifierLimits,
)
from local_operator.harness.verifier_evidence import VerifierEvidence

#: Per-command bound for the verifier's guest reads. A read that needs more
#: than this is not a read; the worker's own commands keep their 300 s.
INSPECT_MAX_TIMEOUT_S = 30
INSPECT_DEFAULT_TIMEOUT_S = 15

#: The MCP client's default per-call deadline (``mcp/manager.py``
#: ``DEFAULT_MCP_TIMEOUT_MS`` = 300 s) bounds the worker's finish call, and
#: EVERYTHING the verifier costs runs inside that call: the once-per-episode
#: sandbox probe (:data:`PROBE_ENVELOPE_S`), the wall cap, and the cancel join
#: (``CANCEL_JOIN_S``; every wait inside ``verify_completion`` is clipped to
#: the wall, including the request a cap leaves the child for its verdict).
#: Review M2: the first version budgeted only wall + join (240 + 10) and the
#: probe pushed the worst case to 295 s. The 50 s delivery margin is the one
#: that version left for the challenge's own delivery.
MCP_FINISH_DEADLINE_S = 300.0
#: The adapter's per-command slack: ``session_arm._make_run_command`` gives
#: each guest command an RPC deadline of ``timeout_s +`` this, which is how
#: long a command may still be settling after its own timeout. THE single
#: source for that margin: the verifier's guest reads ride the same RPC path,
#: so a second constant would let its budget drift from the real deadline.
#: 20 s, not 15 (#3826): the OSWorld adapter waits ``timeout_s + 10`` for a
#: reply and then takes one liveness probe (worst case ~4 s) to answer a lost
#: reply instead of poisoning the session; at 15 that answer landed within
#: ~1 s of the RPC deadline. Raising it shrinks MAX_VERIFIER_WALL_S by the
#: same 5 s (195 -> 190) so the finish-call budget below still closes.
RUN_COMMAND_SLACK_S = 20.0
#: The probe's own timeout plus the adapter's per-command slack.
PROBE_ENVELOPE_S = float(INSPECT_MAX_TIMEOUT_S) + RUN_COMMAND_SLACK_S
FINISH_DELIVERY_MARGIN_S = 50.0
MAX_VERIFIER_WALL_S = (
    MCP_FINISH_DEADLINE_S - PROBE_ENVELOPE_S - CANCEL_JOIN_S - FINISH_DELIVERY_MARGIN_S
)


VerdictDisposition = Literal["accepted", "challenged"]


def verdict_disposition(status: str) -> VerdictDisposition:
    """What the session arm does with a verdict -- THE rule, read by the
    bridge's finish branch and written on every ``verifier_verdict`` row.

    Only ``PASS`` accepts the claim. ``FAIL`` and ``INCONCLUSIVE`` both become
    the claim's completion challenge (verifier-design.md: "FAIL/INCONCLUSIVE:
    send ``build_completion_challenge`` plus ... the findings"), so an
    INCONCLUSIVE is never a silent accept. Recorded explicitly because an
    ablation reading ``status`` alone cannot tell which way INCONCLUSIVE went.
    """

    return "accepted" if status == "PASS" else "challenged"


def verifier_envelope_s(wall_s: float) -> float:
    """The worst case one verification adds to a finish call, in seconds.

    What an embedder's fit check must compare against (``ActionBridge
    ._maybe_verify``), not the bare wall: the probe and the cancel join run
    outside the verifier's own wall cap. Conservative after the first round
    (the probe runs once per episode): over-skipping a check is recorded,
    overrunning the finish deadline loses the episode's finish.
    """

    return PROBE_ENVELOPE_S + float(wall_s) + CANCEL_JOIN_S


#: How much of one command's output reaches the verifier's context.
INSPECT_OUTPUT_CHARS = 12_000

#: Maximum raw size accepted for visual artifact inspection via ``image_path``.
MAX_IMAGE_FILE_BYTES = 20 * 1024 * 1024
#: Per-RPC raw chunk size for reading remote images. Base64 expands 45_000 bytes
#: to 60_000 ASCII chars, leaving headroom under ``_make_run_command``'s 64 KiB
#: stdout cap for the ``OK:<size>:<sha16>:`` envelope.
_IMAGE_CHUNK_BYTES = 45_000
#: Bound on chunked reads for one ``image_path`` inspection (~5.76 MiB wire).
_IMAGE_MAX_CHUNKS = 128
#: Raw images above 4 chunks try an in-memory Pillow resize to the screen edge
#: on the guest (read-only, zero disk writes) so multi-megabyte deliverables
#: transfer in a few RPCs rather than dozens.
_IMAGE_GUEST_RESIZE_THRESHOLD = 4 * _IMAGE_CHUNK_BYTES

ReadonlyMode = Literal["sandboxed", "audit"]


@dataclass(frozen=True)
class CompletionVerifierConfig:
    """The arm's switch. ``rounds=0`` (default) is today's arm, byte for byte.

    ``rounds`` is how many ``done`` claims are verified; a FAIL becomes the
    finish challenge, and once the rounds are spent the next claim takes the
    ordinary path (which, with the challenge unit already used, accepts it),
    so the verifier can never trap an episode in a loop. 0-2 only: past two,
    a cheap model arguing with its checker is cost without a measured gain.
    """

    rounds: int = 0
    # No independent ``max_requests``: the generic primitive derives it from
    # these (``VerifierLimits``) so the request cap always holds every
    # command plus the verdict -- the live t31v episode's 12-request cap
    # could not, and discarded a PASS. Raised from 10 to 20 after empirical
    # audits showed 10 commands exhausted on most multi-artifact checks and
    # forced premature INCONCLUSIVE verdicts; 20 commands derive 26 requests
    # and still nest inside the 180 s wall cap (<= MAX_VERIFIER_WALL_S = 190 s).
    max_commands: int = 20
    local_tool_allowance: int = DEFAULT_LOCAL_TOOL_ALLOWANCE
    wall_s: float = 180.0

    def __post_init__(self) -> None:
        rounds = self.rounds
        if isinstance(rounds, bool) or not isinstance(rounds, int) or not 0 <= rounds <= 2:
            raise ValueError("completion_verifier.rounds must be 0, 1 or 2")
        wall = self.wall_s
        if (
            isinstance(wall, bool)
            or not isinstance(wall, (int, float))
            or not math.isfinite(wall)
            or wall > MAX_VERIFIER_WALL_S
        ):
            raise ValueError(
                f"completion_verifier.wall_s must be finite and at most {MAX_VERIFIER_WALL_S:g} s "
                "(it runs inside the worker's 300 s finish call)"
            )
        # The rest of the validation is the generic primitive's own.
        self.limits()

    @property
    def enabled(self) -> bool:
        return self.rounds > 0

    def limits(self) -> VerifierLimits:
        return VerifierLimits(
            max_commands=self.max_commands,
            local_tool_allowance=self.local_tool_allowance,
            wall_s=self.wall_s,
        )

    def stamp(self) -> dict[str, Any]:
        """The comparability stamp: the arm a score came from."""

        return {"rounds": self.rounds, **self.limits().as_record()}


#: What ``sandboxed`` mode guarantees, recorded on the probe row so a record
#: says exactly what the label means (review R1).
SANDBOX_GUARANTEES: tuple[str, ...] = (
    "read-only-filesystem",
    "no-network",
    "private-pid-namespace",
    "private-ipc-namespace",
    "new-session",
    "x11-dbus-runtime-sockets-hidden",
)
#: Path-based desktop sockets live here: X11/ICE (``/tmp/.X11-unix/X0``), the
#: user's runtime dir (session bus, systemd --user, pulse, wayland) and the
#: system bus. Hidden only where they exist -- ``--tmpfs`` on a missing
#: directory would need to create it on the read-only root and fail -- and
#: ONLY these: ``/tmp`` itself stays visible because deliverables live there.
_SOCKET_DIRS = ("/tmp/.X11-unix", "/tmp/.ICE-unix", "/run/user", "/run/dbus")
_DESKTOP_ENV = (
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "DBUS_SESSION_BUS_ADDRESS",
    "DBUS_SYSTEM_BUS_ADDRESS",
    "XDG_RUNTIME_DIR",
)


def _build_bwrap(*, unshare_user: bool) -> str:
    """Build the bwrap shell prefix.

    Non-root Linux hosts without a setuid-root ``bwrap`` require
    ``--unshare-user`` to create mount/net/pid/ipc namespaces; without it
    ``bwrap`` exits 2 immediately and every check falls back to ``audit``.
    Hosts that disable unprivileged user namespaces while shipping a setuid
    ``bwrap`` (or running as root) use the fallback without ``--unshare-user``.
    ``env -u`` rather than ``bwrap --unsetenv`` keeps compatibility with older
    bwrap releases.
    """

    unshare = (
        "--unshare-user --unshare-net --unshare-pid --unshare-ipc"
        if unshare_user
        else "--unshare-net --unshare-pid --unshare-ipc"
    )
    return (
        "set --; for d in "
        + " ".join(_SOCKET_DIRS)
        + '; do [ -d "$d" ] && set -- "$@" --tmpfs "$d"; done; '
        'bwrap --ro-bind / / --dev /dev --proc /proc "$@" '
        f"{unshare} --new-session --die-with-parent -- "
        "env " + " ".join(f"-u {name}" for name in _DESKTOP_ENV)
    )


#: Primary wrapper (unprivileged user namespace); tried first by the probe.
_BWRAP_USERNS = _build_bwrap(unshare_user=True)
#: Fallback wrapper (no ``--unshare-user``) for root / setuid-root hosts where
#: unprivileged user namespaces are disabled.
_BWRAP_PRIVILEGED = _build_bwrap(unshare_user=False)
#: Default shell prefix; the inner ``/bin/sh -c <command>`` follows it.
_BWRAP = _BWRAP_USERNS


def sandboxed(command: str, *, wrapper: str = _BWRAP) -> str:
    """``command`` as it runs on the guest in ``sandboxed`` mode."""

    return f"{wrapper} /bin/sh -c {shlex.quote(command)}"


#: The probe proves ENFORCEMENT, not presence: inside the very wrapper every
#: command uses, a write must FAIL, the probe's own outer shell must be
#: unsignalable (PID namespace) and no desktop socket may be visible. Only
#: then is the token printed.
SANDBOX_TOKEN = "LOP_RO_SANDBOX_OK"
_PROBE_SCRIPT = (
    'p="$HOME/.lop-ro-probe-$$"; '
    'if : > "$p" 2>/dev/null; then rm -f "$p"; echo WRITABLE; exit 0; fi; '
    'if kill -0 "$1" 2>/dev/null; then echo PID-SHARED; exit 0; fi; '
    "for s in /tmp/.X11-unix/* /run/user/*/bus /run/dbus/*; do "
    'if [ -S "$s" ]; then echo SOCKET-VISIBLE; exit 0; fi; done; '
    f"echo {SANDBOX_TOKEN}"
)


def _sandbox_probe(wrapper: str) -> str:
    return (
        "command -v bwrap >/dev/null 2>&1 || exit 3; outer=$$; "
        f'{wrapper} /bin/sh -c {shlex.quote(_PROBE_SCRIPT)} probe "$outer"'
    )


SANDBOX_PROBE = _sandbox_probe(_BWRAP_USERNS)
SANDBOX_PROBE_FALLBACK = _sandbox_probe(_BWRAP_PRIVILEGED)

#: Read-only guest snippet for ``inspect_command(image_path=...)``. Validates
#: regular-file status before and after non-blocking ``os.open`` (preventing
#: FIFO hangs and TOCTOU swaps), enforces the 20 MiB file bound and image magic
#: bytes (PNG/JPEG/GIF/WebP), optionally downscales large files in memory to
#: fit the 64 KiB per-RPC stdout cap in a few chunks, and prints one
#: deterministic ``OK:<total>:<sha256[:16]>:<base64_chunk>`` line.
_READ_IMAGE_SCRIPT = (
    "import base64,hashlib,io,os,stat,sys\n"
    "p=os.path.expanduser(sys.argv[1])\n"
    "off=int(sys.argv[2]);chk=int(sys.argv[3]);lim=int(sys.argv[4]);"
    "edge=int(sys.argv[5]);thr=int(sys.argv[6])\n"
    "try:\n"
    " st=os.stat(p)\n"
    "except FileNotFoundError:\n"
    " print('ERR:NOT_FOUND');sys.exit(0)\n"
    "except PermissionError:\n"
    " print('ERR:PERMISSION');sys.exit(0)\n"
    "except OSError as e:\n"
    " print(f'ERR:OS:{e.errno}');sys.exit(0)\n"
    "if not stat.S_ISREG(st.st_mode):\n"
    " print('ERR:NOT_REGULAR');sys.exit(0)\n"
    "if st.st_size<=0:\n"
    " print('ERR:EMPTY');sys.exit(0)\n"
    "if st.st_size>lim:\n"
    " print(f'ERR:TOO_LARGE:{st.st_size}');sys.exit(0)\n"
    "try:\n"
    " fd=os.open(p,os.O_RDONLY|getattr(os,'O_NONBLOCK',0))\n"
    " try:\n"
    "  fst=os.fstat(fd)\n"
    "  if not stat.S_ISREG(fst.st_mode):\n"
    "   print('ERR:NOT_REGULAR');sys.exit(0)\n"
    "  if fst.st_size>lim:\n"
    "   print(f'ERR:TOO_LARGE:{fst.st_size}');sys.exit(0)\n"
    "  f=os.fdopen(fd,'rb')\n"
    " except BaseException:\n"
    "  os.close(fd);raise\n"
    " with f:\n"
    "  data=f.read(lim+1)\n"
    "except FileNotFoundError:\n"
    " print('ERR:NOT_FOUND');sys.exit(0)\n"
    "except PermissionError:\n"
    " print('ERR:PERMISSION');sys.exit(0)\n"
    "except OSError as e:\n"
    " print(f'ERR:OS:{e.errno}');sys.exit(0)\n"
    "if not data:\n"
    " print('ERR:EMPTY');sys.exit(0)\n"
    "if len(data)>lim:\n"
    " print(f'ERR:TOO_LARGE:{len(data)}');sys.exit(0)\n"
    "ok=(data.startswith(b'\\x89PNG\\r\\n\\x1a\\n')"
    " or data.startswith(b'\\xff\\xd8\\xff')"
    " or data.startswith((b'GIF87a',b'GIF89a'))"
    " or (len(data)>=12 and data[:4]==b'RIFF' and data[8:12]==b'WEBP'))\n"
    "if not ok:\n"
    " print('ERR:NOT_IMAGE');sys.exit(0)\n"
    "if len(data)>thr:\n"
    " try:\n"
    "  from PIL import Image\n"
    "  im=Image.open(io.BytesIO(data))\n"
    "  if im.size[0]*im.size[1]<=50000000:\n"
    "   im.load()\n"
    "   if max(im.size)>edge:\n"
    "    im.thumbnail((edge,edge))\n"
    "   has_a=('A' in im.getbands()) or ('transparency' in im.info)\n"
    "   b1=io.BytesIO()\n"
    "   im.save(b1,format='PNG',optimize=True)\n"
    "   cand=b1.getvalue()\n"
    "   if not has_a:\n"
    "    b2=io.BytesIO()\n"
    "    im.convert('RGB').save(b2,format='JPEG',quality=85)\n"
    "    if len(b2.getvalue())<len(cand):\n"
    "     cand=b2.getvalue()\n"
    "   if len(cand)<len(data):\n"
    "    data=cand\n"
    " except Exception:\n"
    "  pass\n"
    "dig=hashlib.sha256(data).hexdigest()[:16]\n"
    "part=base64.b64encode(data[off:off+chk]).decode('ascii')\n"
    "print(f'OK:{len(data)}:{dig}:{part}')\n"
)

#: Lexical write-deny, applied in BOTH modes. It catches the obvious, not the
#: determined: the sandbox (or, in ``audit``, the changed-file sweep) is the
#: backstop. Tuned against plain reads that the first version refused, each
#: of which burned one of the verifier's ten commands (review M4):
#: ``open('a.xlsx','rb')`` (only an ``open()`` MODE argument counts now),
#: ``awk '$3 > 5'`` (redirection is matched outside quotes only) and
#: ``dpkg -l`` (package managers only on their mutating subcommands).
_WRITE_PATTERNS = re.compile(
    r"""
    \b(?:rm|rmdir|mv|cp|tee|dd|truncate|touch|mkdir|ln|chmod|chown|chgrp|install
          |shred|unlink|rsync|patch|kill|pkill|killall|reboot|shutdown|xdotool)\b
    | \bsed\s+(?:-\w*\s+)*-i | \bperl\s+(?:-\w*\s+)*-i
    | \b(?:apt|apt-get|aptitude)\s+(?:-\S+\s+)*(?:install|remove|purge|upgrade
          |dist-upgrade|full-upgrade|autoremove|update|reinstall)\b
    | \bdpkg\s+(?:-\S+\s+)*(?:-i|--install|-r|--remove|-P|--purge|--configure
          |--unpack|--set-selections)\b
    | \b(?:pip|pip3)\s+(?:-\S+\s+)*(?:install|uninstall)\b
    | \bnpm\s+(?:install|i|uninstall|ci|update|link)\b
    | \bsnap\s+(?:install|remove|refresh|revert)\b
    | \b(?:soffice|libreoffice)\b.*--convert-to
    | \bgit\s+(?:commit|checkout|reset|apply|stash|push|rm|mv|clean)\b
    | \bgsettings\s+(?:set|reset)\b | \bdconf\s+(?:write|reset|load)\b
    | \.save\s*\( | \.(?:write_text|write_bytes|unlink|rmdir|touch|mkdir|rename)\s*\(
    | \bos\.(?:remove|unlink|rename|replace|rmdir|removedirs|makedirs|mkdir|kill|system)\b
    | \bshutil\.(?:rmtree|move|copy\w*)\b
    | \bopen\s*\(\s*[^,()]+,\s*(?:mode\s*=\s*)?[rbt]?['"][rbtU]*[wax+]
    | \bmode\s*=\s*['"][rbtU]*[wax+]
    """,
    re.X,
)
#: A redirection into a file: not ``2>&1``/``>&2`` and not ``/dev/null``-ish.
_REDIRECT = re.compile(r"(?<![0-9&])>(?!&|\s*/dev/(?:null|stderr|stdout)\b)")
_QUOTED = re.compile(r"'[^']*'" + r'|"(?:\\.|[^"\\])*"')
#: ``sh -c '...'`` (and bash/dash/zsh): its quoted argument is itself a shell
#: line, so a redirection INSIDE it is still a redirection.
_SHELL_C = re.compile(r"\b(?:ba|da|z)?sh\s+(?:-\w+\s+)*-\w*c\w*\s*$")


def _redirects(command: str, depth: int = 0) -> bool:
    """Whether ``command`` redirects into a file, ignoring quoted text.

    A ``>`` inside quotes is data (``awk '$3 > 5'``, ``python3 -c "a > b"``),
    except in the quoted argument of ``sh -c``, which is checked as a shell
    line of its own (bounded recursion).
    """

    if _REDIRECT.search(_QUOTED.sub("''", command)):
        return True
    if depth >= 3:
        return False
    for match in _QUOTED.finditer(command):
        if _SHELL_C.search(command[: match.start()]):
            inner = match.group(0)[1:-1]
            if _redirects(inner, depth + 1):
                return True
    return False


def obvious_write(command: str) -> bool:
    return _WRITE_PATTERNS.search(command) is not None or _redirects(command)


RunCommand = Callable[[str, float], Awaitable[Any]]
RecordEvent = Callable[[str, dict[str, Any]], None]


class _NoTimeLeft(Exception):
    """A guest call that could not settle before the verification's deadline."""


class InspectOutcome(NamedTuple):
    """One ``inspect_command`` answer, and whether the command was sent.

    ``dispatched`` is ``False`` when the inspector turned the call away
    before the command reached the guest (outside a window, invalid
    arguments, a write-pattern refusal, too long, no time left). The tool
    marks such a result :data:`NOT_DISPATCHED_DETAIL` so the verifier's
    command budget is not charged for it: two recorded checks lost a command
    each to a write-pattern refusal that read nothing. A command that was
    sent and FAILED is dispatched -- it may have run.
    """

    text: str
    is_error: bool
    dispatched: bool


class InspectImageOutcome(NamedTuple):
    """One visual ``inspect_command(image_path=...)`` answer."""

    text: str
    image: Any
    is_error: bool
    dispatched: bool


class VerifierInspector:
    """The verifier's guest reads, gated on the bridge's verification window.

    ``window`` returns the current verification round (``None`` outside one);
    a call outside a window is refused before anything reaches the guest.
    No lock is taken anywhere here -- see the module docstring.

    A GUEST CALL IS NEVER CANCELLED (PR #3837 round 3, live episode
    ``t31v-t003``). ``run_command`` is the supervisor's ``_mutating_call``,
    which POISONS the adapter session on any unclassified failure -- and a
    ``CancelledError`` is one. The verifier child is cancelled by its caps
    while an ``inspect_command`` may be mid-RPC; in that episode the cancel
    landed there, the session was poisoned silently, and the worker's very
    next command failed ("adapter session is poisoned"), wedging the bridge
    with no score. So every guest call runs as its own task, awaited through
    ``asyncio.shield``: cancelling the child abandons the WAIT, while the call
    settles under its own RPC deadline. :meth:`drain` is the other half: the
    arm awaits every in-flight call before the worker resumes, so the guest
    is quiescent again and the next worker command is not racing a verifier
    read. #3836 does the same for the worker's own commands at the action
    server; this channel bypasses that path by design (module docstring).

    THE DEADLINE KEEPS THE ENVELOPE. :meth:`begin` takes the verification's
    hard deadline (its start + ``wall_s`` + ``CANCEL_JOIN_S``). A call is
    clipped so its RPC deadline (``timeout +`` :data:`RUN_COMMAND_SLACK_S`)
    lands before it, and refused with the verdict cue when no time is left,
    so draining never extends the finish call past :func:`verifier_envelope_s`.
    """

    def __init__(
        self,
        *,
        run_command: RunCommand,
        window: Callable[[], int | None],
        record_event: RecordEvent | None = None,
        job_id: Callable[[], str | None] = lambda: None,
    ) -> None:
        self._run = run_command
        self._window = window
        self._record = record_event
        self._job_id = job_id
        self.mode: ReadonlyMode | None = None
        # The exact bwrap prefix that passed ``ensure_mode()``; every sandboxed
        # inspection wraps commands with this same variant.
        self._sandbox_wrapper: str = _BWRAP
        self._sandbox_variant: str | None = None
        self._window_start: dict[int, str] = {}
        self._reported: set[str] = set()
        self._inflight: set[asyncio.Task[Any]] = set()
        self._deadline: float | None = None
        # Preserved across ``drain()`` so ``finalize_round()`` still enforces
        # the round's envelope after ``drain()`` clears ``_deadline``.
        self._round_deadline: float | None = None
        # Set from this round's verified observation, never from model paths.
        self.evidence: VerifierEvidence | None = None

    def _wrap(self, command: str) -> str:
        return sandboxed(command, wrapper=self._sandbox_wrapper)

    def begin(self, deadline: float) -> None:
        """Open one verification: guest calls must settle by ``deadline``
        (``time.monotonic()``)."""

        self._deadline = deadline
        self._round_deadline = deadline

    async def _guest(self, command: str, timeout: float) -> Any:
        """One guest call: clipped to the deadline, tracked, never cancelled."""

        if self._deadline is not None:
            room = self._deadline - time.monotonic() - RUN_COMMAND_SLACK_S
            if room < 1.0:
                raise _NoTimeLeft
            timeout = min(timeout, room)
        operation = asyncio.ensure_future(self._run(command, timeout))
        self._inflight.add(operation)
        operation.add_done_callback(self._settled)
        # Shielded: a cancelled caller (the verifier child, cut by a cap)
        # stops waiting here; the RPC itself runs on to its own answer.
        return await asyncio.shield(operation)

    def _settled(self, operation: "asyncio.Task[Any]") -> None:
        self._inflight.discard(operation)
        # Retrieved so an abandoned call's failure is not an unhandled-task
        # warning; the caller that wanted it, if any, already has it.
        if not operation.cancelled():
            operation.exception()

    async def drain(self) -> int:
        """Wait for every in-flight guest call; return how many were awaited.

        Bounded by the deadline :meth:`begin` set (each call was clipped to
        settle before it). One still running at the deadline is LEFT running
        and recorded, never cancelled: cancelling it is exactly the poison
        this exists to prevent.

        Closes the verification: the deadline is cleared on the way out, so a
        later guest call (an ``ensure_mode`` re-probe after a cancelled first
        probe) is not clipped against a round that already ended (review
        round 3, N2) -- it gets its own unclipped bound, as the first probe.
        """

        try:
            pending = set(self._inflight)
            if not pending:
                return 0
            # Without a ``begin`` (a direct embedder), one call's longest RPC life.
            timeout = float(INSPECT_MAX_TIMEOUT_S) + RUN_COMMAND_SLACK_S
            if self._deadline is not None:
                timeout = max(0.0, self._deadline - time.monotonic())
            _done, still = await asyncio.wait(pending, timeout=timeout)
            if still:
                self._emit({"job_id": self._job_id(), "detached_in_flight": len(still)})
            return len(pending)
        finally:
            self._deadline = None

    async def ensure_mode(self) -> ReadonlyMode:
        """Probe once per episode; a failed probe is ``audit``, never a guess.

        Tries ``--unshare-user`` first (required on non-root Linux guests
        without setuid-root ``bwrap``) and falls back to the privileged wrapper
        only when ``bwrap`` itself failed to launch (exit code outside 0/3),
        before degrading to ``audit``. Both variants must pass the exact same
        behavioral enforcement probe (:data:`SANDBOX_TOKEN`).
        """

        if self.mode is None:
            probe_start = time.monotonic()
            row: dict[str, Any] = {"probe": True, "command": SANDBOX_PROBE}
            probe_output: str | None = None
            ok = False
            exit_code: int | None = None
            chosen_wrapper = _BWRAP_USERNS
            chosen_variant: str | None = None
            try:
                result = await self._guest(SANDBOX_PROBE, float(INSPECT_MAX_TIMEOUT_S))
                # ``result`` is untyped (the guest seam returns Any), so a
                # declared ``str | None`` would not narrow; bind a plain str.
                stdout = str(result.stdout or "").strip()
                probe_output = stdout
                exit_code = result.exit_code
                ok = exit_code == 0 and SANDBOX_TOKEN in stdout
                row["exit_code"] = exit_code
                if ok:
                    chosen_wrapper = _BWRAP_USERNS
                    chosen_variant = "userns"
                elif (
                    exit_code is not None
                    and exit_code not in (0, 3)
                    and not getattr(result, "timed_out", False)
                ):
                    # ``exit_code == 3`` means ``bwrap`` is absent; ``0`` means
                    # it ran but failed behavioral enforcement (WRITABLE /
                    # PID-SHARED / SOCKET-VISIBLE); ``None`` or ``timed_out``
                    # means the probe itself timed out or errored before a shell
                    # exit code. Any other exit (e.g. 1/2 when unprivileged
                    # userns is blocked) tries the privileged wrapper within the
                    # remaining probe budget.
                    remaining = float(INSPECT_MAX_TIMEOUT_S) - (time.monotonic() - probe_start)
                    if remaining >= 1.0:
                        row["fallback_attempted"] = True
                        row["primary_exit_code"] = exit_code
                        fb = await self._guest(SANDBOX_PROBE_FALLBACK, remaining)
                        fb_stdout = str(fb.stdout or "").strip()
                        probe_output = fb_stdout
                        row["command"] = SANDBOX_PROBE_FALLBACK
                        row["exit_code"] = fb.exit_code
                        if fb.exit_code == 0 and SANDBOX_TOKEN in fb_stdout:
                            ok = True
                            chosen_wrapper = _BWRAP_PRIVILEGED
                            chosen_variant = "privileged"
            except Exception as error:  # noqa: BLE001 -- an unreachable probe is no sandbox
                ok = False
                row["error"] = f"{type(error).__name__}: {error}"
            self.mode = "sandboxed" if ok else "audit"
            if ok:
                self._sandbox_wrapper = chosen_wrapper
                self._sandbox_variant = chosen_variant
            # The probe ran on the guest too, so it is on the record like any
            # verifier command, with the mode it decided.
            row["readonly_enforcement"] = self.mode
            if ok:
                row["guarantees"] = list(SANDBOX_GUARANTEES)
                if chosen_variant is not None:
                    row["sandbox_variant"] = chosen_variant
            elif probe_output is not None:
                # WHICH check failed (WRITABLE / PID-SHARED / SOCKET-VISIBLE),
                # so an ``audit`` episode says why it was not sandboxed.
                row["probe_output"] = probe_output[:200]
            self._emit(row)
        return self.mode

    async def _ensure_audit_window_start(self, round_: int) -> None:
        if round_ not in self._window_start:
            try:
                stamp = await self._guest("date +%s", 10.0)
                self._window_start[round_] = (stamp.stdout or "").strip() or "0"
            except _NoTimeLeft:
                raise
            except Exception:  # noqa: BLE001
                self._window_start[round_] = "0"

    async def _sweep_since(
        self, start: str, *, timeout: float = float(INSPECT_MAX_TIMEOUT_S)
    ) -> list[str] | None:
        sweep = (
            f'find "$HOME" /tmp -xdev -type f -newermt @{start} 2>/dev/null '
            "| grep -v -E '/\\.cache/|/\\.lop-ro-probe' | head -n 50"
        )
        try:
            result = await self._guest(sweep, timeout)
        except _NoTimeLeft:
            raise
        except Exception:  # noqa: BLE001 -- recorded as an unknown, never "clean"
            return None
        changed = [line for line in (result.stdout or "").splitlines() if line.strip()]
        fresh = [path for path in changed if path not in self._reported]
        self._reported.update(fresh)
        return fresh

    def _emit_audit_sweep_skipped(self, round_: int, reason: str) -> None:
        if self._record is not None:
            self._record(
                "verifier_audit_sweep",
                {
                    "job_id": self._job_id(),
                    "round": round_,
                    "readonly_enforcement": "audit",
                    "changed_files": None,
                    "mutation_detected": None,
                    "skipped": reason,
                },
            )

    async def finalize_round(
        self, round_: int, *, deadline: float | None = None
    ) -> list[str] | None:
        """Run the single end-of-round audit sweep when ``audit`` mode ran.

        Invoked once after :meth:`drain` at the end of a verification round so
        ``audit`` mode pays one ``find`` RPC per round instead of one after
        every ``inspect_command``. Idempotent: consumes the round's timestamp
        so a second call for the same round is a no-op.

        Enforces ``deadline`` (or the round deadline recorded by :meth:`begin`,
        preserved across :meth:`drain`) so the sweep never extends a finish call
        past :func:`verifier_envelope_s` / :data:`MCP_FINISH_DEADLINE_S`.
        """

        effective_deadline = self._round_deadline if deadline is None else deadline
        try:
            if self.mode != "audit":
                return None
            start = self._window_start.pop(round_, None)
            if start is None:
                return None
            if self._inflight:
                self._emit_audit_sweep_skipped(round_, "detached-in-flight")
                return None
            timeout = float(INSPECT_MAX_TIMEOUT_S)
            if effective_deadline is not None:
                room = effective_deadline - time.monotonic() - RUN_COMMAND_SLACK_S
                if room < 1.0:
                    self._emit_audit_sweep_skipped(round_, "deadline")
                    return None
                timeout = min(timeout, room)
            # Re-arm ``_deadline`` while the sweep runs so ``_guest`` clips to
            # the same bound and any caller ``drain()`` after mid-sweep
            # cancellation bounds its wait to ``effective_deadline``.
            prev_deadline = self._deadline
            if effective_deadline is not None:
                self._deadline = effective_deadline
            try:
                changed = await self._sweep_since(start, timeout=timeout)
            except _NoTimeLeft:
                self._deadline = prev_deadline
                self._emit_audit_sweep_skipped(round_, "deadline")
                return None
            except BaseException:
                if not self._inflight:
                    self._deadline = prev_deadline
                raise
            else:
                self._deadline = prev_deadline
            if self._record is not None:
                self._record(
                    "verifier_audit_sweep",
                    {
                        "job_id": self._job_id(),
                        "round": round_,
                        "readonly_enforcement": "audit",
                        "changed_files": changed,
                        "mutation_detected": None if changed is None else bool(changed),
                    },
                )
            return changed
        finally:
            self._round_deadline = None

    async def inspect(self, arguments: dict[str, Any]) -> tuple[str, bool]:
        """``(text, is_error)`` of one inspection; see :meth:`inspect_outcome`."""

        outcome = await self.inspect_outcome(arguments)
        return outcome.text, outcome.is_error

    async def inspect_outcome(self, arguments: dict[str, Any]) -> InspectOutcome:
        from local_operator.evaluation.adapters.api import MAX_COMMAND_LENGTH

        round_ = self._window()
        if round_ is None:
            return InspectOutcome(
                "inspect_command is only available while a completion check is running.",
                True,
                False,
            )
        command = arguments.get("command")
        timeout = arguments.get("timeout_s", INSPECT_DEFAULT_TIMEOUT_S)
        if (
            set(arguments) - {"command", "timeout_s"}
            or not isinstance(command, str)
            or not command.strip()
            or type(timeout) is not int
            or not 1 <= timeout <= INSPECT_MAX_TIMEOUT_S
        ):
            return InspectOutcome(
                "Invalid arguments: supply a command and an integer timeout_s "
                f"between 1 and {INSPECT_MAX_TIMEOUT_S}.",
                True,
                False,
            )
        mode = await self.ensure_mode()
        row: dict[str, Any] = {
            "job_id": self._job_id(),
            "round": round_,
            "command": command,
            "readonly_enforcement": mode,
        }
        # Both modes (review R1): in ``sandboxed`` the wrapper is the real
        # gate and this only saves a command; in ``audit`` it is the only one.
        if obvious_write(command):
            row.update(refused="write-pattern", exit_code=None, mutation_detected=None)
            self._emit(row)
            return InspectOutcome(
                "Refused: that command looks like it writes or changes state. "
                "Only read the deliverable.",
                True,
                False,
            )
        wire = command if mode == "audit" else self._wrap(command)
        if len(wire) > MAX_COMMAND_LENGTH:
            return InspectOutcome("Refused: the command is too long.", True, False)
        try:
            if mode == "audit":
                await self._ensure_audit_window_start(round_)
            result = await self._guest(wire, float(timeout))
        except _NoTimeLeft:
            row.update(refused="deadline", exit_code=None, mutation_detected=None)
            self._emit(row)
            return InspectOutcome(
                "No time left for another command: give your VERDICT now from what you "
                "have already seen, ending with the VERDICT line.",
                True,
                False,
            )
        except Exception as error:  # noqa: BLE001 -- the verifier is told, the row records
            row.update(exit_code=None, error=f"{type(error).__name__}: {error}")
            self._emit(row)
            # Sent, outcome unknown: it may have run, so it stays charged.
            return InspectOutcome(
                f"The target could not run the command ({type(error).__name__}).", True, True
            )
        row.update(exit_code=result.exit_code, timed_out=result.timed_out)
        # Per-command mutation is not measured here: ``sandboxed`` relies on the
        # probed wrapper guarantees, and ``audit`` runs one end-of-round sweep
        # via :meth:`finalize_round` instead of sweeping after every command.
        row["mutation_detected"] = None
        self._emit(row)
        text = (
            f"exit_code: {result.exit_code if result.exit_code is not None else 'none'}\n"
            f"timed_out: {str(result.timed_out).lower()}\n"
        )
        if result.error is not None:
            text += f"error: {result.error}\n"
        for stream in ("stdout", "stderr"):
            body = getattr(result, stream) or ""
            if len(body) > INSPECT_OUTPUT_CHARS:
                body = body[:INSPECT_OUTPUT_CHARS] + f"\n[TRUNCATED: {len(body)} chars]"
            text += f"{stream}:\n{body}\n"
        return InspectOutcome(text, False, True)

    def _build_image_read_wire(self, image_path: str, offset: int, mode: ReadonlyMode) -> str:
        from local_operator.imaging import IMAGE_SCREEN_MAX_EDGE

        raw_cmd = (
            f"python3 -c {shlex.quote(_READ_IMAGE_SCRIPT)} "
            f"{shlex.quote(image_path)} {offset} {_IMAGE_CHUNK_BYTES} "
            f"{MAX_IMAGE_FILE_BYTES} {IMAGE_SCREEN_MAX_EDGE} {_IMAGE_GUEST_RESIZE_THRESHOLD}"
        )
        return raw_cmd if mode == "audit" else self._wrap(raw_cmd)

    @staticmethod
    def _format_guest_image_error(image_path: str, reason: str) -> str:
        if reason == "NOT_FOUND":
            return f"Cannot inspect image {image_path!r}: file not found."
        if reason == "NOT_REGULAR":
            return f"Cannot inspect image {image_path!r}: not a regular file."
        if reason == "EMPTY":
            return f"Cannot inspect image {image_path!r}: file is empty."
        if reason.startswith("TOO_LARGE:"):
            size_str = reason.split(":", 1)[1]
            return (
                f"Cannot inspect image {image_path!r}: file exceeds the "
                f"{MAX_IMAGE_FILE_BYTES // (1024 * 1024)} MiB limit ({size_str} bytes)."
            )
        if reason == "NOT_IMAGE":
            return (
                f"Cannot inspect image {image_path!r}: unrecognized image format "
                "(expected PNG, JPEG, WebP, or GIF)."
            )
        if reason == "PERMISSION":
            return f"Cannot inspect image {image_path!r}: permission denied."
        return f"Cannot inspect image {image_path!r}: guest error ({reason})."

    async def inspect_image_outcome(self, arguments: dict[str, Any]) -> InspectImageOutcome:
        """Read a visual deliverable on the target machine and return a bounded frame."""

        from local_operator.evaluation.adapters.api import (
            MAX_COMMAND_LENGTH,
            bound_screen_frame,
        )
        from local_operator.harness.types import ImageContent

        round_ = self._window()
        if round_ is None:
            return InspectImageOutcome(
                "inspect_command is only available while a completion check is running.",
                None,
                True,
                False,
            )
        image_path = arguments.get("image_path")
        timeout = arguments.get("timeout_s", INSPECT_DEFAULT_TIMEOUT_S)
        if (
            set(arguments) - {"image_path", "timeout_s"}
            or not isinstance(image_path, str)
            or not image_path.strip()
            or "\x00" in image_path
            or type(timeout) is not int
            or not 1 <= timeout <= INSPECT_MAX_TIMEOUT_S
        ):
            return InspectImageOutcome(
                "Invalid arguments: supply a non-empty image_path (without NUL bytes) and "
                f"an optional integer timeout_s between 1 and {INSPECT_MAX_TIMEOUT_S}.",
                None,
                True,
                False,
            )
        mode = await self.ensure_mode()
        wire0 = self._build_image_read_wire(image_path, 0, mode)
        # Validate worst-case chunk offset length up front so a later chunk can
        # never exceed MAX_COMMAND_LENGTH mid-transfer.
        if (
            len(self._build_image_read_wire(image_path, MAX_IMAGE_FILE_BYTES, mode))
            > MAX_COMMAND_LENGTH
        ):
            return InspectImageOutcome("Refused: image_path is too long.", None, True, False)
        row: dict[str, Any] = {
            "job_id": self._job_id(),
            "round": round_,
            "image_path": image_path,
            "readonly_enforcement": mode,
            "mutation_detected": None,
        }

        assembled = bytearray()
        expected_total: int | None = None
        expected_digest: str | None = None
        chunks = 0
        dispatched = False

        while chunks < _IMAGE_MAX_CHUNKS:
            wire = (
                wire0
                if chunks == 0
                else self._build_image_read_wire(image_path, len(assembled), mode)
            )
            try:
                if chunks == 0 and mode == "audit":
                    await self._ensure_audit_window_start(round_)
                result = await self._guest(wire, float(timeout))
            except _NoTimeLeft:
                if not dispatched:
                    row.update(refused="deadline", exit_code=None)
                    self._emit(row)
                    return InspectImageOutcome(
                        "No time left for another command: give your VERDICT now from what you "
                        "have already seen, ending with the VERDICT line.",
                        None,
                        True,
                        False,
                    )
                row.update(error="deadline-mid-transfer", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    "No time left to finish reading the image: give your VERDICT now from what "
                    "you have already seen, ending with the VERDICT line.",
                    None,
                    True,
                    True,
                )
            except Exception as error:  # noqa: BLE001 -- the verifier is told, the row records
                row.update(exit_code=None, error=f"{type(error).__name__}: {error}", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"The target could not read {image_path!r} ({type(error).__name__}).",
                    None,
                    True,
                    True,
                )
            dispatched = True
            chunks += 1
            if getattr(result, "timed_out", False):
                row.update(exit_code=result.exit_code, timed_out=True, chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Timed out reading visual artifact {image_path!r}.", None, True, True
                )
            if getattr(result, "stdout_truncated", False):
                row.update(exit_code=result.exit_code, error="stdout-truncated", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: guest output was truncated.",
                    None,
                    True,
                    True,
                )
            result_error = str(getattr(result, "error", None) or "").strip()[:300]
            if result.exit_code != 0 or result_error:
                stderr_preview = str(getattr(result, "stderr", "") or "").strip()[:300]
                row.update(
                    exit_code=result.exit_code,
                    error=f"guest-error: {result_error}" if result_error else "guest-nonzero",
                    chunks=chunks,
                )
                self._emit(row)
                details = [part for part in (result_error, stderr_preview) if part]
                detail = f": {'; '.join(details)}" if details else ""
                exit_label = result.exit_code if result.exit_code is not None else "none"
                return InspectImageOutcome(
                    f"Failed to read visual artifact {image_path!r} "
                    f"(exit_code={exit_label}){detail}.",
                    None,
                    True,
                    True,
                )
            line = str(result.stdout or "").strip()
            if line.startswith("ERR:"):
                reason = line[4:]
                row.update(exit_code=0, error=reason, chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    self._format_guest_image_error(image_path, reason), None, True, True
                )
            if not line.startswith("OK:"):
                row.update(exit_code=0, error="malformed-response", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: unexpected response from target.",
                    None,
                    True,
                    True,
                )
            parts = line.split(":", 3)
            if len(parts) != 4:
                row.update(exit_code=0, error="malformed-header", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: malformed transfer header.",
                    None,
                    True,
                    True,
                )
            try:
                total = int(parts[1])
                digest = parts[2]
                chunk_bytes = base64.b64decode(parts[3], validate=True)
            except (ValueError, binascii.Error):
                row.update(exit_code=0, error="invalid-base64", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: invalid base64 payload from target.",
                    None,
                    True,
                    True,
                )
            if total <= 0 or total > MAX_IMAGE_FILE_BYTES:
                row.update(exit_code=0, error="invalid-total-size", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: invalid image size ({total} bytes).",
                    None,
                    True,
                    True,
                )
            if expected_total is None:
                expected_total = total
                expected_digest = digest
            elif total != expected_total or digest != expected_digest:
                row.update(exit_code=0, error="changed-during-read", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: file changed while being read.",
                    None,
                    True,
                    True,
                )
            if not chunk_bytes:
                row.update(exit_code=0, error="empty-chunk", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: incomplete transfer.",
                    None,
                    True,
                    True,
                )
            assembled.extend(chunk_bytes)
            if len(assembled) >= expected_total:
                break
            # Fail fast once chunk 1 (or any chunk) reveals the remaining wire
            # bytes cannot fit in the remaining bounded chunk budget (e.g. a
            # >5.76 MiB file on a guest without Pillow), avoiding up to 127
            # doomed guest RPCs.
            if (
                len(chunk_bytes) <= _IMAGE_CHUNK_BYTES
                and (expected_total - len(assembled))
                > (_IMAGE_MAX_CHUNKS - chunks) * _IMAGE_CHUNK_BYTES
            ):
                row.update(exit_code=0, error="exceeded-chunk-limit", chunks=chunks)
                self._emit(row)
                return InspectImageOutcome(
                    f"Cannot inspect image {image_path!r}: "
                    "image exceeded the bounded transfer size.",
                    None,
                    True,
                    True,
                )
        else:
            row.update(exit_code=0, error="exceeded-chunk-limit", chunks=chunks)
            self._emit(row)
            return InspectImageOutcome(
                f"Cannot inspect image {image_path!r}: image exceeded the bounded transfer size.",
                None,
                True,
                True,
            )

        raw_bytes = bytes(assembled[:expected_total])
        if hashlib.sha256(raw_bytes).hexdigest()[:16] != expected_digest:
            row.update(exit_code=0, error="digest-mismatch", chunks=chunks)
            self._emit(row)
            return InspectImageOutcome(
                f"Cannot inspect image {image_path!r}: transfer integrity check failed.",
                None,
                True,
                True,
            )
        try:
            bound = await asyncio.to_thread(bound_screen_frame, raw_bytes)
        except ValueError as error:
            row.update(exit_code=0, error=f"decode-failed: {error}", chunks=chunks)
            self._emit(row)
            return InspectImageOutcome(
                f"Cannot inspect image {image_path!r}: {error}.", None, True, True
            )

        w, h = bound.model_visible.width, bound.model_visible.height
        row.update(
            exit_code=0,
            timed_out=False,
            width=w,
            height=h,
            media_type=bound.media_type,
            bytes=len(bound.payload),
            chunks=chunks,
        )
        self._emit(row)
        image_block = ImageContent(
            data=base64.b64encode(bound.payload).decode("ascii"),
            mime_type=bound.media_type,
        )
        return InspectImageOutcome(
            f"Visual artifact: {image_path} ({w}x{h})", image_block, False, True
        )

    def _emit(self, row: dict[str, Any]) -> None:
        if self._record is not None:
            self._record("verifier_command", dict(row))

    def tool(self) -> Any:
        """The in-process ``AgentTool`` handed to the verifier child only."""

        from local_operator.harness.types import AgentTool, TextContent, ToolResult

        async def execute(  # type: ignore[no-untyped-def]
            tool_call_id, args, signal=None, on_update=None, context=None
        ):
            arguments = dict(args or {})
            selectors = [
                key for key in ("command", "image_path", "artifact_id") if key in arguments
            ]
            if len(selectors) > 1:
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_command",
                    content=[
                        TextContent(
                            text="Invalid arguments: supply only one of command, image_path, "
                            "or artifact_id."
                        )
                    ],
                    is_error=True,
                    details={NOT_DISPATCHED_DETAIL: True},
                )
            if "artifact_id" in arguments:
                item = (
                    next(
                        (
                            item
                            for item in self.evidence.items
                            if item.evidence_id == arguments["artifact_id"]
                        ),
                        None,
                    )
                    if self.evidence is not None
                    else None
                )
                if (
                    self._window() is None
                    or set(arguments) != {"artifact_id"}
                    or item is None
                    or (self._deadline is not None and time.monotonic() >= self._deadline)
                ):
                    return ToolResult(
                        tool_call_id=tool_call_id,
                        tool_name="inspect_command",
                        content=[
                            TextContent(
                                text="Unavailable artifact ID or invalid arguments. Use only a "
                                "registered evidence ID, without command, image_path, or timeout_s."
                            )
                        ],
                        is_error=True,
                        # Nothing was inspected: not a spent command.
                        details={NOT_DISPATCHED_DETAIL: True},
                    )
                self._emit(
                    {
                        "job_id": self._job_id(),
                        "round": self._window(),
                        "artifact_id": item.evidence_id,
                    }
                )
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_command",
                    content=[TextContent(text=f"Evidence ID: {item.evidence_id}"), item.content],
                )
            if "image_path" in arguments:
                img_outcome = await self.inspect_image_outcome(arguments)
                if img_outcome.is_error or img_outcome.image is None:
                    return ToolResult(
                        tool_call_id=tool_call_id,
                        tool_name="inspect_command",
                        content=[TextContent(text=img_outcome.text)],
                        is_error=True,
                        details=None if img_outcome.dispatched else {NOT_DISPATCHED_DETAIL: True},
                    )
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_command",
                    content=[TextContent(text=img_outcome.text), img_outcome.image],
                )
            outcome = await self.inspect_outcome(arguments)
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_command",
                content=[TextContent(text=outcome.text)],
                is_error=outcome.is_error,
                # Only a call that never reached the guest is marked; the
                # verifier's command budget refunds it (``counted_host_tools``).
                details=None if outcome.dispatched else {NOT_DISPATCHED_DETAIL: True},
            )

        return AgentTool(
            name="inspect_command",
            label="Inspect target",
            description=(
                "Inspect the machine where the task was done (read-only; never change anything). "
                "Supply exactly one of: "
                "(1) command: a READ-ONLY shell command (cat, ls, python3 -c to read a file, "
                f"pdftotext, unzip -p ...), optional timeout_s 1-{INSPECT_MAX_TIMEOUT_S}; "
                "(2) image_path: path to an image file on the target machine (PNG/JPEG/WebP/GIF, "
                "up to 20 MiB) to visually inspect rendered images, slides, charts, PDF page "
                f"renders, or screenshots directly, optional timeout_s 1-{INSPECT_MAX_TIMEOUT_S}; "
                "(3) artifact_id: a registered evidence ID (never a path or URL, without "
                "command, image_path, or timeout_s). The same inspection budget applies."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "A read-only shell command; mutually exclusive with "
                        "image_path and artifact_id.",
                    },
                    "image_path": {
                        "type": "string",
                        "description": "Path to a PNG/JPEG/WebP/GIF image file (<= 20 MiB) on "
                        "the target machine to inspect visually; mutually exclusive with "
                        "command and artifact_id.",
                    },
                    "artifact_id": {
                        "type": "string",
                        "description": "A registered evidence ID; mutually exclusive with "
                        "command, image_path, and timeout_s.",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": INSPECT_MAX_TIMEOUT_S,
                    },
                },
                "additionalProperties": False,
            },
            approval_tier="read",
            execute=execute,
        )
