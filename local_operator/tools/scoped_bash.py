"""A lifetime handle for one background bash process group, never a PID lookup.

The keeper is the original session leader. Outsiders cannot join its group,
and even an exited/reaped wrapper cannot release the leader's identity. The
only stop operation available to the harness is closing its end of a private
channel. No startup sweep or saved job record can replay that capability.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import signal
import socket
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from local_operator import owned_process_group
from local_operator.harness.jobs import BashScopeReceipt

# Run the already-loaded literal, not a script found via the project, PATH,
# PYTHONPATH, user site or a mutable on-disk helper. The launcher has an empty
# environment. Even the payload's env goes over the socket, never the argv.
# The one optional inherited FD is the existing heavy lease, not our channel.
_KEEPER = r"""
import json, os, signal, socket, subprocess, sys, threading

def leader():
    return os.getpid() > 1 and os.getpid() == os.getpgrp() == os.getsid(0)

if not leader():
    sys.exit(1)
control = socket.socket(fileno=int(sys.argv[1]))
control.set_inheritable(False)
stream = control.makefile('rb')
line = stream.readline()
if not line.endswith(b'\n'):
    sys.exit(0)  # no complete launch (e.g. cancelled before runner entry)
argv, env, lease_fds = json.loads(line)
child = subprocess.Popen(argv, env=env, pass_fds=lease_fds, close_fds=True)

def reap():
    code = child.wait()
    try:
        control.sendall(b'exit=%d\n' % code)
    except OSError:
        pass  # owner died; the main thread gets EOF

try:
    threading.Thread(target=reap, daemon=True).start()
    stream.read(1)  # EOF on cancellation, timeout, or owner death
finally:
    if not leader():
        sys.exit(1)
    try:
        control.sendall(b'stop\n')
    finally:
        # Zero addresses ONLY our current group, including this keeper. Never
        # discover, follow or signal a process that has left it.
        os.kill(0, signal.SIGKILL)
"""


class Lease:
    def __init__(self, receipt: BashScopeReceipt) -> None:
        self.receipt = receipt
        self._channel, self._child = socket.socketpair()
        self._channel.setblocking(False)
        self._pending = b""
        self._stopping = False
        self._ack = False

    async def spawn(self, cwd: str, options: dict[str, Any]) -> asyncio.subprocess.Process:
        """Start only the keeper. No payload until the registered runner starts."""
        with self._child:
            if options.get("start_new_session") is not True or not os.path.isabs(sys.executable):
                raise OSError("scoped bash needs an isolated interpreter and a new session")
            fd = self._child.fileno()
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "-S",
                "-c",
                _KEEPER,
                str(fd),
                cwd=cwd,
                env={},
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **{**options, "pass_fds": (*options.get("pass_fds", ()), fd)},
            )
        # Apply gentle nice to the keeper's session/process group before
        # ``launch()`` spawns the payload so the payload and all its
        # descendants inherit it without touching ``preexec_fn``.
        if proc.returncode is None:
            owned_process_group.apply_tool_nice(proc.pid)
        return proc

    async def launch(
        self, argv: Sequence[str], env: Mapping[str, str], lease_fds: tuple[int, ...]
    ) -> None:
        self.receipt.stop = "unverified"
        data = json.dumps([argv, env, lease_fds]).encode("ascii") + b"\n"
        await asyncio.get_running_loop().sock_sendall(self._channel, data)

    def poll(self) -> None:
        """Drain the two possible keeper records on the job's existing tick."""
        with contextlib.suppress(OSError):
            while chunk := self._channel.recv(io.DEFAULT_BUFFER_SIZE):
                *records, self._pending = (self._pending + chunk).split(b"\n")
                for record in records:
                    if record.startswith(b"exit="):
                        self.receipt.shell_exit = int(record[5:])
                    elif record == b"stop" and self._stopping:
                        self._ack = True

    def stop(self) -> None:
        # Half-close so the reply remains readable. Idempotent across watchdogs,
        # cancellation and a second cancellation interrupting cleanup itself.
        if not self._stopping:
            self._stopping = True
            with contextlib.suppress(OSError):
                self._channel.shutdown(socket.SHUT_WR)

    def close(self, returncode: int | None = None) -> None:
        self.poll()
        self._channel.close()
        # Neither a cancelled row nor a dead keeper alone proves a group signal.
        # The receipt does not claim that individual workers exited.
        if self._ack and returncode == -signal.SIGKILL:
            self.receipt.stop = "group signalled"
