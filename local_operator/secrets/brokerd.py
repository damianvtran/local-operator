"""``python -m local_operator.secrets.brokerd`` — the broker's process entry.

Its own module, rather than a ``__main__`` guard inside
:mod:`local_operator.secrets.broker`, so the daemon can be spawned by module
name without importing the CLI. It is started automatically by
:func:`local_operator.secrets.client.ensure_broker`; running it by hand is
useful for watching it in the foreground while debugging.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path
from types import FrameType

from local_operator import procname
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.secrets.broker import IDLE_SHUTDOWN_S, run_broker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local-operator-secretd")
    parser.add_argument(
        "--idle-shutdown",
        type=float,
        default=IDLE_SHUTDOWN_S,
        help="Exit after this many seconds with no sessions and no requests (0 disables)",
    )
    # The two successor switches are passed ONLY by `secrets.roll.roll_broker`,
    # a local process holding `broker.lock` (security R6: no protocol op or
    # remote frame can start a roll). `--bind` is the temp rendezvous beside the
    # live socket; `--successor-of` names the broker this one will replace.
    parser.add_argument("--bind", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--successor-of", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    # Anchor relative CLI/env paths with ``os.path.abspath`` (never
    # ``Path.resolve``, which would rewrite macOS ``/var/folders`` symlinks and
    # alter ``_runtime_fallback_dir``'s socket digest), then shed any inherited
    # working directory so even manual ``python -m local_operator.secrets.brokerd``
    # launches never pin a caller's worktree or temporary directory open.
    bind_path = Path(os.path.abspath(args.bind)) if args.bind else None
    env_cfg = os.environ.get(CONFIG_DIR_ENV)
    base = Path(os.path.abspath(env_cfg)) if env_cfg and not os.path.isabs(env_cfg) else None
    with suppress(OSError):
        os.chdir(os.path.abspath(os.sep))

    def _terminate(signum: int, frame: FrameType | None) -> None:
        """Turn SIGTERM into the same clean path as Ctrl-C.

        Without this the default disposition kills the process outright, the
        socket file survives as a corpse, and the next broker has to reap it.
        Reaping is implemented anyway (a SIGKILL cannot be handled), but the
        ordinary shutdown should not depend on it.
        """
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)

    # Linux only, and it does NOT replace the argv label the parent set in
    # `client._spawn_broker` — the two are independent name axes (see
    # `procname`). `prctl(PR_SET_NAME)` does not survive an exec, so a child
    # that wants a `comm` must set its own; without this the broker's `comm` is
    # whatever image it was exec'd through, which for a branded launch is the
    # bare product name. `comm` truncates at 15 bytes so only BRAND fits there,
    # which is exactly why the argv label carries the detail and this call
    # carries only the family name.
    procname.brand_this_process()

    return run_broker(
        base,
        idle_shutdown_s=args.idle_shutdown,
        bind_path=bind_path,
        predecessor_pid=args.successor_of,
    )


if __name__ == "__main__":
    sys.exit(main())
