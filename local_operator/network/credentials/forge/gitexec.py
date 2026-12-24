"""Git on the owner device, run for a borrower: clean settings, one forge, no surprises.

Nothing about the owner's own git setup applies here. The environment is built from nothing,
so a personal credential helper, URL rewrite, hook or proxy command cannot change what an
operation does or whose identity it uses.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from local_operator.network.credentials.forge import github_api, workers
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.packscan import MAX_OBJECT_BYTES
from local_operator.network.credentials.forge.workers import ForgeWorker

logger = logging.getLogger(__name__)

#: One pushed pack (the mesh file transfer's own cap, ``files.py``).
MAX_PACK_BYTES = 256 * 1024 * 1024
#: Git that talks to the forge. ``http.lowSpeed*`` ends a stalled transfer much earlier.
NETWORK_TIMEOUT_S = 1200.0
LOCAL_TIMEOUT_S = 600.0

#: Every owner git process gets these limits, not only pushes: a node can push large compressible
#: files and fetch them back. Values are git's own documented knobs (git-config):
#: pack.windowMemory 32 MiB per thread x 2 threads = 64 MiB; pack.deltaCacheSize 32 MiB total;
#: core.deltaBaseCacheLimit 16 MiB per thread = 32 MiB; core.bigFileThreshold 32 MiB means
#: larger objects stream and are never delta-compressed; core.packedGitLimit 128 MiB mapped at
#: once in 16 MiB windows. Worst case from those docs is roughly 256 MiB of working buffers
#: plus fixed process overhead, instead of multi-gigabyte defaults (32 TiB mapping, 512 MiB
#: big-file threshold, 256 MiB delta cache). Ordinary repositories stay usable because 32 MiB
#: still deltas normal source/binary files and the two threads keep packing moving.
OWNER_GIT_THREADS = 2

ALLOWED_PROTOCOLS: tuple[str, ...] = ("https",)

_TOKEN_ENV = "LOP_FORGE_TOKEN"
_USER_ENV = "LOP_FORGE_USER"
#: ``printf`` is a shell builtin, so the token goes from the environment to git's pipe and is
#: never an argument of any process.
_CREDENTIAL_HELPER = (
    '!f() { test "$1" = get && printf "username=%s\\npassword=%s\\n" '
    f'"${_USER_ENV}" "${_TOKEN_ENV}"; }}; f'
)
#: Needed to find git and reach the network at all; everything else is left behind.
_KEPT_ENV = (
    "PATH",
    "TMPDIR",
    "SYSTEMROOT",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
)

OID = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")


#: Faults that old git versions and importers left in many repositories. They are harmless to
#: read, and these objects are on the forge already, so refusing them would only shut the
#: repository out. Paths such as ``.git`` or ``..``, broken trees and tricks in ``.gitmodules``
#: stay errors. A PUSHED object gets no such allowance: ``index-pack --strict`` does not read this.
_LEGACY_FINDINGS = (
    "badDate",
    "badDateOverflow",
    "badEmail",
    "badName",
    "badTimezone",
    "extraHeaderEntry",
    "missingEmail",
    "missingNameBeforeEmail",
    "missingSpaceBeforeDate",
    "missingSpaceBeforeEmail",
    "missingTaggerEntry",
    "multipleAuthors",
    "nulInCommit",
    "zeroPaddedDate",
    "zeroPaddedFilemode",
)


def git_username(worker: ForgeWorker) -> str:
    return "oauth2" if worker.kind == "gitlab" else "x-access-token"


#: How each kind of forge gets the token git signs in with. A GitHub worker's stored secret is
#: an App private key, which must never be sent anywhere: without a source here, git for that
#: kind is refused rather than falling back to the stored secret.
TOKEN_SOURCES: dict[str, Callable[..., str]] = {
    "gitlab": lambda worker, root, _repo, *, write: workers.read_secret(worker, root),
    "github": github_api.git_token,
}


def git_token(worker: ForgeWorker, root: Path | None, repo: str, *, write: bool = False) -> str:
    """What git signs in with. On GitHub a token for ``repo`` alone, that can push only if
    ``write``; a GitLab token has one fixed reach."""
    source = TOKEN_SOURCES.get(worker.kind)
    if source is None:
        raise ForgeRefusal("forge_error", f"git is not available for {worker.name} yet")
    return source(worker, root, repo, write=write)


def remote_base(worker: ForgeWorker) -> str:
    return f"https://{worker.host}"


def remote_url(worker: ForgeWorker, repo: str) -> str:
    return f"{remote_base(worker)}/{repo}.git"


def _config(worker: ForgeWorker, *, auth: bool) -> list[tuple[str, str]]:
    entries = [
        ("core.hooksPath", os.devnull),
        ("core.attributesFile", os.devnull),
        ("core.fsmonitor", "false"),
        ("core.askPass", ""),
        # Maintenance detaches into a session of its own, out of reach of a cut-off.
        ("gc.auto", "0"),
        ("maintenance.auto", "false"),
        ("transfer.fsckObjects", "true"),
        ("fetch.fsckObjects", "true"),
        *((f"fetch.fsck.{finding}", "warn") for finding in _LEGACY_FINDINGS),
        ("receive.fsckObjects", "true"),
        # Keep fetched packs as packs; ``mirror`` counts and combines them.
        ("fetch.unpackLimit", "1"),
        # A redirect would carry the credential, and the repository check, somewhere else.
        # It also switches off alternates offered by an HTTP remote.
        ("http.followRedirects", "false"),
        ("http.lowSpeedLimit", "1000"),
        ("http.lowSpeedTime", "60"),
        ("transfer.bundleURI", "false"),
        ("submodule.recurse", "false"),
        ("fetch.recurseSubmodules", "false"),
        ("push.recurseSubmodules", "no"),
        ("push.followTags", "false"),
        ("push.gpgSign", "false"),
        ("protocol.allow", "never"),
        *((f"protocol.{name}.allow", "always") for name in ALLOWED_PROTOCOLS),
        ("credential.helper", ""),
        # Memory caps for every command (pack-objects in fetch and repack, index-pack, etc.).
        ("pack.threads", str(OWNER_GIT_THREADS)),
        ("pack.windowMemory", "32m"),
        ("pack.deltaCacheSize", "32m"),
        ("core.deltaBaseCacheLimit", "16m"),
        ("core.bigFileThreshold", "32m"),
        ("core.packedGitLimit", "128m"),
        ("core.packedGitWindowSize", "16m"),
    ]
    if auth:
        entries.append((f"credential.{remote_base(worker)}.helper", _CREDENTIAL_HELPER))
    return entries


def git_environment(
    worker: ForgeWorker,
    home: Path,
    *,
    token: str = "",
    quarantine: Path | None = None,
    mirror: Path,
) -> dict[str, str]:
    env = {name: os.environ[name] for name in _KEPT_ENV if name in os.environ}
    env.update(
        HOME=str(home),
        LC_ALL="C",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_SYSTEM=os.devnull,
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_ATTR_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        # A home folder can itself be a repository; its settings must not be found from here.
        GIT_CEILING_DIRECTORIES=str(home.parent),
        GIT_ALLOW_PROTOCOL=":".join(ALLOWED_PROTOCOLS),
        # A replacement ref could show the checks a different commit than the forge gets.
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
    )
    entries = _config(worker, auth=bool(token))
    env["GIT_CONFIG_COUNT"] = str(len(entries))
    for index, (key, value) in enumerate(entries):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    if token:
        env[_TOKEN_ENV] = token
        env[_USER_ENV] = git_username(worker)
    if quarantine is not None:
        env["GIT_OBJECT_DIRECTORY"] = str(quarantine)
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = str(mirror / "objects")
        # No single allocation above this, on every system: twice the largest object let in.
        env["GIT_ALLOC_LIMIT"] = str(2 * MAX_OBJECT_BYTES)
    return env


class OwnerGit:
    """Git for one job, against one mirror folder (which need not exist for ``ls-remote``)."""

    def __init__(self, worker: ForgeWorker, job: Any, mirror: Path) -> None:
        self.worker = worker
        self.job = job
        self.mirror = mirror
        #: Set while a push is checked: new objects land here, never in the mirror.
        self.quarantine: Path | None = None

    def run(
        self,
        *args: str,
        token: str = "",
        stdin: bytes | Path | None = None,
        stdout: Path | None = None,
        ok: Sequence[int] = (0,),
        what: str = "",
        repo: bool = True,
        timeout: float | None = None,
        file_bytes: int | None = None,
    ) -> Any:
        env = git_environment(
            self.worker,
            self.job.dir,
            token=token,
            quarantine=self.quarantine,
            mirror=self.mirror,
        )
        argv = ["git", *(["--git-dir", str(self.mirror)] if repo else []), *args]
        done = self.job.run(
            argv,
            env=env,
            cwd=self.job.dir,
            stdin=stdin,
            stdout=stdout,
            timeout=timeout or (NETWORK_TIMEOUT_S if token else LOCAL_TIMEOUT_S),
            limited=self.quarantine is not None,
            file_bytes=file_bytes,
        )
        if done.returncode not in ok:
            stderr = done.stderr.replace(token, "[redacted]") if token else done.stderr
            # Full text to the owner's log only: git's messages name local paths.
            logger.warning(
                "forge git %s failed (%s): %s", args[0], done.returncode, stderr[-2000:].strip()
            )
            said = " ".join(remote_lines(stderr))[:500]
            raise ForgeRefusal(
                "forge_error",
                f"{what or 'git ' + args[0]} failed on the owner device"
                + (f". {self.worker.host} said: {said}" if said else ""),
            )
        return done

    def lines(self, *args: str, stdin: bytes | None = None) -> list[str]:
        return self.run(*args, stdin=stdin).stdout.decode("utf-8", "replace").splitlines()


def remote_lines(stderr: str) -> list[str]:
    """What the FORGE said (``remote:`` lines), safe to print on the borrower's terminal."""
    found = []
    for line in re.split(r"[\r\n]", stderr):
        if line.startswith("remote:"):
            text = "".join(ch for ch in line[7:] if ch.isprintable()).strip()
            if text:
                found.append(text[:300])
    return found[-20:]


def unexpected_fields(fields: dict[str, Any], *allowed: str) -> None:
    """Refuse what this verb does not read, so nobody believes it was honoured."""
    extra = sorted(str(name)[:40] for name in fields if name not in allowed)
    if extra:
        raise ForgeRefusal("forge_error", f"{extra[0]!r} is not accepted here")
