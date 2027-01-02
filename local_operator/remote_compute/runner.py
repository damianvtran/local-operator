"""Radient Cloud runner supervisor (``python -m local_operator.remote_compute.runner``).

Implements the strict eight-step startup and lifecycle contract of RFC §3.2 on
one Fargate task per session segment. Failure at any isolation step exits
non-zero BEFORE launching ``mobile/daemon`` or any agent turn.

SECURITY INVARIANTS (do not relax without security review):
- ``LOP_RUN_TOKEN`` (and ``RADIENT_API_KEY``) never survive into this process's
  initial ``execve`` ``envp``: the first image scrubs ``os.environ`` and performs
  ONE ``execve`` re-exec passing the token over an inherited pipe fd. Linux
  ``/proc/self/environ`` therefore never contains either name or value.
- ``PR_SET_DUMPABLE=0`` and ``PR_SET_NO_NEW_PRIVS=1`` are set via ``ctypes``
  before token load on Linux and verified non-zero-free; non-Linux platforms
  skip cleanly (developer machines only).
- ``mobile_password`` is random per boot, lives ONLY in supervisor heap, and is
  never written to ``config.yml``, disk or logs. ``mobile/daemon`` binds
  ``127.0.0.1:4098`` only; ``Gateway`` binds ``127.0.0.1:<gateway_port>`` only.
- Model tool/bash children get only the 6 base vars via nested
  ``values.shell_environment = {mode: allowlist, inherit: [], exclude: []}``
  plus R-I3b spawn-site filters. The ``lop`` session-runtime child inherits
  ``RADIENT_API_KEY`` / ``RADIENT_API_BASE_URL`` in-process via ``os.environ``
  (``setenv`` heap only, never initial ``envp``).
- Snapshots and restores never carry run-token bytes, absolute/``..`` paths,
  escaping links or device nodes. Only ``fresh``/``restored``/``history_only``
  truth-gated ``restore_state`` values are reported.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import hashlib
import importlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Any

import httpx

from local_operator.remote_compute.runner_idle import RunnerIdle
from local_operator.tunnels.errors import RequestFailed

if TYPE_CHECKING:
    from local_operator.harness.types import AgentMessage
    from local_operator.session.attachments import AttachmentStore

logger = logging.getLogger("local_operator.remote_compute.runner")


def _log_phase(name: str, started: float) -> float:
    """Log one runner startup phase duration and return the next start mark.

    Startup latency is only diagnosable from logs (step-3 probes alone measured
    p50 22s across real window-B tasks), so each phase emits an INFO line with
    its label and elapsed seconds; never tokens, config or probe payloads.
    """
    now = time.monotonic()
    logger.info("runner phase %s %.2fs", name, now - started)
    return now


# -- Constants ----------------------------------------------------------------

ENV_SERVER_BASE_URL = "LOP_CLOUD_SERVER_BASE_URL"
ENV_RUN_TOKEN = "LOP_RUN_TOKEN"
ENV_RUN_TOKEN_FD = "LOP_RUN_TOKEN_FD"
ENV_REEXECED = "LOP_RUNNER_REEXECED"
ENV_SESSION_ID = "LOP_CLOUD_SESSION_ID"
ENV_GENERATION = "LOP_CLOUD_GENERATION"

DEFAULT_CLOUD_SERVER_BASE_URL = "https://api.radienthq.com"
MOBILE_LOOPBACK_HOST = "127.0.0.1"
MOBILE_LOOPBACK_PORT = 4098
DEFAULT_GATEWAY_PORT = 4100

#: Runner loopback daemon idle/stream settings (RFC §3.2).
DAEMON_TIMEOUT_KEEP_ALIVE = 75
RUNNER_MAX_STREAM_SECONDS = 1800.0

#: Cadence constants from RFC §3.2 runtime duties.
HEARTBEAT_INTERVAL_S = 15.0
GATEWAY_LEASE_RENEW_INTERVAL_S = 5.0
DIRTY_SNAPSHOT_INTERVAL_S = 60.0
#: Credential-lease re-poll cadence (design §4.7: every 60 s).
CREDENTIAL_LEASE_REFRESH_INTERVAL_S = 60.0
ROLL_DRAIN_BEFORE_DEADLINE_S = 300.0
DEFAULT_SEGMENT_DURATION_S = 7200.0
GRACEFUL_DRAIN_BUDGET_S = 90.0  # inside Fargate stopTimeout 120

#: Linux prctl option numbers (uapi/linux/prctl.h).
PR_GET_DUMPABLE = 3
PR_SET_DUMPABLE = 4
PR_SET_NO_NEW_PRIVS = 38
PR_GET_NO_NEW_PRIVS = 39

#: Exact 6 base vars in `shell_env.BASE_ALLOWLIST` (asserted in tests).
SHELL_ALLOWLIST_KEYS: tuple[str, ...] = ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER")

#: Anchored hostname pattern for `LOP_CLOUD_SERVER_BASE_URL` (RFC §3.2 L164/L168).
_ALLOWED_PROD_HOST_RE = re.compile(
    r"^(?:api\.radienthq\.com|rc-[a-z0-9](?:[a-z0-9-]{0,61})\.radienthq\.com)$"
)
_FORBIDDEN_URL_CHARS = re.compile(r"[\s\x00-\x1f\x7f%\\]")
_HEX_12_RE = re.compile(r"^[0-9a-f]{12}$")

#: Heavy regenerable caches excluded from workspace snapshots (NEVER `.git`).
SNAPSHOT_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {"node_modules", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache", "tmp"}
)

#: Lock/pid/socket files excluded from session transcript archives.
_SESSION_EXCLUDED_SUFFIXES: tuple[str, ...] = (".lock", ".pid", ".sock")
_SESSION_EXCLUDED_NAMES: frozenset[str] = frozenset({".execution-lease", ".writer-lease"})

_SNAPSHOT_MAX_MEMBERS = 50_000
_SNAPSHOT_MAX_EXPANDED_BYTES = 4 * 1024 * 1024 * 1024
_SYNC_MAX_BODY_BYTES = 480 * 1024  # stay safely under server's 512 KiB cap
_PRESIGN_ALLOWED_GET_HOSTS_NOTE = "S3 presigned URLs never receive Radient bearer headers"


class RunnerBootError(ValueError):
    """A fixed-literal boot failure (never carries server body or token text)."""


class _IncompleteCheckpoint(RunnerBootError):
    """The service refused a mixed pair before issuing a bootstrap."""


class UnsafeSnapshotError(RuntimeError):
    """Snapshot archive or member violates containment/hash/token rules."""


class IsolationProbeError(RuntimeError):
    """A step-3 isolation probe failed; boot must abort non-zero."""


# -- Small pure helpers -------------------------------------------------------


def validate_cloud_server_base_url(raw: str | None) -> str:
    """Validate `LOP_CLOUD_SERVER_BASE_URL` to a bare origin (no path/trailing `/`).

    https required except loopback `127.0.0.1`/`localhost` (unit tests/local E2E).
    Rejects userinfo, query, fragment, whitespace, `%`-escapes, backslashes,
    trailing-dot hosts and suffix lookalikes like `api.radienthq.com.evil`.
    """
    value = (raw or "").strip() if raw is not None else DEFAULT_CLOUD_SERVER_BASE_URL
    if not value:
        value = DEFAULT_CLOUD_SERVER_BASE_URL
    if _FORBIDDEN_URL_CHARS.search(value):
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL contains forbidden characters.")
    try:
        u = urllib.parse.urlsplit(value)
        port = u.port  # validates numeric port range, raises ValueError on junk
    except ValueError as exc:
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL is not a valid URL.") from exc
    hostname = (u.hostname or "").lower()
    if not hostname or hostname.endswith("."):
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL host is empty or has a trailing dot.")
    if u.username is not None or u.password is not None:
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL must not carry userinfo.")
    if u.query != "" or u.fragment != "" or u.path not in ("", "/"):
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL must be a bare origin without path/query.")
    from local_operator.remote_compute.config import is_loopback_host

    # Why `is_loopback_host` rather than a `127.` prefix: a dotted DNS name like
    # `127.0.evil.com` has 3 dots and would pass a text prefix check over plain http.
    is_loopback = is_loopback_host(hostname)
    if u.scheme == "http":
        if not is_loopback:
            raise RunnerBootError(
                "LOP_CLOUD_SERVER_BASE_URL http scheme is allowed only on loopback."
            )
        if port is not None and not (1 <= port <= 65535):
            raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL port out of range.")
        # RFC 3986 requires brackets around IPv6 literals in netloc; urlsplit()
        # strips them from `.hostname`, so restore them or urlsplit fails on re-parse.
        host_part = f"[{hostname}]" if ":" in hostname else hostname
        netloc = host_part if port is None else f"{host_part}:{port}"
        return f"http://{netloc}"
    if u.scheme != "https":
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL must use https://.")
    if not _ALLOWED_PROD_HOST_RE.fullmatch(hostname):
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL hostname is not an approved Radient host.")
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    netloc = host_part if port in (None, 443) else f"{host_part}:{port}"
    return f"https://{netloc}"


def is_hex_session_id(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX_12_RE.fullmatch(value))


def is_valid_daemon_session_id(value: object) -> bool:
    if not isinstance(value, str) or not is_hex_session_id(value):
        return False
    from local_operator.resume import is_session_id_shape

    return is_session_id_shape(value)


def build_runner_config_values(origin: str) -> dict[str, Any]:
    """Nested `values:` block required by config manager (flat keys are dropped)."""
    return {
        "radient_base_url": f"{origin}/v1",
        "shell_environment": {"mode": "allowlist", "inherit": [], "exclude": []},
        "classification": {"auto": False},
    }


def write_runner_config(
    config_dir: Path, origin: str, *, resume_model_id: str | None = None
) -> Path:
    """Atomically write `config.yml` with nested `values` (mode 0600, no secrets)."""
    import yaml

    from local_operator.yaml_io import yaml_safe_load

    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = config_dir / "config.yml"
    existing: dict[str, Any] = {}
    if resume_model_id is not None:
        # /resume sends only an ID. Passive laptop history deliberately drops
        # selected_model, and an early paired checkpoint may not have one yet.
        # Supply only the authenticated Pass fallback, never a flag that would
        # override a paired journal's own selection, or settings from the copy.
        existing = {"hosting": "radient", "model_name": resume_model_id}
    elif path.exists():
        try:
            loaded = yaml_safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("values"), dict):
                existing = dict(loaded["values"])
        except Exception:  # noqa: BLE001 — malformed prior file never blocks fresh values
            existing = {}
    existing.update(build_runner_config_values(origin))
    fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=str(config_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            yaml.safe_dump({"values": existing}, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


# -- Linux prctl + fd token hygiene -------------------------------------------


def _libc_prctl() -> Any:
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    prctl.restype = ctypes.c_int
    return prctl


def apply_prctl_hardening(*, platform: str | None = None) -> dict[str, int]:
    """Set PR_SET_DUMPABLE=0 then PR_SET_NO_NEW_PRIVS=1; verify non-zero return aborts.

    Called BEFORE reading the run token on Linux (RFC §6.1 L320). No-op on
    non-Linux developer platforms so macOS unit tests exercise the rest.
    """
    plat = platform or sys.platform
    if not plat.startswith("linux"):
        return {}
    prctl = _libc_prctl()
    if prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RunnerBootError("prctl(PR_SET_DUMPABLE, 0) failed.")
    if prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise RunnerBootError("prctl(PR_SET_NO_NEW_PRIVS, 1) failed.")
    return {f"prctl_{PR_SET_DUMPABLE}": 0, f"prctl_{PR_SET_NO_NEW_PRIVS}": 1}


def read_prctl_int(option: int, *, platform: str | None = None) -> int | None:
    plat = platform or sys.platform
    if not plat.startswith("linux"):
        return None
    return int(_libc_prctl()(option, 0, 0, 0, 0))


def read_token_from_fd(fd: int, *, close_fd: bool = True) -> str:
    """Read the run token from an inherited pipe fd until EOF, then close it."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > 1024 * 1024:
                raise RunnerBootError("Run token channel exceeded size bound.")
            chunks.append(chunk)
    except OSError as exc:
        raise RunnerBootError("Run token fd could not be read.") from exc
    finally:
        if close_fd:
            try:
                os.close(fd)
            except OSError:
                pass
    token = b"".join(chunks).decode("utf-8", "strict").strip()
    if not token:
        raise RunnerBootError("Run token channel was empty.")
    return token


# cloud-entrypoint.sh puts the venv and git wrapper first, then the remaining
# system directories from python:3.12-slim (none for an empty PATH).
_CLOUD_PATH = "/opt/lop/bin:/usr/local/bin:/usr/bin:/bin"
_CLOUD_IMAGE_PATH = "/opt/lop/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/sbin:/usr/bin:/bin"
_CLOUD_TOKENIZER_CACHE = "/opt/tiktoken-cache"


def _has_baked_tokenizer() -> bool:
    """Check the image's cl100k_base seed, never an inherited cache location."""
    # tiktoken names the file by SHA-1 of the public ranks URL and verifies its
    # SHA-256 on read. The non-root task must not be able to replace it or
    # redirect any component into /workspace. Never follow a link to check it.
    cache = Path(_CLOUD_TOKENIZER_CACHE)
    seed = cache / "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
    try:
        for path, kind in (
            (cache.parent, stat.S_ISDIR),
            (cache, stat.S_ISDIR),
            (seed, stat.S_ISREG),
        ):
            info = os.lstat(path)
            if not kind(info.st_mode) or info.st_uid != 0 or os.access(path, os.W_OK):
                return False
        return os.access(seed, os.R_OK)
    except OSError:
        return False


def build_reexec_env(base_env: Mapping[str, str], *, token_fd: int) -> dict[str, str]:
    """Allowlisted minimal env for the single token-scrub re-exec.

    NEVER copy ``os.environ`` through a denylist: ``PYTHONPATH`` (``sitecustomize.py``),
    ``PYTHONHOME``, ``PYTHONSTARTUP``, ``PYTHONINSPECT``, ``LD_PRELOAD`` or ``BASH_ENV``
    execute attacker-controlled code BEFORE the child's first line scrubs the token,
    while ``LOP_RUN_TOKEN`` is still in its inherited envp. Explicit allowlist only.
    """
    allow_keys = (
        "PATH",
        "HOME",
        "LOGNAME",
        "USER",
        "TMPDIR",
        "LOCAL_OPERATOR_CONFIG_DIR",
        "LOP_CLOUD_SERVER_BASE_URL",
        "LOP_CLOUD_SESSION_ID",
        "LOP_CLOUD_GENERATION",
        "LOP_CLOUD_WORKSPACE",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "LOP_RUN_TOKEN_PARAMETER_ARN",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN",
        "ECS_CONTAINER_METADATA_URI_V4",
        "ECS_CONTAINER_METADATA_URI",
    )
    clean: dict[str, str] = {
        k: str(base_env[k])
        for k in allow_keys
        if base_env.get(k) is not None and str(base_env.get(k)) != ""
    }
    clean.setdefault("PATH", _CLOUD_PATH)
    # Do not allowlist these names: only restore the image's exact constants.
    # Otherwise the session can rediscover PATH via a login shell or block on
    # a network fetch despite the image having primed both before token load.
    if base_env.get("LOCAL_OPERATOR_PATH_PRIMED") == "1" and clean["PATH"] in (
        _CLOUD_PATH,
        _CLOUD_IMAGE_PATH,
    ):
        clean["LOCAL_OPERATOR_PATH_PRIMED"] = "1"
    if base_env.get("TIKTOKEN_CACHE_DIR") == _CLOUD_TOKENIZER_CACHE and _has_baked_tokenizer():
        clean["TIKTOKEN_CACHE_DIR"] = _CLOUD_TOKENIZER_CACHE
    clean.setdefault("LANG", "C.UTF-8")
    clean["TERM"] = "xterm-256color"
    clean[ENV_REEXECED] = "1"
    clean[ENV_RUN_TOKEN_FD] = str(int(token_fd))
    return clean


def self_environ_contains(needle: bytes) -> bool:
    """Whether Linux `/proc/self/environ` contains `needle` (False off procfs)."""
    try:
        with open("/proc/self/environ", "rb") as fh:
            return needle in fh.read()
    except OSError:
        return False


# -- Snapshot safe extract + build --------------------------------------------


def _zstd_module() -> Any | None:
    try:
        import importlib

        return importlib.import_module("compression.zstd")
    except ImportError:
        pass
    try:
        from backports import (
            zstd as _backport_zstd,  # pyright: ignore[reportMissingImports]
        )

        return _backport_zstd
    except ImportError:
        return None


def _forbidden_patterns(run_token: str) -> list[bytes]:
    out = [b"LOP_RUN_TOKEN="]
    if run_token:
        out.append(run_token.encode("utf-8"))
    # JWT bearer shape (run tokens and Radient OAuth JWTs are JWTs).
    return out


_JWT_RE = re.compile(rb"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")


def _stream_has_forbidden(data: bytes, needles: Sequence[bytes]) -> bool:
    for n in needles:
        if n and n in data:
            return True
    return bool(_JWT_RE.search(data))


def _safe_member_parts(name: str) -> tuple[str, ...]:
    """Validate POSIX tar member path; reject absolute, backslash, drive or `..`."""
    if not name or "\x00" in name or "\\" in name:
        raise UnsafeSnapshotError("Archive member has an invalid name.")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise UnsafeSnapshotError("Archive member has an absolute or drive path.")
    raw_parts = name.split("/")
    clean: list[str] = []
    for part in raw_parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise UnsafeSnapshotError("Archive member attempts parent traversal.")
        clean.append(part)
    return tuple(clean)


def _open_tar_stream(path: Path) -> tuple[tarfile.TarFile, Any]:
    """Open `.tar.zst` or `.tar` (or gzip) for streaming read.

    Returns `(tarfile, closer)` so the caller closes both even on exception.
    """
    raw = open(path, "rb")
    try:
        magic = raw.read(4)
        raw.seek(0)
        zstd = _zstd_module()
        if magic == b"\x28\xb5\x2f\xfd":
            if zstd is None:
                raise UnsafeSnapshotError("zstd snapshot received without zstd codec.")
            zf = zstd.ZstdFile(raw, mode="rb")
            tf = tarfile.open(fileobj=zf, mode="r|*")
            return tf, (tf, zf, raw)
        tf = tarfile.open(fileobj=raw, mode="r|*")
        return tf, (tf, raw)
    except BaseException:
        raw.close()
        raise


_PER_FILE_SNAPSHOT_CAP = 512 * 1024 * 1024


def _scan_stream_chunks(chunks: Any, needles: Sequence[bytes]) -> None:
    carry = max([1024] + [len(n) for n in needles]) + 64
    overlap = b""
    for chunk in chunks:
        if not chunk:
            continue
        window = overlap + chunk
        if _stream_has_forbidden(window, needles):
            raise UnsafeSnapshotError("Snapshot member contains forbidden token bytes.")
        overlap = window[-carry:]


def _scan_file_for_needles(fpath: Path, needles: Sequence[bytes]) -> None:
    def _gen():
        with open(fpath, "rb") as fh:
            while True:
                b = fh.read(1024 * 1024)
                if not b:
                    break
                yield b

    _scan_stream_chunks(_gen(), needles)


def safe_extract_archive(
    archive_path: Path | str,
    dest_dir: Path | str,
    *,
    run_token: str = "",
    allow_top_level_dirs: bool = True,
    reserved_dirs: frozenset[str] = frozenset(),
    scan_dir: Path | None = None,
) -> list[str]:
    """Safe streaming tar extract into `dest_dir` with pre-extract byte token scan.

    Refuses absolute, parent-traversal, symlink, hardlink, device or FIFO entries
    and duplicate paths; writes regular files with `O_TRUNC` + `O_NOFOLLOW` (so
    restoring over an existing workspace overwrites regular files without ever
    following symlinks). Scan in private scratch before publishing a file;
    an in-volume `scan_dir` must be reserved from workspace members.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    seen: set[str] = set()
    total = 0
    count = 0
    needles = _forbidden_patterns(run_token)
    tf, closer = _open_tar_stream(Path(archive_path))
    try:
        for member in tf:
            count += 1
            if count > _SNAPSHOT_MAX_MEMBERS:
                raise UnsafeSnapshotError("Archive has too many entries.")
            parts = _safe_member_parts(member.name)
            if not parts:
                continue
            rel_key = "/".join(parts)
            # The workspace and session archives are separate trust domains.
            # An older or forged workspace must not install config, session
            # records, grants or an ask log ahead of the history-only restore.
            if any(rel_key == d or rel_key.startswith(d + "/") for d in reserved_dirs):
                raise UnsafeSnapshotError("Workspace archive contains runtime state.")
            if rel_key in seen:
                raise UnsafeSnapshotError("Archive contains duplicate member path.")
            seen.add(rel_key)
            target = dest.joinpath(*parts)
            # Even a link within the volume could alias the reserved download
            # scratch or config under a different, otherwise ordinary name.
            if target.parent.resolve() != dest.resolve().joinpath(*parts[:-1]):
                raise UnsafeSnapshotError("Archive member has an unsafe parent.")
            if target.is_symlink():
                raise UnsafeSnapshotError("Archive target path is an existing symlink.")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True, mode=0o700)
                continue
            if not member.isfile():
                raise UnsafeSnapshotError("Archive contains non-regular or link member.")
            if target.exists() and target.stat().st_nlink > 1:
                raise UnsafeSnapshotError("Archive target is linked to another file.")
            if member.size < 0 or member.size > _PER_FILE_SNAPSHOT_CAP:
                raise UnsafeSnapshotError("Archive member size exceeds limit.")
            total += member.size
            if total > _SNAPSHOT_MAX_EXPANDED_BYTES:
                raise UnsafeSnapshotError("Archive uncompressed size exceeds limit.")
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            src = tf.extractfile(member)
            if src is None:
                raise UnsafeSnapshotError("Unreadable archive member.")
            with tempfile.TemporaryDirectory(
                prefix="member-scan-", dir=scan_dir or dest.parent
            ) as tmp_d:
                tmp_p = Path(tmp_d) / "m.bin"
                h = hashlib.sha256()
                nread = 0
                with open(tmp_p, "wb") as out_fh:
                    while True:
                        b = src.read(1024 * 1024)
                        if not b:
                            break
                        nread += len(b)
                        if nread > member.size or nread > _PER_FILE_SNAPSHOT_CAP:
                            raise UnsafeSnapshotError("Archive member exceeded declared size.")
                        h.update(b)
                        out_fh.write(b)
                _scan_file_for_needles(tmp_p, needles)
                flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
                with (
                    open(tmp_p, "rb") as in_fh,
                    os.fdopen(os.open(target, flags, 0o600), "wb") as out_fh,
                ):
                    shutil.copyfileobj(in_fh, out_fh, length=1024 * 1024)
    finally:
        for c in closer:
            try:
                c.close()
            except Exception:
                pass
    return sorted(seen)


def out_src_read(src: IO[bytes], size: int) -> bytes:
    return src.read(size)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_verified(
    client: httpx.Client,
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None,
    expected_size: int | None = None,
    max_bytes: int = _SNAPSHOT_MAX_EXPANDED_BYTES,
) -> str:
    """Download a presigned S3 GET URL and verify sha256 before writing `destination`.

    Streams into a `TemporaryDirectory` first so failed hash/size checks never
    leave partial bytes at `destination` and never need `.unlink()`. Never attaches
    Authorization/Cookie headers; plain http allowed on loopback only (`is_loopback_host`).
    """
    from local_operator.remote_compute.config import is_loopback_host

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("https", "http"):
        raise UnsafeSnapshotError("Presigned URL must use http(s).")
    if parsed.scheme == "http" and not is_loopback_host((parsed.hostname or "").lower()):
        raise UnsafeSnapshotError("Plain http presigned URL refused outside loopback.")

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dl-verified-", dir=str(dest.parent)) as tmp_dir:
        tmp_file = Path(tmp_dir) / "payload.bin"
        digest = hashlib.sha256()
        total = 0
        with client.stream("GET", url, timeout=httpx.Timeout(30.0, read=120.0)) as resp:
            if resp.status_code < 200 or resp.status_code >= 300:
                raise UnsafeSnapshotError(f"Snapshot download returned HTTP {resp.status_code}.")
            with open(tmp_file, "wb") as fh:
                for chunk in resp.iter_bytes(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise UnsafeSnapshotError("Snapshot download exceeded size cap.")
                    if expected_size is not None and total > expected_size:
                        raise UnsafeSnapshotError("Snapshot download exceeded expected size.")
                    digest.update(chunk)
                    fh.write(chunk)
        actual = digest.hexdigest()
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            raise UnsafeSnapshotError("Snapshot download sha256 mismatch.")
        if expected_size is not None and total != expected_size:
            raise UnsafeSnapshotError("Snapshot download size mismatch.")
        with open(tmp_file, "rb") as src_fh, open(dest, "wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
        return actual


_CLOUD_HISTORY = ".cloud-history-v1"


def _history_path(relative: str, checkpoint: str, *, seed: bool = False) -> str:
    """Preserve checkpoints without importing their executable sidecars.

    Only the conversation log and referenced media are ordinary history. An
    allowlist keeps a new permissions store from accidentally becoming a grant
    on restore. Quarantine at *write* too, so an older reader cannot replay an
    ask or consume approvals.json after rollback. Never mutate the live log.
    """
    if relative in {"transcript.jsonl", "transcript.jsonl.gz", "transcript.jsonl.zst"}:
        return relative
    if relative.startswith(("attachments/", _CLOUD_HISTORY + "/")):
        return relative
    # Keep the S4 seed's descriptive metadata and user files at their wire
    # paths. They confer no authority; the receiver still quarantines sidecars.
    if seed and (relative in {"title.json", "origin.json"} or relative.startswith("scratchpad/")):
        return relative
    return f"{_CLOUD_HISTORY}/{checkpoint}/{relative}.archive"


def _add_tree_to_tar(
    tf: tarfile.TarFile,
    src_root: Path,
    *,
    arc_prefix: str,
    exclude_dir_names: frozenset[str],
    exclude_session_locks: bool,
    forbidden_needles: Sequence[bytes],
    exclude_rel_dirs: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Add safe regular files/dirs to `tf`, scanning bytes for credentials."""
    manifest: list[dict[str, Any]] = []
    src_root = Path(src_root)
    if not src_root.is_dir():
        raise UnsafeSnapshotError(f"Snapshot source directory missing ({src_root.name}).")

    # Keep consecutive generations' history separate, even when both wrote
    # the same sidecar. Re-archiving a restored history must remain lossless.
    checkpoint = secrets.token_hex(16) if exclude_session_locks else ""
    for current, dirnames, filenames in os.walk(src_root, followlinks=False):
        base = Path(current)
        rel_dir = base.relative_to(src_root)
        keep_dirs: list[str] = []
        for d in sorted(dirnames):
            child_rel = (rel_dir / d).as_posix() if str(rel_dir) != "." else d
            if (
                d in exclude_dir_names
                or child_rel in exclude_rel_dirs
                or any(child_rel.startswith(p + "/") for p in exclude_rel_dirs)
                or Path(current, d).is_symlink()
            ):
                continue
            keep_dirs.append(d)
        dirnames[:] = keep_dirs
        arc_dir = (
            str(PurePosixPath(arc_prefix) / PurePosixPath(rel_dir.as_posix()))
            if str(rel_dir) != "."
            else arc_prefix
        )
        if arc_dir and arc_dir != ".":
            info = tarfile.TarInfo(arc_dir)
            info.type = tarfile.DIRTYPE
            info.mode = 0o700
            info.mtime = 0
            tf.addfile(info)
        for fname in sorted(filenames):
            if exclude_session_locks and (
                fname in _SESSION_EXCLUDED_NAMES
                or any(fname.endswith(sfx) for sfx in _SESSION_EXCLUDED_SUFFIXES)
            ):
                continue
            fpath = base / fname
            try:
                st = fpath.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size > _PER_FILE_SNAPSHOT_CAP:
                raise UnsafeSnapshotError("Snapshot member exceeds size limit.")
            _scan_file_for_needles(fpath, forbidden_needles)
            rel_file = fname if str(rel_dir) == "." else str(rel_dir / fname)
            if exclude_session_locks:
                rel_file = _history_path(rel_file, checkpoint)
            arc_name = (
                str(PurePosixPath(arc_prefix) / PurePosixPath(rel_file))
                if arc_prefix
                else PurePosixPath(rel_file).as_posix()
            )
            _safe_member_parts(arc_name)
            info = tarfile.TarInfo(arc_name)
            info.type = tarfile.REGTYPE
            info.mode = 0o600
            info.mtime = 0
            info.size = int(st.st_size)
            with open(fpath, "rb") as fh:
                tf.addfile(info, fh)
            manifest.append(
                {"path": arc_name, "size": int(st.st_size), "sha256": _sha256_file(fpath)}
            )
    return manifest


@dataclass
class BuiltArchive:
    path: Path
    sha256: str
    size_bytes: int
    file_manifest: list[dict[str, Any]] = field(repr=False)


def _compress_tar_to_archive(tar_tmp: Path, out_path: Path) -> None:
    zstd = _zstd_module()
    with open(tar_tmp, "rb") as src:
        if zstd is not None:
            # PEP 784 compress(data, level=...) and ZstdFile both exist on backports.zstd.
            compressor = zstd.ZstdCompressor(level=3)
            with open(out_path, "wb") as dst:
                if hasattr(compressor, "compress"):
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(compressor.compress(chunk))
                    if hasattr(compressor, "flush"):
                        dst.write(compressor.flush())
                else:  # pragma: no cover - defensive fallback
                    with open(tar_tmp, "rb") as _src_tar:
                        compressed = zstd.compress(_src_tar.read(), 3)  # type: ignore[attr-defined]
                    dst.write(compressed)
        else:
            import gzip

            # GzipFile.fileobj needs a binary file object, never a Path.
            with open(out_path, "wb") as raw_gz_out:
                with gzip.GzipFile(fileobj=raw_gz_out, mode="wb") as gz:
                    shutil.copyfileobj(src, gz)


def build_workspace_archive(
    workspace_dir: Path | str,
    dest_dir: Path | str,
    *,
    run_token: str = "",
    max_bytes: int = _SNAPSHOT_MAX_EXPANDED_BYTES,
    exclude_rel_dirs: frozenset[str] = frozenset(),
) -> BuiltArchive:
    """Build deterministic `.tar.zst` of `/workspace` after streaming token scan.

    Raw uncompressed tar lives in a `TemporaryDirectory` (auto-cleaned); compressed
    `.tar.zst` is written into `dest_dir` for caller upload and temp-dir cleanup.
    """
    import tempfile as _tf

    ddir = Path(dest_dir)
    ddir.mkdir(parents=True, exist_ok=True)
    needles = _forbidden_patterns(run_token)
    _fd, arc_name = tempfile.mkstemp(prefix="ws-arc-", suffix=".tar.zst", dir=str(ddir))
    os.close(_fd)
    arc_path = Path(arc_name)
    manifest: list[dict[str, Any]] = []
    with _tf.TemporaryDirectory(prefix="ws-raw-", dir=str(ddir)) as raw_tmp:
        raw_path = Path(raw_tmp) / "ws.tar"
        with tarfile.open(raw_path, "w", format=tarfile.PAX_FORMAT) as tf:
            manifest = _add_tree_to_tar(
                tf,
                Path(workspace_dir),
                arc_prefix="",
                exclude_dir_names=SNAPSHOT_EXCLUDED_DIR_NAMES,
                exclude_session_locks=False,
                forbidden_needles=needles,
                exclude_rel_dirs=exclude_rel_dirs,
            )
        _compress_tar_to_archive(raw_path, arc_path)
    if arc_path.stat().st_size > max_bytes:
        with open(arc_path, "wb"):
            pass
        raise UnsafeSnapshotError("Workspace archive exceeds max size.")
    return BuiltArchive(
        path=arc_path,
        sha256=_sha256_file(arc_path),
        size_bytes=arc_path.stat().st_size,
        file_manifest=manifest,
    )


def build_session_archive(
    sessions_root: Path | str,
    daemon_session_id: str,
    dest_dir: Path | str,
    *,
    run_token: str = "",
) -> BuiltArchive:
    """Build `.tar.zst` of ONLY `<sessions_root>/<daemon_session_id>` (never whole config)."""
    import tempfile as _tf

    if not is_hex_session_id(daemon_session_id):
        raise UnsafeSnapshotError("Invalid daemon session id.")
    sess_dir = Path(sessions_root) / daemon_session_id
    ddir = Path(dest_dir)
    ddir.mkdir(parents=True, exist_ok=True)
    _fd, arc_name = tempfile.mkstemp(prefix="ss-arc-", suffix=".tar.zst", dir=str(ddir))
    os.close(_fd)
    arc_path = Path(arc_name)
    needles = _forbidden_patterns(run_token)
    with _tf.TemporaryDirectory(prefix="ss-raw-", dir=str(ddir)) as raw_tmp:
        raw_path = Path(raw_tmp) / "session.tar"
        with tarfile.open(raw_path, "w", format=tarfile.PAX_FORMAT) as tf:
            _add_tree_to_tar(
                tf,
                sess_dir,
                arc_prefix=daemon_session_id,
                exclude_dir_names=frozenset(),
                exclude_session_locks=True,
                forbidden_needles=needles,
            )
        _compress_tar_to_archive(raw_path, arc_path)
    return BuiltArchive(
        path=arc_path,
        sha256=_sha256_file(arc_path),
        size_bytes=arc_path.stat().st_size,
        file_manifest=[],
    )


def _hoist_restored_attachments(session_dir: Path) -> int:
    """Copy restored ``attachments/`` blobs into the daemon's attachment store.

    A seeded laptop→cloud archive carries the transcript-referenced blobs as
    ``<sid>/attachments/<digest>.bin`` (+ ``<digest>.json`` sidecar) INSIDE the
    session archive (the mesh copy set). :func:`restore_session_transcript_archive`
    writes them under ``sessions/<sid>/attachments/`` — a path no reader resolves:
    the daemon's store is ``<config_dir>/attachments`` (``attachments.py``'s
    ``store_for_transcript_dir`` is ``<cfg>/attachments`` by construction and
    "NEVER root this at the session directory itself"). Hoist the two flat store
    file shapes there — regular files only, 32-hex digest names only, mode 0600,
    and never clobber a blob that is already in the store. Returns the count.
    """
    from local_operator.session.attachments import store_for_transcript_dir

    source = Path(session_dir) / "attachments"
    if source.is_symlink() or not source.is_dir():
        return 0
    store_root = store_for_transcript_dir(Path(session_dir)).root
    hoisted = 0
    for child in sorted(source.iterdir()):
        name = child.name
        stem, dot, suffix = name.partition(".")
        if (
            dot != "."
            or suffix not in ("bin", "json")
            or len(stem) != 32
            or any(ch not in "0123456789abcdef" for ch in stem)
        ):
            continue
        if child.is_symlink() or not child.is_file():
            continue
        try:
            store_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(
                store_root / name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
        except FileExistsError:
            continue  # an existing blob is never clobbered
        except OSError as exc:
            logger.warning("attachment hoist refused: %s", type(exc).__name__)
            continue
        try:
            with os.fdopen(fd, "wb") as dst, open(child, "rb") as src:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            hoisted += 1
        except OSError as exc:
            logger.warning("attachment hoist write failed: %s", type(exc).__name__)
    return hoisted


def _fresh_bootstrap(bootstrap: Mapping[str, Any]) -> bool:
    """No history to lose. A missing prior alone does not establish a new session."""
    config = bootstrap.get("session_config")
    latest = bootstrap.get("latest_snapshot")
    return (
        isinstance(config, Mapping)
        and config.get("prior_daemon_session_id") is None
        and "seed" not in config
        and isinstance(latest, Mapping)
        and latest
        == {
            "workspace_snapshot_id": None,
            "workspace_sha256": None,
            "session_snapshot_id": None,
            "session_sha256": None,
        }
        and bootstrap.get("last_mirror_cursor") in (None, "", 0)
    )


def _snapshot_binding(snapshot_id: Any, sha: Any) -> bool:
    if not isinstance(snapshot_id, str) or len(snapshot_id) != 36:
        return False
    try:
        parsed = uuid.UUID(snapshot_id)
    except ValueError:
        return False
    return (
        parsed.version == 4
        and str(parsed) == snapshot_id
        and isinstance(sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", sha) is not None
    )


def _has_seed_marker(session_config: Mapping[str, Any]) -> bool:
    seed = session_config.get("seed")
    return isinstance(seed, Mapping) and "session_only_snapshot_id" in seed


def _is_session_only_seed(
    bootstrap: Mapping[str, Any],
    session_config: Mapping[str, Any],
    latest: Mapping[str, Any],
) -> bool:
    """The authenticated control plane, never an archive, identifies the original copy."""
    seed = session_config.get("seed")
    if not isinstance(seed, Mapping):
        return False
    # Seed metadata outlives the first snapshot. Even generation one can have
    # a subsequent partial checkpoint, so require the exact marked UUID and
    # explicit null workspace pair. Reject legacy aliases and extra manifests.
    from local_operator.remote_compute.session_seed import COPY_TRIGGERS

    marker = seed.get("session_only_snapshot_id")
    generation = bootstrap.get("active_generation")
    prior = session_config.get("prior_daemon_session_id")
    sha = latest.get("session_sha256")
    expected = {
        "workspace_snapshot_id": None,
        "workspace_sha256": None,
        "session_snapshot_id": marker,
        "session_sha256": sha,
    }
    return (
        type(generation) is int
        and generation == 1
        and is_hex_session_id(prior)
        and seed.get("source_daemon_session_id") == prior
        and isinstance(seed.get("copy_trigger"), str)
        and seed["copy_trigger"] in COPY_TRIGGERS
        and _snapshot_binding(marker, sha)
        and latest == expected
    )


def _project_seed_history(source: Path, output: Path) -> bool:
    """Project a laptop journal into passive history before a daemon can see it.

    A transcript is also a runtime store: Session reads e.g. wake schedules,
    monitors and route changes directly from custom records on construction.
    Quarantining sidecars or skipping index rebuilds alone is not sufficient.
    The seed writer materializes a plain journal before packing the copy set.
    """
    from local_operator.harness.rows import is_harness_injection
    from local_operator.session import compression
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session.transcript import (
        CUSTOM_KIND_MESSAGE,
        ENTRY_COMPACTION,
        ENTRY_MESSAGE,
        ENTRY_PRUNE,
        TranscriptEntry,
        _entry_to_message,
    )

    if compression.archive_path(source) is not None:
        return False  # no shadow journal alongside the projected copy
    # A cut may name a rendered aside. Repoint it at the next retained
    # message, or use replay's null cut (just after the marker) if none
    # survives. Keep only IDs here, never the bodies of a large journal.
    cuts: dict[str, str | None] = {}
    pending: list[str] = []
    forward: set[str] = set()
    user_ids: set[str] = set()
    has_history = False
    needs_replay = False
    attachments = AttachmentStore(source / "attachments")
    with (
        compression.plain_path(source).open(encoding="utf-8") as journal,
        output.open("x", encoding="utf-8") as history,
    ):
        for line in journal:
            entry = TranscriptEntry.from_json(line, warn_malformed=False)
            if entry is None or not entry.id or entry.id in cuts:
                return False  # ambiguous IDs cannot establish provenance or a unique cut
            if entry.type == ENTRY_MESSAGE:
                if entry.payload.get(
                    "kind", CUSTOM_KIND_MESSAGE
                ) != CUSTOM_KIND_MESSAGE or is_harness_injection(entry.payload):
                    cuts[entry.id] = None
                    pending.append(entry.id)
                    continue
                # Decode without logging an archive-provided ID. Only resolve
                # staged media while still looking for the first usable row.
                check = TranscriptEntry("seed", entry.ts, entry.type, entry.payload)
                message = _entry_to_message(check, None if has_history else attachments)
                if message is None:
                    return False
                entry.payload.pop("producer_command_id", None)
                if entry.payload.get("role") == "user":
                    user_ids.add(entry.id)
                for skipped in pending:
                    cuts[skipped] = entry.id
                pending.clear()
                has_history = has_history or _has_message_content(message)
            elif entry.type == ENTRY_COMPACTION:
                needs_replay = True
                anchor = entry.payload.get("first_kept_entry_id")
                if anchor is not None:
                    if not isinstance(anchor, str):
                        return False
                    if anchor in cuts:
                        entry.payload["first_kept_entry_id"] = cuts[anchor]
                    else:
                        # Imported journals can point at the marker itself
                        # or a later row. Verify those exact IDs at EOF.
                        forward.add(anchor)
                # Removing the original custom rows also removes the journal's
                # injection-ID lookup. Never turn their stored copies into user
                # prompts. Preserve the cumulative count for normal replay's
                # elision notice, not the old aside's text or instructions.
                turns = entry.payload.get("preserved_user_turns")
                if turns:
                    if not isinstance(turns, list):
                        return False
                    kept = [
                        turn
                        for turn in turns
                        if isinstance(turn, dict)
                        and isinstance(turn.get("id"), str)
                        and turn["id"] in user_ids
                    ]
                    shed = entry.payload.get("preserved_turns_shed", 0)
                    if not isinstance(shed, int) or shed < 0:
                        return False
                    if len(kept) != len(turns):
                        entry.payload["preserved_user_turns"] = kept
                        entry.payload["preserved_turns_shed"] = shed + len(turns) - len(kept)
            elif entry.type == ENTRY_PRUNE:
                # A replacement can also erase the only usable message.
                needs_replay = True
            else:
                continue
            cuts[entry.id] = entry.id
            history.write(entry.to_json() + "\n")
    # An unresolved cut would make normal replay resurrect the entire prefix.
    return all(cuts.get(anchor) == anchor for anchor in forward) and (
        _has_replay_context(output.parent, attachments) if needs_replay else has_history
    )


def _has_message_content(row: AgentMessage) -> bool:
    """The streaming and post-cut paths must agree on a role-only row."""
    from local_operator.harness.types import AttachmentContent, Message, TextContent

    if not isinstance(row, Message):
        return False
    if any(call.id.strip() and call.name.strip() for call in row.tool_calls):
        return True
    for block in row.content:
        if isinstance(block, TextContent):
            if block.text.strip():
                return True
        elif isinstance(block, AttachmentContent):
            if (block.attachment or block.source_url or "").strip():
                return True
        elif block.data.strip():  # Missing image/audio bytes replay as an empty block.
            return True
    return False


def _has_replay_context(directory: Path, attachments: AttachmentStore | None = None) -> bool:
    """Test the effective replay, not the existence of pre-cut audit rows."""
    from local_operator.harness.types import Message
    from local_operator.session.transcript import Transcript

    transcript = Transcript(directory, read_only=True)
    if attachments is not None:
        # The staged archive hasn't been hoisted into the daemon store yet.
        transcript._attachments = attachments
    for row in transcript.build_llm_history():
        if isinstance(row, Message):
            if _has_message_content(row):
                return True
        elif row.custom_type == "compaction_summary":
            summary = row.details.get("summary")
            if isinstance(summary, str) and summary.strip():
                return True
            # Rendering an empty summary still emits wrapper tags. Require
            # actual replay blocks, not a truthy marker or archive envelope.
            preserved = row.details.get("preserve_data")
            if isinstance(preserved, dict) and preserved.get("snapcompact"):
                from local_operator.compaction.snapcompact import (
                    Archive,
                    history_blocks,
                )

                archive = Archive.model_validate(preserved["snapcompact"])
                if any(
                    block.get("text", "").strip() or block.get("frames")
                    for block in history_blocks(archive)
                ):
                    return True
    return False


def _checkpoint_has_history(session_dir: Path) -> bool:
    """An archive with a timestamp is not necessarily a replayable journal.

    Normal replay skips damaged rows. At a recovery boundary silently losing
    a message or compaction cut could instead deliver work into a blank or
    stale conversation. Validate without rewriting current Cloud schedules.
    """
    from local_operator.session import compression
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session.transcript import (
        CUSTOM_KIND_MESSAGE,
        ENTRY_COMPACTION,
        ENTRY_MESSAGE,
        ENTRY_PRUNE,
        TranscriptEntry,
        _entry_to_message,
    )

    # A second physical journal could be selected on the next open. Never
    # authorize a different shadow history from the one we validated.
    names = ("transcript.jsonl", *compression.ARCHIVE_FILENAMES)
    if sum((session_dir / name).is_file() for name in names) != 1:
        return False
    journal, _ = compression._open_reader(session_dir)
    seen: set[str] = set()
    anchors: set[str] = set()
    has_history = False
    needs_replay = False
    attachments = AttachmentStore(session_dir / "attachments")
    with journal:
        while line := journal.readline():
            entry = TranscriptEntry.from_json(line.decode("utf-8"), warn_malformed=False)
            if entry is None or not entry.id or entry.id in seen:
                return False
            seen.add(entry.id)
            if entry.type == ENTRY_MESSAGE:
                check = TranscriptEntry("checkpoint", entry.ts, entry.type, entry.payload)
                message = _entry_to_message(check, None if has_history else attachments)
                if message is None:
                    return False
                if entry.payload.get("kind", CUSTOM_KIND_MESSAGE) == CUSTOM_KIND_MESSAGE:
                    has_history = has_history or _has_message_content(message)
            elif entry.type == ENTRY_COMPACTION:
                needs_replay = True
                anchor = entry.payload.get("first_kept_entry_id")
                if anchor is not None:
                    if not isinstance(anchor, str):
                        return False
                    anchors.add(anchor)
            elif entry.type == ENTRY_PRUNE:
                needs_replay = True
    return anchors <= seen and (
        _has_replay_context(session_dir, attachments) if needs_replay else has_history
    )


def restore_session_transcript_archive(
    archive_path: Path | str,
    config_dir: Path | str,
    prior_daemon_session_id: str,
    *,
    run_token: str,
    scratch_dir: Path | str | None = None,
    session_only_seed: bool = False,
    require_replayable: bool = False,
) -> bool:
    """Restore a prior daemon transcript non-destructively into `sessions/<prior_id>`.

    Extracts and verifies into an isolated `TemporaryDirectory` first; only after
    validation copies regular files into the destination session directory (never
    rmtree/unlink/replace on sessions/, so existing local state is untouched).
    Archival recovery can preserve even an unreadable log; a runner that will
    issue a command must instead require replayable history before publication.
    """
    import shutil as _shutil
    import tempfile as _tf

    from local_operator.session import compression
    from local_operator.session.retention import session_activity

    if not is_hex_session_id(prior_daemon_session_id):
        return False
    scratch_base = Path(scratch_dir or (Path(config_dir) / "tmp"))
    scratch_base.mkdir(parents=True, exist_ok=True)
    with _tf.TemporaryDirectory(prefix="sess-restore-", dir=str(scratch_base)) as staging:
        staging_root = Path(staging) / "extract"
        staging_root.mkdir(mode=0o700)
        safe_extract_archive(archive_path, staging_root, run_token=run_token)
        children = [p for p in staging_root.iterdir() if p.name != "__MACOSX"]
        if (
            len(children) != 1
            or children[0].name != prior_daemon_session_id
            or not children[0].is_dir()
        ):
            return False
        staged_sess = children[0]
        if session_activity(staged_sess) is None:
            return False
        from local_operator.remote_compute.cloud_authority_restore import (
            restore_verdict,
        )

        # No protected settlement ledger or rebound grant provider in this
        # deployment. Never infer either from the signed archive or roster.
        verdict = restore_verdict()
        if not verdict.history_read_only or verdict.grants or verdict.mode != "ask":
            return False
        dest = Path(config_dir) / "sessions" / prior_daemon_session_id
        if dest.exists() and (dest.is_symlink() or any(dest.iterdir())):
            return False  # never merge a checkpoint into a live incarnation
        projected = compression.plain_path(Path(staging))
        if session_only_seed:
            if not _project_seed_history(staged_sess, projected):
                return False
        elif require_replayable and not _checkpoint_has_history(staged_sess):
            return False
        dest.mkdir(parents=True, exist_ok=True, mode=0o700)
        checkpoint = secrets.token_hex(16)
        for cur, _dirs, files in os.walk(staged_sess):
            for fname in files:
                src_f = Path(cur) / fname
                if src_f.is_symlink() or not src_f.is_file():
                    continue
                relative = src_f.relative_to(staged_sess).as_posix()
                if session_only_seed and src_f == compression.plain_path(staged_sess):
                    src_f = projected
                target = dest / _history_path(relative, checkpoint)
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with src_f.open("rb") as source, target.open("xb") as output:
                    _shutil.copyfileobj(source, output)
        # Seeded transcript media belongs in the daemon's blob store. Only
        # hoist it after the authority-bearing sidecars have been quarantined.
        _hoist_restored_attachments(dest)
        return session_activity(dest) is not None


def verify_file_manifest(root: Path | str, manifest: Any) -> bool:
    """Verify extracted workspace file sizes/hashes against the snapshot manifest."""
    if not isinstance(manifest, list):
        return True
    root = Path(root)
    for row in manifest:
        if not isinstance(row, Mapping):
            return False
        rel = row.get("path")
        if not isinstance(rel, str) or not rel:
            return False
        pure = PurePosixPath(rel)
        parts = pure.parts[1:] if pure.parts and pure.parts[0] == "workspace" else pure.parts
        # Compare `size` only when explicitly supplied; skip regenerable cache dirs
        # by name part (not glob pattern), never `__pycache__` inside user `.venv`.
        if any(part in SNAPSHOT_EXCLUDED_DIR_NAMES for part in parts):
            continue
        rel_clean = "/".join(parts)
        if not rel_clean or rel_clean.endswith(".lock"):
            continue
        target = root / rel_clean
        if target.is_symlink() or not target.is_file():
            return False
        size = row.get("size")
        if size is not None and target.stat().st_size != int(size):
            return False
        expected_sha = row.get("sha256")
        if isinstance(expected_sha, str) and expected_sha:
            import hmac as _hmac

            if not _hmac.compare_digest(_sha256_file(target), expected_sha.lower()):
                return False
    return True


# -- Step 3 strict isolation probes -------------------------------------------

_CHILD_PROBE_SCRIPT = r"""
import json, os, sys
raw = dict(os.environ)
clean = ("RADIENT_API_KEY" not in raw and "LOP_RUN_TOKEN" not in raw)
sys.stdout.write("READY:" + json.dumps({"clean": clean, "keys": sorted(raw)}) + "\n")
sys.stdout.flush()
try:
    sys.stdin.readline()
except Exception:
    pass
"""

_PROC_PARENT_PROBE_SCRIPT = r"""
import errno, sys
pid = int(sys.argv[1])
ok = True
for suffix in ("mem", "environ"):
    try:
        with open(f"/proc/{pid}/{suffix}", "rb"):
            ok = False
    except PermissionError:
        pass
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM):
            ok = False
sys.exit(0 if ok else 1)
"""


def _read_listening_non_loopback_ports() -> list[tuple[str, int]]:
    """Read `/proc/net/tcp*` LISTEN sockets not bound to loopback (Linux)."""
    offenders: list[tuple[str, int]] = []
    loopback_hex = {"0100007F", "00000000000000000000000001000000"}
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        p = Path(table)
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[1:]
        for line in lines:
            cols = line.split()
            if len(cols) < 4 or cols[3] != "0A":  # 0A == TCP_LISTEN
                continue
            addr_hex, port_hex = cols[1].split(":")
            if addr_hex.upper() not in loopback_hex:
                offenders.append((addr_hex, int(port_hex, 16)))
    return offenders


def _probe_child_env_and_proc(child_env: dict[str, str], run_token: str) -> dict[str, Any]:
    token_bytes = run_token.encode("utf-8") if run_token else b""
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD_PROBE_SCRIPT],
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        line = proc.stdout.readline() if proc.stdout is not None else ""
        if not line.startswith("READY:"):
            raise IsolationProbeError("Child environment probe failed to report ready.")
        report = json.loads(line.split(":", 1)[1])
        if not report.get("clean"):
            raise IsolationProbeError("Child process environment contains run credentials.")
        keys = set(report.get("keys") or [])
        if "RADIENT_API_KEY" in keys or "LOP_RUN_TOKEN" in keys:
            raise IsolationProbeError("Child process environment names leaked.")
        proc_environ_checked = False
        proc_path = Path(f"/proc/{proc.pid}/environ")
        if proc_path.exists():
            data = proc_path.read_bytes()
            proc_environ_checked = True
            if (
                b"RADIENT_API_KEY=" in data
                or b"LOP_RUN_TOKEN=" in data
                or (token_bytes and token_bytes in data)
            ):
                raise IsolationProbeError("Child /proc/<pid>/environ contains run credentials.")
        if proc.stdin is not None:
            proc.stdin.write("\n")
            proc.stdin.flush()
        proc.wait(timeout=10)
        return {"child_env_clean": True, "child_proc_environ_checked": proc_environ_checked}
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass


def _probe_same_uid_cannot_read_supervisor_proc() -> dict[str, Any]:
    """Fork/exec same-uid child and assert `/proc/<sup>/mem` & `environ` are EACCES."""
    proc_path = Path("/proc/self/mem")
    if sys.platform.startswith("linux") and proc_path.exists() and os.getuid() != 0:
        child = subprocess.run(
            [sys.executable, "-c", _PROC_PARENT_PROBE_SCRIPT, str(os.getpid())],
            capture_output=True,
            timeout=15,
            check=False,
        )
        if child.returncode != 0:
            raise IsolationProbeError("Same-uid child could read supervisor /proc mem or environ.")
        return {"same_uid_proc_read_blocked": True}
    return {"same_uid_proc_read_blocked": False}


def _task_role_probe_clients(
    creds: Mapping[str, Any], *, region: str
) -> tuple[Any, Any, bool] | None:
    """Build ``(s3_client, ssm_client, boto3_available)`` via botocore (or boto3).

    Returns ``None`` only when neither botocore nor boto3 is importable. Client
    construction exceptions propagate to the caller, which reports unchecked.
    """
    # Short timeouts + one retry cap bound the boot gate; proxies={} (not None)
    # stops botocore from reading ambient HTTP(S)_PROXY (botocore/endpoint.py
    # reads environment proxies only when proxies is None).
    try:
        botocore_session = importlib.import_module("botocore.session")
        botocore_config = importlib.import_module("botocore.config")
        importlib.import_module("botocore.exceptions")
    except ImportError:
        pass
    else:
        try:
            importlib.import_module("boto3")
            boto3_available = True
        except ImportError:
            boto3_available = False
        client_config = botocore_config.Config(
            connect_timeout=3,
            read_timeout=3,
            retries={"max_attempts": 1},
            proxies={},
        )
        session = botocore_session.get_session()
        client_kwargs = {
            "region_name": region,
            "aws_access_key_id": creds["AccessKeyId"],
            "aws_secret_access_key": creds["SecretAccessKey"],
            "aws_session_token": creds.get("Token"),
            "config": client_config,
        }
        return (
            session.create_client("s3", **client_kwargs),
            session.create_client("ssm", **client_kwargs),
            boto3_available,
        )

    # Fallback only: boto3 depends on botocore, so real runtimes never reach
    # here without botocore; kept for non-standard partial installations.
    try:
        boto3_mod = importlib.import_module("boto3")
        botocore_config = importlib.import_module("botocore.config")
        importlib.import_module("botocore.exceptions")
    except ImportError:
        return None
    client_config = botocore_config.Config(
        connect_timeout=3,
        read_timeout=3,
        retries={"max_attempts": 1},
        proxies={},
    )
    boto3_session = boto3_mod.Session(
        aws_access_key_id=creds["AccessKeyId"],
        aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds.get("Token"),
        region_name=region,
    )
    return (
        boto3_session.client("s3", config=client_config),
        boto3_session.client("ssm", config=client_config),
        True,
    )


def _probe_task_role_zero_permissions(*, run_token: str) -> dict[str, Any]:
    """Verify task IAM role has ZERO permissions (S3 ListBuckets + SSM GetParameter denied).

    ``task_role_checked`` is True only when both calls were denied by IAM via
    ``ClientError`` with an explicit denial code; skipped or errored probes
    report False with a ``reason``.
    """
    rel_uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "").strip()
    if not rel_uri:
        return {"task_role_checked": False, "reason": "no_ecs_credentials_uri"}
    if not rel_uri.startswith("/"):
        raise IsolationProbeError("ECS credentials relative URI malformed.")

    # ProxyHandler({}) disables ambient HTTP_PROXY so metadata calls never leave link-local,
    # and no-redirect handler prevents redirecting credentials to a third-party host.
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(f"http://169.254.170.2{rel_uri}", timeout=4) as resp:
        creds = json.loads(resp.read(65536).decode("utf-8"))
    if (
        not isinstance(creds, dict)
        or not creds.get("AccessKeyId")
        or not creds.get("SecretAccessKey")
    ):
        raise IsolationProbeError("ECS task credentials endpoint did not return credentials.")
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ca-central-1"

    # The pure-wheel product runtime (/opt/lop) installs botocore (a base
    # dependency for the Bedrock provider) but NOT boto3, which lives only in
    # the separate /opt/probe instrument venv. Drive the probe through
    # botocore directly so it measures real IAM denials in /opt/lop instead of
    # skipping. A skipped or unverified probe must NEVER report
    # task_role_checked=True; run_isolation_probes fails closed on ECS when
    # this returns task_role_checked=False.
    try:
        clients = _task_role_probe_clients(creds, region=region)
    except Exception as exc:  # noqa: BLE001 — client init failure is unchecked, not verified
        return {
            "task_role_checked": False,
            "reason": f"client_init_error:{type(exc).__name__}",
            "region": region,
        }
    if clients is None:
        return {
            "task_role_checked": False,
            "boto3_available": False,
            "reason": "aws_sdk_unavailable",
            "region": region,
        }
    s3, ssm, boto3_available = clients
    # Guaranteed importable here: both success branches of
    # _task_role_probe_clients already imported botocore.exceptions.
    from botocore.exceptions import ClientError  # type: ignore[import-not-found]

    denied_codes = {"AccessDenied", "AccessDeniedException", "UnauthorizedOperation", "403"}
    # ListBuckets, not PutObject on a probe bucket: S3 answers NoSuchBucket
    # (404, not an IAM denial) for a bucket that does not exist, so a
    # nonexistent-bucket write could never prove the zero-permission role this
    # probe exists to verify. ListBuckets names no resource, so a task role
    # with no S3 permissions is answered AccessDenied — the same check the
    # image probes.py 4a uses.
    try:
        s3.list_buckets()
    except ClientError as exc:
        code = str((exc.response.get("Error") or {}).get("Code", ""))
        if code not in denied_codes:
            raise IsolationProbeError(
                "Task role S3 ListBuckets probe was not AccessDenied."
            ) from None
    except Exception as exc:  # noqa: BLE001 — timeouts/transport errors are never IAM denials
        return {
            "task_role_checked": False,
            "boto3_available": boto3_available,
            "reason": f"s3_probe_error:{type(exc).__name__}",
            "region": region,
        }
    else:
        raise IsolationProbeError("Task role unexpectedly allowed S3 ListBuckets.")
    try:
        ssm.get_parameter(Name="/radient/prod/run-token-probe")
    except ClientError as exc:
        code = str((exc.response.get("Error") or {}).get("Code", ""))
        if code not in denied_codes:
            raise IsolationProbeError(
                "Task role SSM GetParameter probe was not AccessDenied."
            ) from None
    except Exception as exc:  # noqa: BLE001 — timeouts/transport errors are never IAM denials
        return {
            "task_role_checked": False,
            "boto3_available": boto3_available,
            "reason": f"ssm_probe_error:{type(exc).__name__}",
            "region": region,
        }
    else:
        raise IsolationProbeError("Task role unexpectedly allowed SSM GetParameter.")
    return {"task_role_checked": True, "boto3_available": boto3_available, "region": region}


def run_isolation_probes(
    *,
    run_token: str,
    connection: dict[str, Any],
    shared_client: httpx.AsyncClient | None = None,
    probe_aws: bool = True,
) -> dict[str, Any]:
    """Strict step-3 probe gate; raises `IsolationProbeError` on ANY failure.

    Runs BEFORE model `os.environ` credentials are set at step 5 (RFC §3.2 L171).
    """
    report: dict[str, Any] = {}
    if sys.platform.startswith("linux"):
        if read_prctl_int(PR_GET_NO_NEW_PRIVS) != 1:
            raise IsolationProbeError("PR_GET_NO_NEW_PRIVS is not 1.")
        if read_prctl_int(PR_GET_DUMPABLE) != 0:
            raise IsolationProbeError("PR_GET_DUMPABLE is not 0.")
        report["prctl_verified"] = True
    else:
        report["prctl_verified"] = False

    token_bytes = run_token.encode("utf-8") if run_token else b""
    try:
        with open("/proc/self/environ", "rb") as fh:
            raw_environ = fh.read()
        if (
            b"LOP_RUN_TOKEN=" in raw_environ
            or b"RADIENT_API_KEY=" in raw_environ
            or (token_bytes and token_bytes in raw_environ)
        ):
            raise IsolationProbeError("/proc/self/environ contains run token material.")
        report["proc_self_environ_clean"] = True
    except (FileNotFoundError, PermissionError):
        # Unreadable here is not a leak: macOS has no procfs (ENOENT), and on
        # Linux the PR_SET_DUMPABLE=0 verified above makes /proc/self/environ
        # root-owned 0400 so the runner's own read gets EACCES. The kernel has
        # already closed that path; whenever the bytes ARE readable the leak
        # check above stays fail-closed (any token material raises).
        report["proc_self_environ_clean"] = False

    from local_operator.tools.shell_env import BASE_ALLOWLIST, child_environment

    filtered = child_environment()
    for secret in ("RADIENT_API_KEY", "LOP_RUN_TOKEN"):
        if secret in filtered:
            raise IsolationProbeError(f"child_environment leaked {secret}.")
        for val in filtered.values():
            if run_token and run_token in str(val):
                raise IsolationProbeError("child_environment value contains run token.")
    extra_keys = set(filtered) - set(BASE_ALLOWLIST)
    if extra_keys:
        raise IsolationProbeError("child_environment granted keys outside 6-var allowlist.")

    # Also spawn an explicit 6-var allowlist child and inspect its live procfs env.
    explicit_env = {k: os.environ[k] for k in BASE_ALLOWLIST if k in os.environ}
    report.update(_probe_child_env_and_proc(explicit_env, run_token))

    offenders = _read_listening_non_loopback_ports()
    if offenders:
        raise IsolationProbeError("Non-loopback inbound listener detected.")
    report["non_loopback_listeners"] = 0

    report.update(_probe_same_uid_cannot_read_supervisor_proc())
    if probe_aws:
        aws_report = _probe_task_role_zero_permissions(run_token=run_token)
        report.update(aws_report)
        # Step 3 is a fail-closed gate (see IsolationProbeError / run() exit 1),
        # not telemetry: when running under an ECS task role, an unchecked
        # result (SDK missing, client init failure, or transport/timeout error)
        # must abort boot non-zero before daemon or model credentials start.
        # Off ECS (no_ecs_credentials_uri) there is no task role to verify.
        if (
            aws_report.get("task_role_checked") is not True
            and os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "").strip()
        ):
            raise IsolationProbeError(
                "Task role zero-permission probe did not verify permissions "
                f"(reason={aws_report.get('reason', 'unknown')})."
            )

    from local_operator.tunnels.gateway import OriginVerifier

    access = connection.get("origin_auth") if isinstance(connection, dict) else None
    if not isinstance(access, dict):
        raise IsolationProbeError("bootstrap connection missing origin_auth.")
    verifier_client = shared_client
    created_client = False
    if verifier_client is None:
        verifier_client = httpx.AsyncClient()
        created_client = True
    try:
        verifier = OriginVerifier(access, verifier_client)
    except Exception as exc:
        raise IsolationProbeError("OriginVerifier JWKS failed to load.") from exc
    finally:
        if created_client:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is None:
                asyncio.run(verifier_client.aclose())
            else:
                # Probes run inside `asyncio.to_thread` when called from async code,
                # which has no running loop and takes the asyncio.run branch.
                try:
                    loop.create_task(verifier_client.aclose())
                except RuntimeError:
                    pass
    if not verifier.keys:
        raise IsolationProbeError("OriginVerifier loaded zero origin keys.")
    report["origin_jwks_keys"] = len(verifier.keys)
    return report


# -- ASGI cookie hygiene & supervisor state -----------------------------------


# -- Image probes.py strict one-shot gate (RFC §3.2 step 3) ---------------------


def run_image_probes_strict(
    run_token: str,
    *,
    probes_python: str | None = None,
    probes_script: str | None = None,
    scratch_dir: Path | str | None = None,
    token_parameter_arn: str | None = None,
) -> dict[str, Any]:
    """Run `/opt/probe/probes.py` via `--key-fd`; require rc 0, no failures, required probes.

    Paths come ONLY from explicit kwargs (never ambient `LOP_CLOUD_PROBES_PYTHON`/
    `SCRIPT` env), defaulting to baked image paths. Child env carries minimal system
    vars plus ECS credentials endpoint + region (probe 4a needs them), NEVER
    `LOP_RUN_TOKEN`, `RADIENT_API_KEY` or static AWS keys; token goes on `--key-fd`.
    """
    import subprocess

    is_linux = sys.platform.startswith("linux")
    explicit_override = bool(probes_python or probes_script)
    if not is_linux and not explicit_override:
        return {"skipped_non_linux": True}

    py = probes_python or "/opt/probe/bin/python"
    script = probes_script or "/opt/probe/probes.py"
    if not os.path.exists(py):
        raise IsolationProbeError(f"Probe python interpreter missing ({py}).")
    if not os.path.isfile(script):
        raise IsolationProbeError(f"Image probes.py missing ({script}).")

    arn = (
        token_parameter_arn
        if token_parameter_arn is not None
        else str(os.environ.get("LOP_RUN_TOKEN_PARAMETER_ARN") or "")
    ).strip()
    argv = [py, script]
    if arn:
        argv += ["--token-parameter-arn", arn]

    scratch = Path(scratch_dir or (Path(os.environ.get("TMPDIR") or "/tmp") / "lop-probes"))
    scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="probes-", dir=str(scratch)) as probe_tmp:
        out_path = Path(probe_tmp) / "probes.json"
        key_r, key_w = os.pipe()
        try:
            os.write(key_w, run_token.encode("utf-8"))
        finally:
            os.close(key_w)
        child_env = {
            "PATH": "/opt/probe/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(scratch),
            "TMPDIR": str(scratch),
            "LANG": "C.UTF-8",
        }
        for passthrough in (
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
        ):
            val = os.environ.get(passthrough)
            if val and val.strip():
                child_env[passthrough] = val
        try:
            proc = subprocess.run(
                [*argv, "--out", str(out_path), "--key-fd", str(key_r)],
                pass_fds=(key_r,),
                env=child_env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        finally:
            try:
                os.close(key_r)
            except OSError:
                pass
        try:
            report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
        except (ValueError, OSError):
            report = {}
    probes = report.get("probes") if isinstance(report, dict) else None
    failed = report.get("failed") if isinstance(report, dict) else ["unreadable"]
    passed_names = {
        str(p.get("name")) for p in (probes or []) if isinstance(p, dict) and p.get("pass") is True
    }
    required_names = {"4a_creds_endpoint", "4f_no_ps", "4g_git_wrapper"}
    if (
        proc.returncode != 0
        or failed
        or not isinstance(probes, list)
        or len(probes) < 7
        or not required_names.issubset(passed_names)
    ):
        names = [str(x) for x in failed] if isinstance(failed, list) else ["unreadable"]
        missing = sorted(required_names - passed_names)
        raise IsolationProbeError(
            f"Image probes.py strict gate failed (rc={proc.returncode}, "
            f"failed={names}, missing={missing})."
        )
    return {
        "image_probes_passed": True,
        "probe_count": len(probes),
        "failed": [],
        "required_probes_passed": sorted(required_names),
    }


# -- Repository workspace clone (P4 / brief M1) --------------------------------

_REPO_URL_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}/[A-Za-z0-9._-]{1,100}(?:\.git)?$")
_REPO_DIRNAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_HEX_40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")


def validate_repo_clone_url(raw_url: str) -> str:
    """Validate an untrusted repo URL down to exact ``https://github.com/<owner>/<repo>.git``.

    Refuses non-HTTPS, non-github hosts (incl. IP literals and lookalikes), userinfo
    (``@``), ports other than none/443, query/fragment, and whitespace/control chars.
    A bare ``owner/repo`` slug maps to its canonical ``github.com`` HTTPS URL.
    """
    raw = (raw_url or "").strip()
    if not raw or any(ord(c) <= 32 or ord(c) == 127 or c == "\\" for c in raw):
        raise RunnerBootError("Repository URL is invalid.")
    if _REPO_URL_SLUG_RE.fullmatch(raw) and "://" not in raw:
        slug = raw[:-4] if raw.endswith(".git") else raw
        parts = slug.split("/")
        if parts[0] in (".", "..") or parts[1] in (".", ".."):
            raise RunnerBootError("Repository URL is invalid.")
        if parts[0].startswith(".") or parts[1].startswith("."):
            raise RunnerBootError("Repository URL is invalid.")
        return f"https://github.com/{slug}.git"
    try:
        u = urllib.parse.urlsplit(raw)
    except ValueError:
        raise RunnerBootError("Repository URL is invalid.") from None
    if (
        u.scheme != "https"
        or (u.hostname or "").lower() != "github.com"
        or u.username is not None
        or u.password is not None
        or "@" in u.netloc
        or u.query
        or u.fragment
        or u.port not in (None, 443)
    ):
        raise RunnerBootError(
            "Repository URL must be a public https://github.com/<owner>/<repo> URL."
        )
    segs = [s for s in u.path.split("/") if s]
    if len(segs) != 2:
        raise RunnerBootError("Repository URL must name one owner and one repository.")
    owner, name = segs[0], segs[1]
    if name.endswith(".git"):
        name = name[:-4]
    if (
        not _REPO_DIRNAME_RE.fullmatch(owner)
        or not _REPO_DIRNAME_RE.fullmatch(name)
        or owner.startswith(".")
        or name.startswith(".")
    ):
        raise RunnerBootError("Repository URL path segments are invalid.")
    return f"https://github.com/{owner}/{name}.git"


def repo_target_dirname(repo_url: str) -> str:
    """Directory name under ``<workspace>/`` for an ALREADY-validated ``repo_url``.

    ``clone_repository_into_workspace`` runs ``url_validator`` first (defaulting to
    ``validate_repo_clone_url``); re-running the public GitHub URL policy here would
    reject the injected validator's local mirror path in tests and offline setups.
    """
    clean = repo_url.rstrip("/")
    name = clean.rsplit("/", 1)[-1]
    if name.endswith(".git"):
        name = name[:-4]
    if not _REPO_DIRNAME_RE.fullmatch(name) or name.startswith(".") or name in (".", ".."):
        raise RunnerBootError("Repository directory name is invalid.")
    return name


def extract_repo_spec(bootstrap: Mapping[str, Any], env: Mapping[str, str]) -> tuple[str, str]:
    """Resolve ``(repo_url, repo_sha_or_ref)`` from bootstrap metadata or task env."""
    candidates: list[Any] = [bootstrap]
    for k in ("session_config", "session", "run", "metadata"):
        sub = bootstrap.get(k) if isinstance(bootstrap, Mapping) else None
        if isinstance(sub, Mapping):
            candidates.append(sub)
    repo_url = ""
    repo_sha = ""
    for c in candidates:
        for uk in ("repo_url", "repoUrl"):
            v = c.get(uk)
            if isinstance(v, str) and v.strip() and not repo_url:
                repo_url = v.strip()
        for sk in ("repo_sha", "repo_ref", "repo_branch"):
            v = c.get(sk)
            if isinstance(v, str) and v.strip() and not repo_sha:
                repo_sha = v.strip()
    if not repo_url:
        env_url = str(env.get("LOP_CLOUD_REPO_URL") or "").strip()
        repo_url = env_url
    if not repo_sha:
        repo_sha = str(env.get("LOP_CLOUD_REPO_SHA") or env.get("LOP_CLOUD_REPO_REF") or "").strip()
    return repo_url, repo_sha


def clone_repository_into_workspace(
    repo_url: str,
    repo_sha: str,
    workspace_root: Path | str,
    *,
    git_bin: str = "git",
    url_validator: Callable[[str], str] = validate_repo_clone_url,
    timeout_s: float = 180.0,
) -> Path:
    """Shallow-clone ``repo_url`` into ``<workspace>/<repo>`` idempotently.

    Runs ``git`` by name through ``PATH`` (so the allowlist ``git-wrapper.sh``
    applies) with ``shell=False``, ``GIT_TERMINAL_PROMPT=0``, ``GIT_ASKPASS`` disabled,
    a clean env containing NO ``LOP_RUN_TOKEN``/``RADIENT_API_KEY``/AWS credentials,
    and argv values that never begin with ``-``. An existing ``.git`` directory is
    reused without wiping or re-cloning over existing work.
    """
    import subprocess as _sp

    url = url_validator(repo_url)
    clean_sha = (repo_sha or "").strip()
    if clean_sha and not _HEX_40_RE.fullmatch(clean_sha):
        if (
            not _SAFE_REF_RE.fullmatch(clean_sha)
            or clean_sha.startswith("-")
            or ".." in clean_sha
            or "@" in clean_sha
            or clean_sha.endswith(".lock")
        ):
            raise RunnerBootError("Repository ref is invalid.")
    target = Path(workspace_root) / repo_target_dirname(url)
    target.parent.mkdir(parents=True, exist_ok=True)
    if (target / ".git").is_dir():
        return target

    child_env = {
        "PATH": str(os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(Path(workspace_root)),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/usr/bin/false",
        "GIT_SSH_COMMAND": "/usr/bin/false",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_PAGER": "cat",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    for bad in ("LOP_RUN_TOKEN", "RADIENT_API_KEY"):
        child_env.pop(bad, None)

    def _run_git(argv: list[str]) -> int:
        if git_bin.startswith("-"):
            raise RunnerBootError("git binary path is invalid.")
        proc = _sp.run(
            [git_bin, *argv],
            cwd=str(Path(workspace_root)),
            env=child_env,
            stdin=_sp.DEVNULL,
            stdout=_sp.PIPE,
            stderr=_sp.PIPE,
            shell=False,
            timeout=timeout_s,
            check=False,
        )
        return int(proc.returncode)

    is_commit_sha = bool(clean_sha and _HEX_40_RE.fullmatch(clean_sha))
    branch_ref = "" if (not clean_sha or is_commit_sha) else clean_sha
    argv = ["clone", "--depth", "1", "--no-tags"]
    if branch_ref:
        argv += ["--branch", branch_ref, "--single-branch"]
    # url and target both start with https:// or / and never begin with '-'.
    assert not url.startswith("-") and not str(target).startswith("-")
    argv += [url, str(target)]

    rc = _run_git(argv)
    if rc != 0:
        raise RunnerBootError("Repository clone failed; refusing to start in an empty workspace.")
    if is_commit_sha:
        rc_co = _run_git(["-C", str(target), "checkout", "--detach", clean_sha])
        if rc_co != 0:
            rc_fetch = _run_git(["-C", str(target), "fetch", "--depth", "1", "origin", clean_sha])
            if rc_fetch == 0:
                rc_co = _run_git(["-C", str(target), "checkout", "--detach", "FETCH_HEAD"])
        if rc_co != 0:
            raise RunnerBootError("Requested repository commit checkout failed.")
    return target


class StripSetCookieMiddleware:
    """Pure-ASGI middleware stripping `set-cookie` from every response.

    Belt-and-braces on top of `Gateway`'s `_RESPONSE_HEADERS` allowlist: cloud
    clients must never receive `mobile/daemon`'s `lop_mobile` cookie through the
    runner proxy (RFC §5 L277/L291, §7.4 C10). Never touches device `Gateway`.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_clean(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != b"set-cookie"
                ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_clean)


@dataclass
class SupervisorState:
    """Mutable shared supervisor state (one instance per supervisor run)."""

    cloud_session_id: str = ""
    active_generation: int = 0
    daemon_session_id: str = ""
    active_turn: bool = False
    tool_processes: int = 0
    queue_depth: int = 0
    last_activity_unix: int = 0
    session_status: str = "provisioning"
    restore_state: str = "fresh"
    snapshot_dirty: bool = False
    last_mirror_cursor: str | int | None = None
    session_transcript_head_cursor: str | int | None = None
    title: str = ""
    turn_counter: int = 0
    mirror_committed: bool = False
    supervisor_stopping: bool = False
    terminal: bool = False
    relay_connector: Any = None
    gateway: Any = None
    drain_event: asyncio.Event = field(default_factory=asyncio.Event)
    drain_kind: str = ""
    exit_code: int = 0
    latest_snapshot_pair: dict[str, Any] = field(
        default_factory=lambda: {
            "workspace_snapshot_id": None,
            "session_snapshot_id": None,
            "workspace_sha256": None,
            "session_sha256": None,
        }
    )
    delivered_pending_ack: set[str] = field(default_factory=set)
    delivered_all: set[str] = field(default_factory=set)
    supervisor_stopping_mirror_skip: bool = False

    def begin_drain(self, kind: str) -> None:
        """Record first drain reason and latch stopping so new turns are refused."""
        if not self.drain_kind:
            self.drain_kind = kind
        self.supervisor_stopping = True
        self.drain_event.set()


# -- Supervisor ---------------------------------------------------------------


class CloudRunnerSupervisor:
    """Eight-step runner supervisor with testable dependency seams.

    Production defaults construct real `mobile/daemon` uvicorn on
    `127.0.0.1:4098`, real `Gateway` on `connection['gateway_port']` and real
    `RelayConnector`. Tests may pass mock servers/loopback clients or pre-bound
    sockets (`start_servers=False` with injected `loopback_client`).
    """

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        workspace_root: Path | None = None,
        config_dir: Path | None = None,
        control: RunnerControlClient | None = None,
        loopback_client: httpx.AsyncClient | None = None,
        shared_client: httpx.AsyncClient | None = None,
        daemon_factory: Callable[[str], tuple[Any, Any]] | None = None,
        gateway_factory: Callable[..., Any] | None = None,
        connector_factory: Callable[..., Any] | None = None,
        probe_fn: Callable[..., dict[str, Any]] | None = None,
        start_servers: bool = True,
        mobile_port: int = MOBILE_LOOPBACK_PORT,
        skip_bootstrap_env: bool = False,
    ) -> None:
        self._env = env if env is not None else os.environ
        self.workspace_root = Path(
            workspace_root or Path(str(self._env.get("LOP_CLOUD_WORKSPACE", "/workspace")))
        )
        self.config_dir = Path(
            config_dir
            or Path(
                str(
                    self._env.get(
                        "LOCAL_OPERATOR_CONFIG_DIR",
                        str(self.workspace_root / "config/local-operator"),
                    )
                )
            )
        )
        self.mobile_port = int(mobile_port)
        self._external_control = control is not None
        self.control = control
        self._external_loopback = loopback_client is not None
        self._loopback_client = loopback_client
        self._external_shared = shared_client is not None
        self._shared_client = shared_client
        self._daemon_factory = daemon_factory or build_mobile_daemon
        self._gateway_factory = gateway_factory
        self._connector_factory = connector_factory
        self._probe_fn = probe_fn
        self._start_servers = start_servers
        self._skip_bootstrap_env = skip_bootstrap_env

        self.state = SupervisorState()
        self._idle: RunnerIdle | None = None
        self._mirror_seq: int = 0
        self._seen_turn_end_keys: set[str] = set()
        # Whether the current active_turn has shown `streaming: true` on a
        # daemon projection: a dispatch sets active_turn optimistically before
        # the turn begins. An idle projection alone is not a completion.
        self._turn_streaming_seen: bool = False
        self._last_terminal_row: str | None = None
        self.repo_cwd: Path | None = None
        self.repo_clone_error: str | None = None
        self._repo_url: str = ""
        self._repo_sha: str = ""
        self.origin = ""
        self._run_token: str = ""
        self._mobile_password: str = ""
        self._daemon: Any = None
        self.daemon_app: Any = None
        self._uvicorn_servers: list[Any] = []
        self._server_tasks: list[asyncio.Task[Any]] = []
        self._tasks: list[asyncio.Task[Any]] = []
        self.relay_task: asyncio.Task[Any] | None = None
        self.gateway_port: int = DEFAULT_GATEWAY_PORT
        self.segment_deadline_unix: float = 0.0
        self._bootstrap_started_ns: int | None = None
        self._ws_mtimes: dict[str, tuple[int, int]] = {}
        self.relay_connector: Any = None
        self.gateway: Any = None
        self._gateway_server: Any = None
        self._relay_ready_event: asyncio.Event | None = None
        self.turn_drain_wait_s: float = max(0.0, GRACEFUL_DRAIN_BUDGET_S - 35.0)
        # Credential leases (design §4.7). Metadata only in memory; the material
        # lives in the daemon's secret store / auth.db / the in-memory github
        # hook, never in a log or snapshot. `_credential_leases_disabled` latches
        # a 404 (lease service not enabled) so the poll loop is never started.
        self._credential_leases: dict[str, dict[str, Any]] = {}
        self._credential_leases_disabled: bool = False

    # -- Helpers ------------------------------------------------------------

    def _ensure_loopback_client(self) -> httpx.AsyncClient:
        if self._loopback_client is None:
            # Generous read timeout for command dispatch, but SSE observer uses
            # its own stream context so normal calls never hang forever.
            self._loopback_client = httpx.AsyncClient(
                base_url=f"http://{MOBILE_LOOPBACK_HOST}:{self.mobile_port}",
                timeout=httpx.Timeout(30.0),
            )
        return self._loopback_client

    def _ensure_shared_client(self) -> httpx.AsyncClient:
        if self._shared_client is None:
            self._shared_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
        return self._shared_client

    @staticmethod
    def validate_bootstrap(
        bootstrap: Mapping[str, Any], expected_generation: int
    ) -> dict[str, Any]:
        """Step 2 gate: generation + three-way gateway_port equality check.

        All three of `connection['gateway_port']`, top-level `gateway_port` and
        `connection['tunnel']['gateway_port']` must equal `t.GatewayPort` (4100 in
        prod; never 4098). Any mismatch aborts before serving.
        """
        if not isinstance(bootstrap, Mapping):
            raise RunnerBootError("Bootstrap payload is not an object.")
        gen = bootstrap.get("active_generation")
        if type(gen) is not int or gen < 1 or gen != int(expected_generation):
            raise RunnerBootError("Bootstrap active_generation does not match task generation.")
        connection = bootstrap.get("connection")
        tunnel = connection.get("tunnel") if isinstance(connection, Mapping) else None
        top_gp = bootstrap.get("gateway_port")
        conn_gp = connection.get("gateway_port") if isinstance(connection, Mapping) else None
        tun_gp = tunnel.get("gateway_port") if isinstance(tunnel, Mapping) else None
        ports = (top_gp, conn_gp, tun_gp)
        for p in ports:
            if isinstance(p, bool) or not isinstance(p, int) or not (1 <= p <= 65535):
                raise RunnerBootError("Invalid gateway_port in bootstrap.")
        if not (top_gp == conn_gp == tun_gp):
            raise RunnerBootError("Mismatched gateway_port values in bootstrap connection.")
        if top_gp == MOBILE_LOOPBACK_PORT:
            raise RunnerBootError("gateway_port must not be the mobile daemon port 4098.")
        if (
            not isinstance(bootstrap.get("cloud_session_id"), str)
            or not bootstrap["cloud_session_id"]
        ):
            raise RunnerBootError("Bootstrap missing cloud_session_id.")
        if not isinstance(connection, Mapping) or not isinstance(tunnel, Mapping):
            raise RunnerBootError("Bootstrap missing tunnel connection.")
        origin_auth = connection.get("origin_auth")
        if isinstance(origin_auth, Mapping) and origin_auth.get("version") != tunnel.get("version"):
            raise RunnerBootError("origin_auth version mismatch with tunnel version.")
        return {
            "connection": connection,
            "tunnel_id": tunnel.get("id"),
            "version": tunnel.get("version"),
            "gateway_port": int(top_gp or 0),
        }

    # -- Step 4: snapshots & restore ----------------------------------------

    async def _snapshot_url(self, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        assert self.control is not None
        st, payload, _ = await self.control.post("snapshot-url", body, timeout=30.0)
        return st, payload

    @staticmethod
    def _presigned_url_from(payload: dict[str, Any] | None) -> str | None:
        if not isinstance(payload, dict):
            return None
        for key in ("url", "get_url", "download_url", "presigned_url", "put_url", "upload_url"):
            v = payload.get(key)
            if isinstance(v, str) and v.startswith(("https://", "http://")):
                return v
        nested = payload.get("presigned") or payload.get("snapshot")
        if isinstance(nested, dict):
            return CloudRunnerSupervisor._presigned_url_from(nested)
        return None

    async def _download_snapshot_archive(
        self,
        *,
        kind: str,
        snapshot_id: str | None,
        sha256: str | None,
        dest_override: Path | None = None,
    ) -> Path | None:
        """Fetch presigned GET URL and verify sha256; None on any failure."""
        if not snapshot_id or not sha256:
            return None
        body = {"op": "get", "kind": kind, "snapshot_id": snapshot_id}
        status, payload = await self._snapshot_url(body)
        if not (200 <= status < 300):
            logger.warning("snapshot-url GET refused for %s (HTTP %s)", kind, status)
            return None
        # GET selects the latest snapshot at URL issuance, not necessarily
        # the object named in the earlier authenticated bootstrap.
        if (
            not isinstance(payload, dict)
            or payload.get("kind") != kind
            or payload.get("snapshot_id") != snapshot_id
        ):
            return None
        url = self._presigned_url_from(payload)
        if not url:
            return None
        scratch = self.workspace_root / "tmp" / "snapshots"
        scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
        dest = (
            Path(dest_override)
            if dest_override is not None
            else scratch / f"{kind}-{uuid.uuid4().hex}.tar.zst"
        )

        def _get() -> bool:
            # Never send run bearer to S3 presigned URL; fresh cookie-free client.
            with httpx.Client(
                timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
                follow_redirects=False,
            ) as dl_client:
                download_verified(dl_client, url, dest, expected_sha256=sha256)
            return True

        try:
            await asyncio.to_thread(_get)
            return dest
        except Exception as exc:  # noqa: BLE001 — never log a presigned URL
            logger.warning("snapshot download/verify failed for %s: %s", kind, type(exc).__name__)
            return None

    async def _step4_restore_snapshots(self, bootstrap: Mapping[str, Any]) -> str:
        """Restore workspace + prior session transcript snapshots into isolated temp dirs."""
        import tempfile as _tf

        if _fresh_bootstrap(bootstrap):
            self.state.restore_state = "fresh"
            return self.state.restore_state

        # Any recovery evidence makes this a restore-only boot. Never collapse a
        # malformed prior, partial manifest or refused GET into a fresh start.
        self.state.restore_state = "history_only"
        session_config = bootstrap.get("session_config")
        latest = bootstrap.get("latest_snapshot")
        if not isinstance(session_config, Mapping) or not isinstance(latest, Mapping):
            return self.state.restore_state
        prior_id = session_config.get("prior_daemon_session_id")
        if not isinstance(prior_id, str) or not is_hex_session_id(prior_id):
            return self.state.restore_state
        if "seed" in session_config and not isinstance(session_config["seed"], Mapping):
            return self.state.restore_state
        if latest.keys() - {
            "workspace_snapshot_id",
            "workspace_sha256",
            "session_snapshot_id",
            "session_sha256",
            "file_manifest",
            "manifest",
        }:
            return self.state.restore_state
        ws_id = latest.get("workspace_snapshot_id")
        ws_sha = latest.get("workspace_sha256")
        sess_id = latest.get("session_snapshot_id")
        sess_sha = latest.get("session_sha256")
        if not _snapshot_binding(sess_id, sess_sha):
            return self.state.restore_state
        marked = _has_seed_marker(session_config)
        session_only_seed = (
            marked
            and _is_session_only_seed(bootstrap, session_config, latest)
            and not any(extract_repo_spec(bootstrap, self._env))
        )
        if marked and not session_only_seed:
            return self.state.restore_state
        scratch = self.workspace_root / "tmp" / "snapshots"
        if scratch.parent.is_symlink() or scratch.is_symlink():
            return self.state.restore_state
        scratch.mkdir(parents=True, exist_ok=True, mode=0o700)

        workspace_restored = False
        if _snapshot_binding(ws_id, ws_sha):
            with _tf.TemporaryDirectory(prefix="ws-dl-", dir=str(scratch)) as dl_tmp:
                archive = await self._download_snapshot_archive(
                    kind="workspace",
                    snapshot_id=ws_id,
                    sha256=ws_sha,
                    dest_override=Path(dl_tmp) / "workspace.tar.zst",
                )
                if archive is not None:
                    try:
                        self.workspace_root.mkdir(parents=True, exist_ok=True)
                        await asyncio.to_thread(
                            safe_extract_archive,
                            archive,
                            self.workspace_root,
                            run_token=self._run_token,
                            # Only /workspace is writable on ECS. Stage beside
                            # the verified download, in the private subtree the
                            # workspace writer already excludes from snapshots.
                            scan_dir=Path(dl_tmp),
                            reserved_dirs=self._workspace_config_excludes() | {"tmp"},
                        )
                        workspace_restored = all(
                            isinstance(latest[key], list)
                            and verify_file_manifest(self.workspace_root, latest[key])
                            for key in ("file_manifest", "manifest")
                            if key in latest
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("workspace snapshot extract refused: %s", type(exc).__name__)
                        workspace_restored = False

        transcript_restored = False
        if workspace_restored or session_only_seed or "seed" in session_config:
            with _tf.TemporaryDirectory(prefix="ss-dl-", dir=str(scratch)) as dl_tmp:
                archive = await self._download_snapshot_archive(
                    kind="session",
                    snapshot_id=sess_id,
                    sha256=sess_sha,
                    dest_override=Path(dl_tmp) / "session.tar.zst",
                )
                if archive is not None:
                    try:
                        # A legacy or partial copy remains history_only. Even
                        # a dormant journal can load schedules directly when
                        # opened, so project it too, without granting resume.
                        passive_copy = session_only_seed or (
                            not workspace_restored and "seed" in session_config
                        )
                        transcript_restored = await asyncio.to_thread(
                            restore_session_transcript_archive,
                            archive,
                            self.config_dir,
                            prior_id,
                            run_token=self._run_token,
                            scratch_dir=Path(dl_tmp) / "restore",
                            session_only_seed=passive_copy,
                            require_replayable=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("session snapshot restore refused: %s", type(exc).__name__)
                        transcript_restored = False

        if transcript_restored and (workspace_restored or session_only_seed):
            self.state.restore_state = "restored"
        return self.state.restore_state

    # -- Step 4c: definitions profile + seeded session indexes ----------------

    def _apply_definitions_profile(self, bootstrap: Mapping[str, Any]) -> list[str]:
        """Write ``mcp.json`` (``${NAME}`` references only) from the bootstrap profile.

        Design §4.8: the profile is references-only; values resolve from the
        lease-backed encrypted store when the daemon connects. A malformed
        profile is a status-only warning — it must never abort boot. Returns
        the server names materialised.
        """
        session_config = bootstrap.get("session_config")
        if not isinstance(session_config, Mapping):
            return []
        profile = session_config.get("profile")
        if not isinstance(profile, Mapping):
            return []
        try:
            from local_operator.remote_compute.definitions_profile import (
                materialise_mcp_json,
            )

            names = materialise_mcp_json(self.config_dir, profile)
        except Exception as exc:  # noqa: BLE001 — a bad profile must not fail boot
            logger.warning("definitions profile refused: %s", type(exc).__name__)
            return []
        if names:
            logger.info("definitions profile wrote mcp.json for %d server(s)", len(names))
        return names

    def _apply_seed_indexes(self, bootstrap: Mapping[str, Any]) -> None:
        """Rebuild indexes only from the restored Cloud checkpoint (§4.9).

        Both legacy and marker-aware services keep returning the laptop's
        seed metadata after a later checkpoint. It is never a fallback: an
        absent index also means the last schedule was explicitly cancelled.
        """
        session_config = bootstrap.get("session_config")
        if (
            self.state.restore_state != "restored"
            or not isinstance(session_config, Mapping)
            or _has_seed_marker(session_config)
        ):
            return
        prior = session_config.get("prior_daemon_session_id")
        if not isinstance(prior, str) or not is_hex_session_id(prior):
            return
        try:
            from local_operator.network import carry

            # Keep the mesh move-promote order: translate foreign paths
            # before the derived indexes capture the session's cwd.
            session_dir = self.config_dir / "sessions" / prior
            carry.rewrite_host_cwd(session_dir, prior, config_dir=self.config_dir)
            try:
                carry.remap_cwd_record(
                    session_dir,
                    prior,
                    home=os.path.expanduser("~"),
                    config_root=self.config_dir,
                )
            except carry.CwdRecordUntrusted as exc:
                logger.warning("restored cwd record left untrusted: %s", type(exc).__name__)
            report = carry.rebuild_indexes(self.config_dir, prior)
            logger.info(
                "restored session indexes rebuilt: wakes=%s monitors=%s",
                report.get("wakes"),
                report.get("monitors"),
            )
        except Exception as exc:  # noqa: BLE001 — derived state; never abort boot
            logger.warning("restored session index rebuild failed: %s", type(exc).__name__)

    # -- Steps 5–7: daemon, gateway, relay -----------------------------------

    def _daemon_uvicorn_config(self, app: Any, port: int) -> Any:
        import uvicorn

        return uvicorn.Config(
            app,
            host=MOBILE_LOOPBACK_HOST,
            port=port,
            log_level="warning",
            access_log=False,
            proxy_headers=False,
            timeout_keep_alive=DAEMON_TIMEOUT_KEEP_ALIVE,
            timeout_graceful_shutdown=5,
        )

    async def _spawn_uvicorn_server(self, config: Any) -> tuple[Any, int]:
        import uvicorn

        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve())
        self._uvicorn_servers.append(server)
        self._server_tasks.append(task)
        deadline = time.monotonic() + 20.0
        while not server.started:
            if task.done():
                exc = task.exception()
                raise RunnerBootError("uvicorn server exited before startup.") from exc
            if time.monotonic() > deadline:
                server.should_exit = True
                raise RunnerBootError("uvicorn server did not start within 20s.")
            await asyncio.sleep(0.05)
        bound_port = int(getattr(getattr(server, "config", None), "port", 0) or 0)
        for srv in getattr(server, "servers", []) or []:
            for sock in srv.sockets:
                bound_port = int(sock.getsockname()[1])
        return server, bound_port

    async def _step5_start_mobile_daemon(
        self, *, restore_config: Mapping[str, Any] | None = None
    ) -> None:
        """Set in-process model auth + nested config.yml, start loopback daemon."""
        resume_model_id = None
        if restore_config is not None:
            # CloudRunnerBootstrap supplies a Radient model ID (possibly
            # vendor/model), not a provider/model selector. Never split it or
            # silently substitute the default for an invalid binding.
            resume_model_id = restore_config.get("model_id")
            if (
                restore_config.get("provider") != "radient"
                or not isinstance(resume_model_id, str)
                or not 1 <= len(resume_model_id) <= 200
                or not resume_model_id.isprintable()
                or resume_model_id.strip() != resume_model_id
                or _stream_has_forbidden(
                    resume_model_id.encode(), _forbidden_patterns(self._run_token)
                )
            ):
                raise RunnerBootError("Invalid Cloud restore model binding.")
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        scratch_tmp = self.workspace_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True, mode=0o700)
        # All mutable state under /workspace (root fs is read-only in Fargate).
        os.environ["TMPDIR"] = str(scratch_tmp)
        os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(self.config_dir)
        # The daemon's spawn gate admits the owner's home and TMPDIR; in this
        # task those are /workspace/home and /workspace/tmp while the desktop
        # asks sessions to start in the runner's workspace root (/workspace) —
        # the same root the supervisor clones, snapshots and defaults to. The
        # task definition does not set LOP_CLOUD_WORKSPACE, so export it here
        # for the in-process daemon to admit exactly the workspace we own.
        os.environ["LOP_CLOUD_WORKSPACE"] = str(self.workspace_root)
        write_runner_config(self.config_dir, self.origin, resume_model_id=resume_model_id)

        # Heap-only setenv AFTER step-3 probes: `/proc/self/environ` still shows
        # initial exec envp (clean), while session children spawned via
        # `dict(os.environ); without_daemon_bearer(env)` inherit these two.
        os.environ["RADIENT_API_BASE_URL"] = f"{self.origin}/v1"
        os.environ["RADIENT_API_KEY"] = self._run_token

        self._mobile_password = secrets.token_urlsafe(32)
        self._daemon, self.daemon_app = self._daemon_factory(self._mobile_password)
        # Pin daemon password explicitly to the exact in-memory value.
        self._daemon.password = self._mobile_password

        if self._start_servers:
            server, bound_port = await self._spawn_uvicorn_server(
                self._daemon_uvicorn_config(self.daemon_app, self.mobile_port)
            )
            self.mobile_port = bound_port
            if self.mobile_port == self.gateway_port and self.mobile_port != 0:
                raise RunnerBootError("Mobile daemon and gateway ports collide.")
            if not self._external_loopback and self._loopback_client is not None:
                await self._loopback_client.aclose()
                self._loopback_client = None
        if not self._start_servers:
            return
        loopback = self._ensure_loopback_client()

        # Verify loopback `/healthz` answers before proceeding (RFC §3.2 step 5).
        deadline = time.monotonic() + 30.0
        while True:
            try:
                resp = await loopback.get(
                    "/healthz",
                    headers=self._loopback_auth(),
                    timeout=5.0,
                )
                if resp.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise RunnerBootError("Loopback mobile daemon /healthz did not answer 200.")
            await asyncio.sleep(0.2)

    def _loopback_auth(self, *, accept: str = "application/json") -> dict[str, str]:
        """Loopback headers whose `Origin` matches the daemon's actual bound port."""
        return {
            "Cookie": loopback_cookie_header(self._mobile_password),
            "Origin": f"http://{MOBILE_LOOPBACK_HOST}:{self.mobile_port}",
            "Accept": accept,
        }

    # -- Step 6 & Step 7: Gateway and RelayConnector -------------------------

    async def _step6_start_gateway(self, bootstrap: Mapping[str, Any]) -> None:
        """Construct `Gateway` on `connection['gateway_port']` with relay wiring.

        `self.state.relay_connector` (read via `.relay_connector` property or
        `self.relay_connector_ref`) is read late by `connector_ready` lambda so
        step 7's later assignment is visible without re-constructing `Gateway`.
        """
        connection = bootstrap["connection"]
        gp = int(connection["gateway_port"])
        if gp == self.mobile_port:
            raise RunnerBootError("gateway_port collides with mobile daemon port.")
        self.gateway_port = gp
        if getattr(self._daemon, "cloud_requests", None) is None and hasattr(
            self._daemon, "cloud_requests"
        ):
            from local_operator.remote_compute.runner_requests import (
                RequestSegment,
                RunnerRequests,
            )

            tunnel = connection["tunnel"]
            segment = RequestSegment.from_bootstrap(
                bootstrap,
                started_ns=self._bootstrap_started_ns,
                roll_lead=ROLL_DRAIN_BEFORE_DEADLINE_S,
            )

            session_id = bootstrap.get("cloud_session_id")
            generation = bootstrap.get("active_generation")

            def request_target() -> str | None:
                # The successful ready CAS installs this same live-target
                # predicate for team import. Never answer during drain/revoke.
                owner = self._daemon.cloud_team_target and self._daemon.cloud_team_target()
                if not owner or not self.gateway or self.gateway.revoked:
                    return None
                if (
                    self.state.cloud_session_id != session_id
                    or self.state.active_generation != generation
                    or self.state.daemon_session_id != owner[0]
                ):
                    return None
                return owner[0]

            def gateway_cutoff() -> int:
                # The gateway lease can expire earlier than the segment and can
                # be shortened during a callback. Never lengthen a reservation.
                until = getattr(self.gateway, "authorized_until", None)
                if (
                    not isinstance(until, (float, int))
                    or isinstance(until, bool)
                    or not 0 < until < float("inf")
                ):
                    return 0
                end = int(until * 1_000_000_000)
                if self.segment_deadline_unix:
                    remaining = (
                        self.segment_deadline_unix - ROLL_DRAIN_BEFORE_DEADLINE_S - time.time()
                    )
                    end = min(end, time.monotonic_ns() + int(remaining * 1_000_000_000))
                return end

            self._daemon.cloud_requests = RunnerRequests(
                session_id=self.state.cloud_session_id,
                generation=self.state.active_generation,
                tunnel_version=tunnel["version"],
                segment=segment,
                idle_segment=RequestSegment.from_bootstrap(
                    bootstrap,
                    started_ns=self._bootstrap_started_ns,
                    roll_lead=ROLL_DRAIN_BEFORE_DEADLINE_S,
                    idle=True,
                ),
                gateway_cutoff=gateway_cutoff,
                hosts=frozenset(
                    h["hostname"] for h in tunnel.get("harnesses", ()) if h.get("enabled")
                ),
                target=request_target,
                control=self.control,
                pending_restore=(
                    bootstrap["session_config"]["prior_daemon_session_id"]
                    if self.state.restore_state == "restored"
                    else None
                ),
            )
        self._relay_connector_box: list[Any] = [self.state.relay_connector]
        st = self.state

        def ready() -> bool:
            rc = self.relay_connector
            return rc is not None and bool(rc.connected) and not st.supervisor_stopping

        shared = self._ensure_shared_client()
        kwargs = {
            "mobile_password": self._mobile_password,
            "max_stream_seconds": RUNNER_MAX_STREAM_SECONDS,
            "connector_ready": ready,
            "connector_transport": lambda: "relay",
        }
        if self._gateway_factory is not None:
            gateway = self._gateway_factory(connection, shared, **kwargs)
        else:
            from local_operator.tunnels.gateway import Gateway

            gateway = Gateway(connection, shared, **kwargs)
        self.gateway = gateway
        st.gateway = gateway
        # Pre-start authorization lease; renewed every 5s once relay connects.
        gateway.authorize()

        app = StripSetCookieMiddleware(gateway.app())
        if self._start_servers:
            import uvicorn

            cfg = uvicorn.Config(
                app,
                host=MOBILE_LOOPBACK_HOST,
                port=self.gateway_port,
                log_level="warning",
                access_log=False,
                proxy_headers=False,
                timeout_keep_alive=75,
                timeout_graceful_shutdown=2,
            )
            server, bound_gp = await self._spawn_uvicorn_server(cfg)
            self._gateway_server = server
            # Health probe uses Host header bound to connection gateway_port.
            host_header = f"{MOBILE_LOOPBACK_HOST}:{self.gateway_port}"
            resp = await shared.get(
                f"http://{MOBILE_LOOPBACK_HOST}:{bound_gp}/_lop_tunnel/health",
                headers={"Host": host_header},
                timeout=5.0,
            )
            if resp.status_code != 200:
                raise RunnerBootError("Gateway loopback health check failed.")
            payload = resp.json()
            if payload.get("transport") != "relay":
                raise RunnerBootError("Gateway health transport is not 'relay'.")
            remaining = float(gateway.authorized_until) - time.monotonic()
            if remaining <= 0:
                raise RunnerBootError("Gateway lease remaining is not > 0.")

    async def refresh_grant(self) -> Any:
        """`RelayConnector` refresh callback per RFC §3.2 step 7 L186.

        Returns a `RelayGrant` or raises `RequestFailed` with explicit integer
        `status` (`0` when no HTTP response arrived). Never returns `None` or a
        raw `dict`; never includes response body or token text in the message.
        """
        from local_operator.tunnels.relay.connector import RELAY_URL, parse_grant

        assert self.control is not None
        status = 0
        body: dict[str, Any] | None = None
        retry_after: float | None = None
        network_error = False
        try:
            status, body, retry_after = await self.control.post(
                "connector-refresh", {}, timeout=20.0
            )
        except Exception:  # noqa: BLE001 — normalize to retryable RequestFailed below
            network_error = True
        if not network_error and 200 <= int(status) < 300:
            try:
                relay_val = body.get("relay") if isinstance(body, dict) else None
                g = (
                    parse_grant(relay_val, pinned_url=RELAY_URL)
                    if isinstance(relay_val, Mapping)
                    else None
                )
            except Exception:  # noqa: BLE001 — parse failure is a typed RequestFailed, never None
                g = None
            if g is None:
                if isinstance(body, dict) and "relay" in body:
                    raise RequestFailed(
                        "connector grant refresh returned invalid grant", status=200
                    )
                raise RequestFailed("connector grant refresh failed", status=int(status))
            return g
        status_code = (
            int(status) if not network_error and isinstance(status, int) and status > 0 else 0
        )
        raise RequestFailed(
            "connector grant refresh failed", status=status_code, retry_after=retry_after
        )

    async def _step7_start_relay(self, bootstrap: Mapping[str, Any]) -> None:
        from local_operator.tunnels.relay.connector import (
            RELAY_URL,
            RelayConnector,
            parse_grant,
        )

        initial = parse_grant(bootstrap.get("relay"), pinned_url=RELAY_URL)
        if initial is None:
            raise RunnerBootError("Bootstrap relay grant failed pinned parse_grant validation.")
        connection = bootstrap["connection"]
        tunnel = connection["tunnel"]
        kwargs = {
            "tunnel_id": tunnel["id"],
            "version": tunnel["version"],
            "gateway_port": int(connection["gateway_port"]),
            "refresh": self.refresh_grant,
            "name": "cloud-runner",
            "gateway_host": MOBILE_LOOPBACK_HOST,
        }
        if self._connector_factory is not None:
            rc = self._connector_factory(initial, **kwargs)
        else:
            rc = RelayConnector(initial, **kwargs)
        self.relay_connector = rc
        self.state.relay_connector = rc
        self.relay_task = asyncio.create_task(rc.run(), name="cloud-runner-relay")
        self._tasks.append(self.relay_task)
        self._relay_ready_event = asyncio.Event()

    async def _wait_relay_ready(self, timeout_s: float = 45.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.state.terminal or self.state.drain_event.is_set():
                return False
            rc = self.relay_connector
            if rc is not None and bool(getattr(rc, "connected", False)):
                if self._relay_ready_event is not None:
                    self._relay_ready_event.set()
                return True
            if self.relay_task is not None and self.relay_task.done():
                # Connector exited (revoked or fatal); stop waiting.
                return False
            await asyncio.sleep(0.1)
        return False

    # -- Step 8: session start/resume, drain queued prompts, report ready ----

    async def _step8_start_session_and_drain(self, bootstrap: Mapping[str, Any]) -> str:
        loopback = self._ensure_loopback_client()
        session_config = bootstrap.get("session_config") or {}
        if not isinstance(session_config, dict):
            session_config = {}
        default_cwd = str(self.repo_cwd or self.workspace_root)
        bs_for_start = bootstrap
        if self.repo_cwd is not None:
            bs_for_start = dict(bootstrap)
            sc_copy = dict(session_config)
            sc_copy["cwd"] = str(self.repo_cwd)
            bs_for_start["session_config"] = sc_copy
        daemon_session_id, resumed, pid = await create_or_resume_daemon_session(
            loopback,
            bootstrap=bs_for_start,
            mobile_password=self._mobile_password,
            restore_state=self.state.restore_state,
            default_cwd=default_cwd,
            loopback_port=self.mobile_port,
        )
        if resumed:
            # /resume only acknowledges spawn. Join the exact owner before
            # publishing schedules, opening ingress or delivering a prompt.
            if self._daemon is not None:
                from local_operator.mobile.daemon import PROMPT_WAKE_DEADLINE_S

                async with asyncio.timeout(PROMPT_WAKE_DEADLINE_S):
                    await self._daemon.cloud_requests.confirm_restore(daemon_session_id, pid)
            self._apply_seed_indexes(bootstrap)
        self.state.daemon_session_id = daemon_session_id
        self.state.session_status = "starting" if resumed else "running"
        if resumed and self.gateway is not None:
            await self._step7_start_relay(bootstrap)

        queued = bootstrap.get("queued_commands")
        commands = list(queued) if isinstance(queued, list) else []
        commands.sort(key=lambda c: int(c.get("seq") or 0) if isinstance(c, dict) else 0)
        for index, cmd in enumerate(commands):
            if not isinstance(cmd, dict):
                continue
            cid = str(cmd.get("command_id") or "")
            text = str(cmd.get("text") or "")
            if not cid or not text or cid in self.state.delivered_all:
                continue
            ok = await dispatch_daemon_prompt_command(
                loopback,
                daemon_session_id=daemon_session_id,
                command_id=cid,
                text=text,
                mobile_password=self._mobile_password,
                retry_window_s=0.0 if resumed else 30.0,
                loopback_port=self.mobile_port,
            )
            if resumed and not ok:
                raise RunnerBootError("Restored owner did not acknowledge the queued command.")
            if ok:
                self.state.delivered_pending_ack.add(cid)
                self.state.delivered_all.add(cid)
                self.state.active_turn = True
                # Ready already carries the delivered IDs and applies the same
                # generation-scoped acknowledgement. On a connected relay the
                # final prompt can ride that very next POST, removing a control
                # round trip from the common one-prompt boot. Never hold an ack
                # across another command or a wait for the relay to connect.
                if index == len(commands) - 1 and (
                    self.relay_connector is None or self.relay_connector.connected
                ):
                    continue
                await self._post_sync(
                    {
                        "cloud_session_id": self.state.cloud_session_id,
                        "daemon_session_id": daemon_session_id,
                        "active_generation": self.state.active_generation,
                        "delivered_command_ids": sorted(self.state.delivered_pending_ack),
                    }
                )
                self.state.delivered_pending_ack.clear()

        relay_ok = True
        if self.relay_connector is not None and self._start_servers:
            relay_ok = await self._wait_relay_ready(timeout_s=45.0)
        if not relay_ok and self.relay_connector is not None and self.relay_task is not None:
            relay_ok = bool(getattr(self.relay_connector, "connected", False))
        if not relay_ok:
            raise RunnerBootError("Relay connector did not reach connected state.")

        if resumed and self._daemon is not None:
            if not self._daemon.cloud_requests.owns(daemon_session_id, pid):
                raise RunnerBootError("Restored owner exited before ready.")
        gateway = self.gateway
        if (
            gateway is not None
            and hasattr(gateway, "authorize")
            and not getattr(gateway, "revoked", False)
        ):
            gateway.authorize()

        ready_body: dict[str, Any] = {
            "status": "ready",
            "cloud_session_id": self.state.cloud_session_id,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "delivered_command_ids": sorted(self.state.delivered_all),
            "mirror_committed": bool(self.state.mirror_committed),
        }
        if daemon_session_id:
            ready_body["daemon_session_id"] = daemon_session_id
        if isinstance(self.state.last_mirror_cursor, int):
            ready_body["last_mirror_cursor"] = int(self.state.last_mirror_cursor)
        status = await self._post_sync(ready_body)
        if status == 401:
            self._revoke_now()
            raise RunnerBootError("Run token revoked before ready sync completed.")
        if not 200 <= status < 300:
            raise RunnerBootError(f"Ready sync refused (HTTP {status}).")
        self.state.delivered_pending_ack.clear()
        # The old server strictly rejects unknown JSON fields. Never infer
        # support from the image, an environment variable or a heartbeat.
        if bootstrap.get("idle_protocol") == "quiet-v1":
            self._idle = RunnerIdle(self, pid)
        self.state.session_status = "running"
        self.state.last_activity_unix = int(time.time())
        if self._daemon is not None and hasattr(self._daemon, "cloud_team_target"):
            # Only a successful ready CAS opens this path. Revocation and
            # every drain close it synchronously via supervisor_stopping.
            self._daemon.cloud_team_target = lambda: (
                None
                if self.state.supervisor_stopping or self.state.terminal
                else (daemon_session_id, self.config_dir)
            )
        return daemon_session_id

    async def _refuse_restore(self) -> None:
        """One generation-bound refusal. Neither a lost reply nor `settled` is proof."""
        self._revoke_now()
        try:
            # Bound the whole exchange, not just the HTTP client's read timeout.
            # Only the service can reconcile a lost request with provider state.
            async with asyncio.timeout(25.0):
                status = await self._post_sync(
                    {
                        "status": "error",
                        "cloud_session_id": self.state.cloud_session_id,
                        "active_generation": self.state.active_generation,
                        "error_code": "runner_error",
                    }
                )
        except Exception:  # noqa: BLE001 — never echo response or exception text
            status = 0
        if not 200 <= status < 300:
            logger.warning("Restore refusal not acknowledged (HTTP %s)", status)

    async def _post_sync(self, body: dict[str, Any], *, idle_offer: str = "") -> int:
        """POST `/sync` filtered to exact `CloudRunnerSyncRequest` wire keys and types."""
        if self.control is None:
            return 0
        allowed = {
            "status",
            "cloud_session_id",
            "daemon_session_id",
            "active_generation",
            "restore_state",
            "last_mirror_cursor",
            "head_cursor",
            "delivered_command_ids",
            "mirror_committed",
            "error_code",
            "latest_snapshot",
            "session_transcript_head_cursor",
            "messages_tail",
            "pending_queue",
            "events",
            "title",
        }
        clean: dict[str, Any] = {}
        for k, v in body.items():
            if k not in allowed:
                continue
            if k in ("daemon_session_id", "title", "status", "error_code", "restore_state"):
                if v is None or v == "":
                    continue
                clean[k] = str(v)
            elif k in ("last_mirror_cursor", "head_cursor", "session_transcript_head_cursor"):
                if isinstance(v, int) and not isinstance(v, bool):
                    clean[k] = int(v)
                elif isinstance(v, str) and v.strip().lstrip("-").isdigit():
                    clean[k] = int(v.strip())
            elif k == "messages_tail":
                if isinstance(v, list):
                    tail = [m for m in v if isinstance(m, dict)]
                    if tail:
                        clean[k] = tail
            elif k in ("delivered_command_ids", "pending_queue", "events"):
                if isinstance(v, list) and v:
                    clean[k] = v
            else:
                clean[k] = v

        def _fits(payload: dict[str, Any]) -> bool:
            try:
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except (TypeError, ValueError):
                return False
            return len(encoded) <= 480 * 1024

        if not _fits(clean):
            tail = clean.get("messages_tail")
            clean.pop("messages_tail", None)
            if isinstance(tail, list) and tail and _fits(clean):
                # Binary search largest suffix of messages_tail that fits the budget.
                lo, hi = 0, len(tail)
                best: list[dict[str, Any]] = []
                while lo <= hi:
                    mid = (lo + hi) // 2
                    cand = {**clean, "messages_tail": tail[mid:]}
                    if _fits(cand):
                        best = tail[mid:]
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best:
                    clean["messages_tail"] = best
        if body.get("messages_tail") and "messages_tail" not in clean:
            # A single oversize result must not acknowledge an empty mirror.
            return 413
        if idle_offer:
            if not self._idle or self._idle.offer != idle_offer:
                return 0
            # Bind both the final history mirror and its paired checkpoint.
            clean["idle_offer"] = idle_offer
            if "latest_snapshot" in clean and not await self._idle.fence_publication(idle_offer):
                return 0
        status, receipt, _ = await self.control.post("sync", clean, timeout=25.0)
        if status == 401:
            self._revoke_now()
        elif idle_offer or (
            self._idle and self.state.drain_kind in ("segment_roll", "server_roll")
        ):
            # A 200 alone is not acceptance. The initial drain has not yet
            # mirrored anything; all subsequent roll witnesses must commit.
            if not (
                status == 200
                and isinstance(receipt, dict)
                and receipt.get("ok") is True
                and receipt.get("accepted") is True
                and (clean.get("status") == "draining" or receipt.get("mirror_committed") is True)
            ):
                return 0
        return int(status)

    def _revoke_now(self) -> None:
        """Immediate fail-closed revocation handling (§3.2 L183)."""
        self.state.terminal = True
        self.state.supervisor_stopping = True
        self.state.begin_drain("revoked")
        if self.gateway is not None:
            self.gateway.revoked = True
        # Keep the immediate ingress cutoff. Drain/cleanup owns connector
        # teardown after any in-flight private receipt, never a detached task.

    # -- Probes wrapper ------------------------------------------------------

    def _run_probes_sync(self, bootstrap: Mapping[str, Any]) -> dict[str, Any]:
        connection = bootstrap["connection"]
        probe = self._probe_fn
        if probe is None:
            # Isolation probes and the image-probe subprocess are independent;
            # run them concurrently to cut step-3 wall time. Exceptions from
            # either future still propagate so run() fails closed (exit 1).
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rc-probe") as pool:
                iso_fut = pool.submit(
                    run_isolation_probes,
                    run_token=self._run_token,
                    connection=dict(connection),
                    shared_client=self._shared_client,
                )
                img_fut = pool.submit(
                    run_image_probes_strict,
                    self._run_token,
                    scratch_dir=self.workspace_root / "tmp" / "probes",
                )
                report = iso_fut.result()
                report["image_probes"] = img_fut.result()
            return report
        try:
            return probe(
                run_token=self._run_token,
                connection=dict(connection),
                shared_client=self._shared_client,
            )
        except TypeError:
            return probe(run_token=self._run_token, connection=dict(connection))

    # -- Snapshot upload & mirror -------------------------------------------

    def _workspace_config_excludes(self) -> frozenset[str]:
        """Relative dir prefixes under `workspace_root` excluded from workspace archives.

        Runner config lives under `<workspace>/config/local-operator`; archiving it
        leaks runner config and dirties workspace snapshots on every config write.
        """
        try:
            cfg_abs = self.config_dir.resolve()
            ws_abs = self.workspace_root.resolve()
        except OSError:
            return frozenset()
        if cfg_abs == ws_abs:
            return frozenset({"config"})
        if cfg_abs.is_relative_to(ws_abs):
            rel = cfg_abs.relative_to(ws_abs).as_posix()
            return frozenset({rel})
        return frozenset()

    def _workspace_dirty(self) -> bool:
        """Cheap mtime/size walk detecting workspace file deltas (skips config subtree)."""
        root = self.workspace_root
        excludes = self._workspace_config_excludes()
        current: dict[str, tuple[int, int]] = {}
        dirty = False
        count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = Path(dirpath).relative_to(root)
            keep = []
            for d in sorted(dirnames):
                if d in SNAPSHOT_EXCLUDED_DIR_NAMES:
                    continue
                child_rel = (rel_dir / d).as_posix() if str(rel_dir) != "." else d
                if child_rel in excludes or any(child_rel.startswith(p + "/") for p in excludes):
                    continue
                keep.append(d)
            dirnames[:] = keep
            for name in sorted(filenames):
                count += 1
                if count > 50_000:
                    return True
                full = Path(dirpath) / name
                try:
                    st = full.lstat()
                except OSError:
                    dirty = True
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                key = str(rel_dir / name)
                current[key] = (int(st.st_mtime_ns), int(st.st_size))
                if self._ws_mtimes.get(key) != current[key]:
                    dirty = True
        if set(current) != set(self._ws_mtimes):
            dirty = True
        self._ws_mtimes = current
        return dirty

    def _next_mirror_cursor_int(self) -> int:
        """Monotonic positive int cursor for P3 `int64` mirror cursor fields."""
        prev = self.state.last_mirror_cursor
        base = int(prev) if isinstance(prev, int) and not isinstance(prev, bool) else 0
        candidate = max(self._mirror_seq + 1, int(time.time() * 1000))
        nxt = max(candidate, base + 1, 1)
        self._mirror_seq = nxt
        return nxt

    async def _prepare_repo_workspace(self, bootstrap: Mapping[str, Any]) -> None:
        """Clone requested repo after step-4 restore and before daemon start / prompt dispatch."""
        repo_url, repo_sha = extract_repo_spec(bootstrap, self._env)
        if not repo_url:
            return
        self._repo_url = repo_url
        self._repo_sha = repo_sha
        try:
            target = await asyncio.to_thread(
                clone_repository_into_workspace,
                repo_url,
                repo_sha,
                self.workspace_root,
            )
        except Exception as exc:  # noqa: BLE001 — fail closed with safe coded reason
            logger.warning("Repository clone refused/failed: %s", type(exc).__name__)
            self.repo_clone_error = "repo_clone_failed"
            if self.control is not None:
                try:
                    await self._post_sync(
                        {
                            "cloud_session_id": self.state.cloud_session_id,
                            "active_generation": self.state.active_generation,
                            "error_code": "invalid_request",
                        }
                    )
                except Exception:  # noqa: BLE001
                    pass
            raise RunnerBootError(
                "Repository clone failed; refusing to start cloud session without requested repo."
            ) from None
        self.repo_cwd = target

    async def _put_presigned_bytes(self, url: str, path: Path, size_bytes: int) -> bool:
        """PUT archive bytes to an S3 presigned URL (no bearer/cookie headers)."""
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" and parsed.hostname not in ("127.0.0.1", "localhost"):
            return False

        def _do_put() -> bool:
            with httpx.Client(
                timeout=httpx.Timeout(connect=15.0, read=60.0, write=120.0, pool=15.0),
                follow_redirects=False,
            ) as client:
                with open(path, "rb") as fh:
                    resp = client.put(
                        url,
                        content=fh,
                        headers={
                            "Content-Length": str(size_bytes),
                            "Content-Type": "application/zstd",
                        },
                    )
            return 200 <= resp.status_code < 300

        return await asyncio.to_thread(_do_put)

    async def _upload_one_snapshot(self, kind: str, built: BuiltArchive) -> str | None:
        """Request presigned PUT, upload, and record `snapshot-complete`."""
        assert self.control is not None
        status, meta, _ = await self.control.post(
            "snapshot-url", {"op": "put", "kind": kind}, timeout=30.0
        )
        if not (200 <= status < 300) or not isinstance(meta, dict):
            logger.warning("snapshot-url PUT refused for %s (HTTP %s)", kind, status)
            return None
        put_url = self._presigned_url_from(meta)
        snapshot_id = meta.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id or not put_url:
            logger.warning("snapshot-url PUT response missing snapshot_id or url")
            return None
        ok = await self._put_presigned_bytes(put_url, built.path, built.size_bytes)
        if not ok:
            logger.warning("Snapshot S3 upload failed for kind=%s", kind)
            return None
        manifest: Any = built.file_manifest
        # Keep inline manifest bounded; server stores/verifies it with the snapshot.
        if len(manifest) > 2000:
            manifest = manifest[:2000]
        complete_body = {
            "snapshot_id": snapshot_id,
            "sha256": built.sha256,
            "size_bytes": built.size_bytes,
            "file_manifest_url_or_inline": manifest,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "token_scan_passed": True,
            "kind": kind,
        }
        c_status, _, _ = await self.control.post("snapshot-complete", complete_body, timeout=30.0)
        if c_status == 401:
            self._revoke_now()
            return None
        if not (200 <= c_status < 300):
            logger.warning("snapshot-complete refused for %s (HTTP %s)", kind, c_status)
            return None
        return snapshot_id

    async def _upload_snapshot_pair(
        self, *, force: bool = False, idle_offer: str = ""
    ) -> dict[str, Any] | None:
        """Build + upload dirty snapshot pair inside a temp dir; sync pointer on success."""
        import tempfile as _tf

        if self.control is None or self.state.terminal:
            return None
        scratch = self.workspace_root / "tmp" / "snapshots"
        scratch.mkdir(parents=True, exist_ok=True, mode=0o700)

        with _tf.TemporaryDirectory(prefix="up-pair-", dir=str(scratch)) as pair_tmp:
            tmp_dir = Path(pair_tmp)
            ws_id = self.state.latest_snapshot_pair.get("workspace_snapshot_id")
            ws_sha: str | None = self.state.latest_snapshot_pair.get("workspace_sha256")
            ss_id = self.state.latest_snapshot_pair.get("session_snapshot_id")
            ss_sha: str | None = self.state.latest_snapshot_pair.get("session_sha256")

            need_ws = force or self._workspace_dirty() or ws_id is None
            new_ws_id = ws_id
            new_ws_sha = ws_sha
            if need_ws:
                try:
                    ws_built = await asyncio.to_thread(
                        build_workspace_archive,
                        self.workspace_root,
                        tmp_dir,
                        run_token=self._run_token,
                        exclude_rel_dirs=self._workspace_config_excludes(),
                    )
                except UnsafeSnapshotError:
                    logger.warning("Workspace snapshot refused by pre-upload token scan.")
                    return None
                uploaded = await self._upload_one_snapshot("workspace", ws_built)
                if uploaded is None:
                    return None
                new_ws_id, new_ws_sha = uploaded, ws_built.sha256

            dsid = self.state.daemon_session_id
            new_ss_id: str | None = ss_id
            new_ss_sha: str | None = ss_sha
            sessions_root = self.config_dir / "sessions"
            session_dir = sessions_root / dsid if dsid else None
            has_turns = False
            if session_dir is not None and session_dir.is_dir():
                if self.state.turn_counter > 0:
                    has_turns = True
                else:
                    from local_operator.session.retention import session_activity

                    has_turns = session_activity(session_dir) is not None

            if idle_offer and (
                not has_turns
                or session_dir is None
                or not await asyncio.to_thread(_checkpoint_has_history, session_dir)
            ):
                return None
            if not (dsid and has_turns and is_hex_session_id(dsid)):
                new_ss_id = None
                new_ss_sha = None
            if dsid and has_turns and is_hex_session_id(dsid):
                try:
                    ss_built = await asyncio.to_thread(
                        build_session_archive,
                        sessions_root,
                        dsid,
                        tmp_dir,
                        run_token=self._run_token,
                    )
                except UnsafeSnapshotError:
                    logger.warning("Session snapshot refused by pre-upload token scan.")
                    return None
                uploaded_ss = await self._upload_one_snapshot("session", ss_built)
                if uploaded_ss is None:
                    return None
                new_ss_id, new_ss_sha = uploaded_ss, ss_built.sha256
            else:
                new_ss_id, new_ss_sha = None, None

        pair = {
            "workspace_snapshot_id": new_ws_id,
            "session_snapshot_id": new_ss_id,
            "workspace_sha256": new_ws_sha,
            "session_sha256": new_ss_sha,
        }
        sync_body: dict[str, Any] = {
            "cloud_session_id": self.state.cloud_session_id,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "latest_snapshot": dict(pair),
        }
        if dsid:
            sync_body["daemon_session_id"] = dsid
        if isinstance(self.state.session_transcript_head_cursor, int):
            sync_body["session_transcript_head_cursor"] = int(
                self.state.session_transcript_head_cursor
            )
        if isinstance(self.state.last_mirror_cursor, int):
            sync_body["last_mirror_cursor"] = int(self.state.last_mirror_cursor)
        if idle_offer and not (
            _snapshot_binding(new_ws_id, new_ws_sha)
            and _snapshot_binding(new_ss_id, new_ss_sha)
            and new_ws_id != ws_id
            and new_ss_id != ss_id
            and new_ws_id != new_ss_id
        ):
            return None
        st_code = await self._post_sync(sync_body, idle_offer=idle_offer)
        if 200 <= st_code < 300:
            self.state.latest_snapshot_pair = dict(pair)
            self.state.snapshot_dirty = False
            return pair
        return None

    async def _post_turn_mirror(self, *, final: bool = False, idle_offer: str = "") -> bool:
        """Mirror passive `messages_tail` from loopback history on turn end.

        Passive sync (no `status` key so P3 takes the mirror branch); `mirror_committed`
        flips True ONLY after `/sync` answers 2xx.
        """
        dsid = self.state.daemon_session_id
        if not dsid or self.control is None or (self.state.supervisor_stopping and not final):
            return False
        loopback = self._ensure_loopback_client()
        # A drain reads the same daemon history shape (entries) as a live turn.
        # Never advance the mirror cursor on an unreadable history response.
        self.state.mirror_committed = False
        messages: list[dict[str, Any]] = []
        try:
            resp = await loopback.get(
                f"/api/sessions/{dsid}/history",
                headers=self._loopback_auth(),
                params={"limit": 200},
                timeout=8.0 if final else 15.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    raw_msgs = (
                        data.get("messages_tail")
                        or data.get("messages")
                        or data.get("items")
                        or data.get("entries")
                    )
                    if isinstance(raw_msgs, list):
                        messages = [m for m in raw_msgs[-200:] if isinstance(m, dict)]
        except (httpx.HTTPError, ValueError):
            return False
        if not messages:
            return False
        cursor_int = self._next_mirror_cursor_int()
        payload: dict[str, Any] = {
            "cloud_session_id": self.state.cloud_session_id,
            "daemon_session_id": dsid,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "last_mirror_cursor": cursor_int,
            "head_cursor": cursor_int,
            "session_transcript_head_cursor": cursor_int,
            "messages_tail": messages,
            "mirror_committed": True,
        }
        if self.state.title:
            payload["title"] = self.state.title
        status = await self._post_sync(payload, idle_offer=idle_offer)
        ok = bool(200 <= status < 300)
        if ok:
            # Snapshot pointers must never jump past a failed history sync.
            self.state.last_mirror_cursor = cursor_int
            self.state.session_transcript_head_cursor = cursor_int
        self.state.mirror_committed = ok
        return ok

    # -- Credential leases (design §4.7) -------------------------------------

    def _credential_lease_body(self) -> dict[str, Any]:
        return {
            "active_generation": int(self.state.active_generation),
            "cloud_session_id": self.state.cloud_session_id,
        }

    async def _fetch_credential_leases(self) -> None:
        """Fetch leases once the daemon is up, before the session starts/drains.

        404 means the lease service is not enabled (flag off): log and skip, and
        never start the poll loop. Any other refusal or transport error is a
        status/exception class only — boot must not fail over credentials.
        """
        if self.control is None:
            return
        try:
            status, payload, _ = await self.control.post(
                "credentials", self._credential_lease_body(), timeout=20.0
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — a lease fetch must not abort boot
            logger.warning("credential lease fetch failed: %s", type(exc).__name__)
            return
        if status == 404:
            self._credential_leases_disabled = True
            logger.info("credential leases are not enabled on this server")
            return
        if not (200 <= status < 300):
            logger.warning("credential lease fetch refused (HTTP %sxx)", max(0, status) // 100)
            return
        if isinstance(payload, Mapping):
            self._apply_credential_leases(payload)

    def _drop_expired_credential_leases(self) -> None:
        """Drop held leases whose own `expires_at` has passed (local enforcement).

        The server is the authority, but a runner must not keep serving a
        bearer past its lease's own deadline if a poll is lost or refused.
        """
        now = time.time()
        for lease_id, record in list(self._credential_leases.items()):
            expires = _parse_iso_epoch(record.get("expires_at"))
            if expires is not None and expires <= now:
                self._drop_credential_lease(lease_id)

    async def _credential_lease_loop(self) -> None:
        """Re-poll leases every 60 s.

        Each tick first drops locally-expired leases. 401/403 from the lease
        service drops everything and stops (run token revoked); 404 drops any
        delivered leases, latches disabled and stops. Other non-2xx answers are
        logged by status class only and polling continues.
        """
        if self.control is None:
            return
        while not self.state.supervisor_stopping and not self.state.terminal:
            try:
                await asyncio.sleep(CREDENTIAL_LEASE_REFRESH_INTERVAL_S)
                if self.state.supervisor_stopping or self.state.terminal:
                    return
                self._drop_expired_credential_leases()
                status, payload, _ = await self.control.post(
                    "credentials", self._credential_lease_body(), timeout=20.0
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — transient fetch error; retry next tick
                logger.debug("credential lease tick failed: %s", type(exc).__name__)
                continue
            if status in (401, 403):
                self._drop_all_credential_leases()
                self._revoke_now()
                return
            if status == 404:
                # Service gone after we held leases: fail closed on the held
                # material and stop polling (the latch skips the loop on a
                # later boot too).
                self._credential_leases_disabled = True
                self._drop_all_credential_leases()
                return
            if 200 <= status < 300:
                if isinstance(payload, Mapping):
                    self._apply_credential_leases(payload)
            elif status:
                logger.warning(
                    "credential lease refresh refused (HTTP %sxx)", max(0, status) // 100
                )

    def _apply_credential_leases(self, payload: Mapping[str, Any]) -> None:
        """Apply one runner credentials response: deliver leases, drop revoked."""
        revoked = payload.get("revoked")
        if isinstance(revoked, list):
            for lease_id in revoked:
                if isinstance(lease_id, str) and lease_id:
                    self._drop_credential_lease(lease_id)
        leases = payload.get("leases")
        if not isinstance(leases, list):
            return
        for row in leases:
            if not isinstance(row, Mapping):
                continue
            try:
                self._deliver_credential_lease(row)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — one bad lease must not abort the rest
                logger.warning("credential lease apply failed: %s", type(exc).__name__)

    def _deliver_credential_lease(self, row: Mapping[str, Any]) -> None:
        lease_id = str(row.get("lease_id") or "").strip()
        key = str(row.get("key") or "").strip()
        kind = str(row.get("kind") or "").strip()
        if not lease_id or not key:
            return
        version = row.get("material_version")
        existing = self._credential_leases.get(lease_id)
        if (
            existing is not None
            and existing.get("key") == key
            and existing.get("material_version") == version
            and existing.get("delivered")
        ):
            return  # unchanged since last fetch: no store writes, no audit noise
        # One live lease per key: superseded ids are dropped AFTER this delivery
        # succeeds (REV-4) — a failed delivery leaves the old record and its
        # material intact rather than deleting them first.
        superseded = [
            other_id
            for other_id, record in self._credential_leases.items()
            if other_id != lease_id and record.get("key") == key
        ]
        raw_token = row.get("access_token")
        token = raw_token if isinstance(raw_token, str) else ""
        expires_at = str(row.get("expires_at") or "")
        scope = str(row.get("scope") or "")
        delivered = False
        if kind in ("static", "bearer", "refresh_custody") and token:
            if key.startswith("secret:"):
                name = key[len("secret:") :].strip()
                if name:
                    self._write_lease_secret(name, token)
                    delivered = True
            elif key.startswith("mcp:"):
                url = key[len("mcp:") :].strip()
                if url:
                    self._write_lease_mcp(url, token, expires_at, scope)
                    delivered = True
            elif key == "github":
                from local_operator.network.credentials import github

                github.set_leased_github_token(token)
                delivered = True
            else:
                logger.info("credential lease key %s is not deliverable here", key)
        self._credential_leases[lease_id] = {
            "key": key,
            "kind": kind,
            "material_version": version,
            "expires_at": expires_at,
            "scope": scope,
            "label": str(row.get("label") or ""),
            "delivered": delivered,
        }
        for old_id in superseded:
            # The new record is already in place, so _drop_credential_lease sees
            # a live lease for the same key and only forgets the old id.
            self._drop_credential_lease(old_id)

    def _drop_credential_lease(self, lease_id: str) -> None:
        record = self._credential_leases.pop(lease_id, None)
        if record is None:
            return
        key = str(record.get("key") or "")
        if not key:
            return
        if any(other.get("key") == key for other in self._credential_leases.values()):
            return  # a newer lease for the same key is still live
        try:
            if key.startswith("secret:"):
                self._delete_lease_secret(key[len("secret:") :].strip())
            elif key.startswith("mcp:"):
                self._delete_lease_mcp(key[len("mcp:") :].strip())
            elif key == "github":
                from local_operator.network.credentials import github

                github.set_leased_github_token("")
        except Exception as exc:  # noqa: BLE001 — drop is best effort, never fatal
            logger.debug("credential lease drop failed: %s", type(exc).__name__)

    def _drop_all_credential_leases(self) -> None:
        for lease_id in list(self._credential_leases):
            self._drop_credential_lease(lease_id)

    def _write_lease_secret(self, name: str, value: str) -> None:
        """Write NAME=value into the daemon's encrypted secret store only."""
        from local_operator.secrets import access
        from local_operator.secrets.errors import SecretExists

        store = access.open_store(self.config_dir, create=True)
        data = value.encode("utf-8")
        try:
            store.set(name, data, description="Radient Cloud credential lease")
        except SecretExists:
            store.update(name, data)

    def _delete_lease_secret(self, name: str) -> None:
        if not name:
            return
        from local_operator.secrets import keys as secret_keys
        from local_operator.secrets.errors import SecretNotFound, SecretStoreError
        from local_operator.secrets.store import SecretStore

        # Key file directly: a delete on the runner must not try to start (or
        # ask) a secret broker the task does not have.
        try:
            master_key = secret_keys.load_master_key(self.config_dir)
        except SecretStoreError:
            return
        try:
            SecretStore(master_key, base=self.config_dir).delete(name)
        except (SecretNotFound, SecretStoreError):
            pass

    def _harden_lease_file_modes(self) -> None:
        """Restrict the runner config dir to 0700 and auth.db (+ sidecars) to 0600."""
        try:
            os.chmod(self.config_dir, 0o700)
        except OSError:
            pass
        for suffix in ("", "-wal", "-shm"):
            path = self.config_dir / f"auth.db{suffix}"
            if path.exists():
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass

    def _set_auth_db_secure_delete(self) -> None:
        """Set ``secure_delete=ON`` on a maintenance connection to auth.db."""
        import sqlite3

        path = self.config_dir / "auth.db"
        if not path.exists():
            return
        try:
            conn = sqlite3.connect(str(path))
        except sqlite3.Error:
            return
        try:
            conn.execute("PRAGMA secure_delete=ON")
            conn.commit()
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    def _purge_auth_db_removed_rows(self) -> None:
        """Overwrite deleted auth.db bytes: ``secure_delete=ON`` + VACUUM + WAL truncate.

        SQLite leaves deleted cell content in free pages and the WAL, so a
        revoked leased MCP bearer must not survive on disk; rewriting the file
        under secure_delete is what removes it.
        """
        import sqlite3

        path = self.config_dir / "auth.db"
        if not path.exists():
            return
        try:
            conn = sqlite3.connect(str(path))
        except sqlite3.Error:
            return
        try:
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("VACUUM")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.commit()
        except sqlite3.Error:
            pass
        finally:
            conn.close()
        self._harden_lease_file_modes()

    def _write_lease_mcp(self, url: str, token: str, expires_at: str, scope: str) -> None:
        """Store a leased bearer as the `mcp-oauth` row for `identity_key=url`."""
        from local_operator.providers.auth_store import AuthStore

        self._set_auth_db_secure_delete()
        store = AuthStore(db_path=self.config_dir / "auth.db", config_dir=self.config_dir)
        try:
            tokens: dict[str, Any] = {"access_token": token, "token_type": "Bearer"}
            if scope:
                tokens["scope"] = scope
            now = time.time()
            expires_epoch = _parse_iso_epoch(expires_at)
            if expires_epoch is not None:
                tokens["expires_in"] = max(1, int(expires_epoch - now))
            store.upsert_credential(
                "mcp-oauth",
                {"project_id": url, "tokens": tokens, "tokens_obtained_at": now},
            )
        finally:
            store.close()
        self._set_auth_db_secure_delete()
        self._harden_lease_file_modes()

    def _delete_lease_mcp(self, url: str) -> None:
        if not url:
            return
        from local_operator.providers.auth_store import AuthStore

        self._set_auth_db_secure_delete()
        store = AuthStore(db_path=self.config_dir / "auth.db", config_dir=self.config_dir)
        try:
            for row in store.list_credentials("mcp-oauth"):
                if row.identity_key == url:
                    store.delete_credential(row.id)
        finally:
            store.close()
        self._purge_auth_db_removed_rows()

    # -- Background duty loops ----------------------------------------------

    def _heartbeat_body(self) -> dict[str, Any]:
        return {
            "active_turn": bool(self.state.active_turn),
            "tool_processes": int(self.state.tool_processes),
            "queue_depth": int(self.state.queue_depth),
            "last_activity_unix": int(time.time()),
            "session_status": self.state.session_status,
            "restore_state": self.state.restore_state,
            "snapshot_dirty": bool(self.state.snapshot_dirty),
        }

    async def _heartbeat_once(self) -> None:
        if self.control is None:
            return
        body = self._heartbeat_body()
        if self._idle is not None:
            await self._idle.heartbeat(body)
        else:
            await self._send_heartbeat(body)

    async def _send_heartbeat(self, body: dict[str, Any]) -> dict[str, Any] | None:
        assert self.control is not None
        status, payload, _ = await self.control.post("heartbeat", body, timeout=10.0)
        if status == 401:
            self._revoke_now()
            return None
        if 200 <= status < 300:
            if (
                self.gateway is not None
                and hasattr(self.gateway, "authorize")
                and not getattr(self.gateway, "revoked", False)
                and not self.state.supervisor_stopping
            ):
                self.gateway.authorize()
            if isinstance(payload, dict):
                if self._idle:
                    # Terminal receipts belong only to _decide, never to a
                    # new sample or a different offer. Stop outranks rotation.
                    if status != 200 or "idle_result" in payload:
                        return None
                    if payload.get("should_hibernate") is True:
                        self.state.begin_drain("server_hibernate")
                    elif payload.get("should_drain_for_roll") is True:
                        self.state.begin_drain("server_roll")
                elif payload.get("should_drain_for_roll"):
                    self.state.begin_drain("server_roll")
                elif payload.get("should_hibernate"):
                    self.state.begin_drain("server_hibernate")
                return payload if status == 200 else None
        return None

    async def _heartbeat_loop(self) -> None:
        while not self.state.supervisor_stopping and not self.state.drain_event.is_set():
            try:
                # First heartbeat runs immediately so a revoked token latches without
                # a 15 s blind window; subsequent ticks are 15 s apart and interrupted
                # immediately by drain.
                if not self.state.supervisor_stopping:
                    await self._heartbeat_once()
                if self.state.supervisor_stopping or self.state.drain_event.is_set():
                    return
                try:
                    await asyncio.wait_for(
                        self.state.drain_event.wait(), timeout=HEARTBEAT_INTERVAL_S
                    )
                    return
                except asyncio.TimeoutError:
                    continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — transient network error; 401 handled inside
                logger.debug("heartbeat tick failed: %s", type(exc).__name__)
                try:
                    await asyncio.wait_for(
                        self.state.drain_event.wait(), timeout=HEARTBEAT_INTERVAL_S
                    )
                    return
                except asyncio.TimeoutError:
                    continue

    async def _lease_loop(self) -> None:
        while not self.state.supervisor_stopping and not self.state.terminal:
            try:
                await asyncio.sleep(GATEWAY_LEASE_RENEW_INTERVAL_S)
                gw = self.gateway
                rc = self.relay_connector
                if (
                    gw is not None
                    and not getattr(gw, "revoked", False)
                    and rc is not None
                    and bool(getattr(rc, "connected", False))
                    and not self.state.supervisor_stopping
                    and not self.state.drain_event.is_set()
                    and hasattr(gw, "authorize")
                ):
                    gw.authorize()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("lease tick failed: %s", type(exc).__name__)

    async def _snapshot_loop(self) -> None:
        while not self.state.supervisor_stopping:
            try:
                await asyncio.sleep(DIRTY_SNAPSHOT_INTERVAL_S)
                async with self._idle.checkpoint if self._idle else nullcontext():
                    if self._idle and self._idle.offer:
                        continue
                    if not self.state.supervisor_stopping and self._workspace_dirty():
                        await self._upload_snapshot_pair()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("dirty snapshot tick failed: %s", type(exc).__name__)

    async def _interruptible_sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self.state.drain_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def _mirror_sse_loop(self) -> None:
        """Observe loopback daemon SSE to drive turn-end sync and dirty snapshots."""
        dsid = self.state.daemon_session_id
        if not dsid:
            return
        loopback = self._ensure_loopback_client()
        # The daemon sends SSE keepalives. A silent half-open response
        # otherwise prevents recovery until this entire segment is drained.
        timeout = httpx.Timeout(connect=5.0, read=45.0, write=15.0, pool=5.0)
        sse_path = f"/api/sessions/{dsid}/events"
        while not self.state.supervisor_stopping and not self.state.terminal:
            try:
                async with loopback.stream(
                    "GET",
                    sse_path,
                    params={"tail": "100"},
                    headers=self._loopback_auth(accept="text/event-stream"),
                    timeout=timeout,
                ) as resp:
                    if resp.status_code != 200:
                        await self._interruptible_sleep(3.0)
                        continue
                    block: list[str] = []
                    async for line in resp.aiter_lines():
                        # A graceful drain waits for the current turn. Keep its
                        # observer alive until that boundary (never on revoke).
                        if self.state.terminal or (
                            self.state.supervisor_stopping and not self.state.active_turn
                        ):
                            return
                        stripped = (
                            line.decode("utf-8") if isinstance(line, (bytes, bytearray)) else line
                        ).rstrip("\r")
                        if stripped == "":
                            if block:
                                await self._handle_daemon_sse_block(block)
                                block = []
                        else:
                            block.append(stripped)
                    # Clean EOF is still a disconnect. Do not spin against an
                    # unavailable daemon returning an empty 200 response.
                    if not self.state.supervisor_stopping and not self.state.terminal:
                        await self._interruptible_sleep(2.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — reconnect after brief backoff
                logger.debug("mirror SSE stream ended: %s", type(exc).__name__)
                if not self.state.supervisor_stopping:
                    await self._interruptible_sleep(2.0)

    async def _handle_daemon_sse_block(self, block: str | list[str]) -> None:
        if isinstance(block, list):
            block = "\n".join(block)
        if not block.strip():
            return
        kind = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                kind = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
        if not data_lines:
            return
        raw_data = "\n".join(data_lines)
        obj: Any = None
        try:
            obj = json.loads(raw_data)
        except ValueError:
            obj = None
        dtype = ""
        turn_id = ""
        if isinstance(obj, dict):
            dtype = str(obj.get("type") or "")
            turn_id = str(
                obj.get("turn_id")
                or obj.get("turnId")
                or obj.get("id")
                or obj.get("event_id")
                or ""
            )
        eff = (dtype or kind or "").lower()
        turn_started = eff in ("turn_start", "turn_started", "agent_start") or eff.startswith(
            "turn_start"
        )
        turn_ended = (
            eff in ("turn_end", "turn_complete", "turn_completed", "agent_end")
            or "turn_end" in eff
            or "turn_complete" in eff
            or "agent_end" in eff
        )
        # The daemon's session SSE emits no turn_start/turn_end events: its one
        # live shape is `event: projection`, whose `streaming` boolean is the
        # session's own turn state (AgentStartEvent sets it True, AgentEndEvent
        # clears it). Drive turn state from that — a false->true edge is a turn
        # start, a true->false edge is the turn end that runs the mirror +
        # snapshot path below. Without it active_turn latched True at the first
        # dispatch and never cleared: heartbeats kept reporting active_turn,
        # the turn-end mirror never ran, and a drain waited out its budget
        # (Window B retry #9). Explicit turn_* event names above still count
        # for older producers.
        if (
            not turn_started
            and not turn_ended
            and kind == "projection"
            and isinstance(obj, dict)
            and isinstance(obj.get("streaming"), bool)
        ):
            streaming_now = bool(obj["streaming"])
            if streaming_now:
                self._turn_streaming_seen = True
                if not self.state.active_turn:
                    turn_started = True
            else:
                # A fast reply can finish before the first subscription, or
                # entirely during a reconnect. The daemon publishes an explicit
                # terminal reason AND a stable, final reply ID. A bare idle
                # seed or pointer to the previous turn must not commit a new
                # mirror. Avoid using text (identical replies are legitimate).
                rows = obj.get("transcript")
                terminal_id = None
                if obj.get("stop_reason") in ("completed", "aborted") and isinstance(rows, list):
                    for row in reversed(rows):
                        if not isinstance(row, dict):
                            continue
                        # Errors and interrupted turns may never have produced
                        # assistant text. The daemon seals a terminal notice.
                        if row.get("kind") == "notice" and row.get("terminal") is True:
                            terminal_id = row.get("id")
                            break
                        if row.get("kind") not in ("assistant", "user", "steer"):
                            continue
                        if row.get("kind") == "assistant" and row.get("final") is True:
                            terminal_id = row.get("id")
                        break
                if isinstance(terminal_id, str) and terminal_id:
                    if terminal_id != self._last_terminal_row:
                        turn_id = f"terminal:{terminal_id}"
                        turn_ended = True
                    self._last_terminal_row = terminal_id
                turn_ended = turn_ended or (self.state.active_turn and self._turn_streaming_seen)
                if not turn_ended and self.state.active_turn:
                    # The dispatch sets active_turn optimistically before the
                    # turn starts streaming; a still-false projection in that
                    # gap is "not started yet", not a turn end.
                    self.state.active_turn = False
                self._turn_streaming_seen = False
        if turn_started:
            self.state.active_turn = True
            if turn_id and turn_id in self._seen_turn_end_keys:
                # Replay of an already-mirrored turn's start after reconnect: do not re-open.
                self.state.active_turn = False
        if turn_ended:
            was_active = self.state.active_turn
            self.state.active_turn = False
            self._turn_streaming_seen = False
            dedupe_key = turn_id or f"active-turn-{self.state.turn_counter}"
            already = dedupe_key in self._seen_turn_end_keys
            if not already and (was_active or bool(turn_id)):
                self._seen_turn_end_keys.add(dedupe_key)
                if len(self._seen_turn_end_keys) > 512:
                    oldest = next(iter(self._seen_turn_end_keys))
                    self._seen_turn_end_keys.discard(oldest)
                self.state.turn_counter += 1
                self.state.snapshot_dirty = True
                # The final pair and its mirror have a single writer. A late
                # SSE boundary invalidates that attempt via turn_counter.
                if self._idle and self._idle.offer:
                    await self._idle.released.wait()
                async with self._idle.checkpoint if self._idle else nullcontext():
                    committed = await self._post_turn_mirror()
                    if not committed and not self.state.supervisor_stopping:
                        # The durable history can lag a fast terminal projection.
                        # Retry once, interruptibly, without delaying healthy runs
                        # or waiting for another turn that might never arrive.
                        await self._interruptible_sleep(0.25)
                        await self._post_turn_mirror()
                    if not self.state.supervisor_stopping and self._workspace_dirty():
                        await self._upload_snapshot_pair()

    async def _roll_watchdog_loop(self) -> None:
        while not self.state.supervisor_stopping:
            try:
                await asyncio.sleep(5.0)
                rc = self.relay_connector
                if rc is not None and getattr(rc, "revoked", None) is not None:
                    ev = rc.revoked
                    if isinstance(ev, asyncio.Event) and ev.is_set():
                        self._revoke_now()
                        return
                if self._idle and self._idle.committing:
                    # Reconcile before a roll; an unknown CAS is not permission
                    # to start a paid replacement.
                    continue
                if self.segment_deadline_unix and (
                    time.time() >= self.segment_deadline_unix - ROLL_DRAIN_BEFORE_DEADLINE_S
                ):
                    self.state.begin_drain("segment_roll")
                    return
                gw = self.gateway
                if (
                    gw is not None
                    and getattr(gw, "revoked", False)
                    and not self.state.supervisor_stopping
                ):
                    self.state.begin_drain("gateway_revoked")
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("roll watchdog tick failed: %s", type(exc).__name__)

    # -- Graceful drain, roll and SIGTERM handling --------------------------

    async def _perform_drain(self) -> int:
        """Drain to turn boundary, upload final snapshot pair, settle, exit (0 or 1)."""
        self.state.supervisor_stopping = True
        if requests := getattr(self._daemon, "cloud_requests", None):
            await requests.quiesce()
        if self.gateway is not None:
            self.gateway.revoked = True

        if self.state.drain_kind == "revoked" or self.state.terminal:
            return 1

        dsid = self.state.daemon_session_id or None
        if self._idle and self._idle.committing:
            # Never emit bare `draining` (which rolls) or replace the pair
            # bound by the service CAS. Unknown remains fenced even on SIGTERM.
            if not self._idle.committed or self.control is None:
                return 1
            status, _, _ = await self.control.post(
                "drain-complete",
                {
                    "cloud_session_id": self.state.cloud_session_id,
                    "active_generation": self.state.active_generation,
                    "daemon_session_id": dsid,
                    "roll_ready": False,
                    "mirror_committed": True,
                    "snapshot_committed": True,
                },
                timeout=10.0,
            )
            return 0 if status == 200 else 1
        # Quiescing closes ingress, not an in-flight dirty/SSE publication.
        # Join that writer before even announcing the drain, so its PUT URLs
        # can never be mistaken for the service's two post-drain witnesses.
        if self._idle:
            try:
                await asyncio.wait_for(
                    self._idle.checkpoint.acquire(), timeout=GRACEFUL_DRAIN_BUDGET_S - 35.0
                )
            except TimeoutError:
                return 1  # never race an unresolved writer to buy a successor
            try:
                if self.state.terminal or self._idle.committing:
                    return 1
                return await self._drain_checkpoint(dsid)
            finally:
                self._idle.checkpoint.release()
        return await self._drain_checkpoint(dsid)

    async def _drain_checkpoint(self, dsid: str | None) -> int:
        rolling = self.state.drain_kind in ("segment_roll", "server_roll")
        roll_ready = rolling
        if rolling and self._idle:
            roll_ready = await self._idle.start_roll(self._heartbeat_body())
            if self.state.terminal:
                return 1
        drain_sync_body: dict[str, Any] = {
            "status": "draining",
            "cloud_session_id": self.state.cloud_session_id,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
        }
        if dsid:
            drain_sync_body["daemon_session_id"] = dsid
        if isinstance(self.state.last_mirror_cursor, int):
            drain_sync_body["last_mirror_cursor"] = int(self.state.last_mirror_cursor)
        d_status = await self._post_sync(drain_sync_body)
        if d_status == 401 or (self._idle and rolling and d_status != 200):
            return 1

        budget_start = time.monotonic()
        turn_wait_bound = float(
            getattr(self, "turn_drain_wait_s", max(0.0, GRACEFUL_DRAIN_BUDGET_S - 35.0))
        )
        while self.state.active_turn and (time.monotonic() - budget_start) < turn_wait_bound:
            await asyncio.sleep(0.5)

        if self.state.active_turn and dsid:
            try:
                loopback = self._ensure_loopback_client()
                await asyncio.wait_for(
                    loopback.post(
                        f"/api/sessions/{dsid}/command",
                        json={"op": "abort", "command_id": str(uuid.uuid4())},
                        headers=self._loopback_auth(),
                        timeout=5.0,
                    ),
                    timeout=5.0,
                )
            except Exception:  # noqa: BLE001 — best-effort checkpoint before snapshot
                pass
            self.state.active_turn = False
        final_mirror = False
        if dsid and not self.state.supervisor_stopping_mirror_skip:
            try:
                final_mirror = await asyncio.wait_for(
                    self._post_turn_mirror(final=True), timeout=15.0
                )
            except Exception:  # noqa: BLE001
                pass

        pair = None
        try:
            pair = await asyncio.wait_for(self._upload_snapshot_pair(force=True), timeout=35.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Final snapshot upload error: %s", type(exc).__name__)

        # Seal and attest this exact upload, never the mutable latest pointer.
        snap_ok = bool(pair)
        finish_body: dict[str, Any] = {
            "status": "drain-complete",
            "cloud_session_id": self.state.cloud_session_id,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "latest_snapshot": dict(pair) if pair else None,
            "delivered_command_ids": sorted(self.state.delivered_all),
            "mirror_committed": bool(self.state.mirror_committed and snap_ok),
        }
        if dsid:
            finish_body["daemon_session_id"] = dsid
        if isinstance(self.state.last_mirror_cursor, int):
            finish_body["last_mirror_cursor"] = int(self.state.last_mirror_cursor)
        finish_status = await self._post_sync(finish_body)
        if roll_ready and self._idle:
            # A workspace-only upload still serves normal checkpointing but
            # cannot attest a complete handoff. The final owner proof must be
            # the *last* await before dispatching that dedicated receipt.
            roll_ready = (
                final_mirror
                and pair is not None
                and finish_status == 200
                and bool(finish_body["mirror_committed"])
                and _snapshot_binding(
                    pair.get("workspace_snapshot_id"), pair.get("workspace_sha256")
                )
                and _snapshot_binding(pair.get("session_snapshot_id"), pair.get("session_sha256"))
                and pair["workspace_snapshot_id"] != pair["session_snapshot_id"]
                and await self._idle.roll_live()
                and pair == self.state.latest_snapshot_pair == finish_body["latest_snapshot"]
            )
        if self.control is not None:
            try:
                dc_payload: dict[str, Any] = {
                    "cloud_session_id": self.state.cloud_session_id,
                    "active_generation": self.state.active_generation,
                    "roll_ready": roll_ready,
                    "mirror_committed": finish_body["mirror_committed"],
                    "snapshot_committed": snap_ok,
                }
                if dsid:
                    dc_payload["daemon_session_id"] = dsid
                if roll_ready and self._idle:
                    dc_payload["latest_snapshot"] = pair
                await self.control.post("drain-complete", dc_payload, timeout=10.0)
            except Exception:  # noqa: BLE001 — `/sync` already carried drain-complete
                pass
        return 0

    async def _cleanup(self) -> None:
        self.state.supervisor_stopping = True
        if requests := getattr(self._daemon, "cloud_requests", None):
            await requests.quiesce()
            requests.close()
        for server in self._uvicorn_servers:
            try:
                server.should_exit = True
            except Exception:
                pass
        rc = self.relay_connector
        if rc is not None and hasattr(rc, "close"):
            try:
                await asyncio.wait_for(rc.close(), timeout=5.0)
            except Exception:
                pass
        for t in list(self._tasks) + list(self._server_tasks):
            if not t.done():
                t.cancel()
        all_tasks = list(self._tasks) + list(self._server_tasks)
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        if self._loopback_client is not None and not self._external_loopback:
            await self._loopback_client.aclose()
            self._loopback_client = None
        if self._shared_client is not None and not self._external_shared:
            await self._shared_client.aclose()
            self._shared_client = None
        if self.control is not None and not self._external_control:
            await self.control.aclose()
        # Clear held credential-lease material and its injected store rows so
        # teardown leaves nothing live (best effort; never fatal).
        try:
            self._drop_all_credential_leases()
        except Exception as exc:  # noqa: BLE001
            logger.debug("credential lease cleanup failed: %s", type(exc).__name__)
        # Clear in-memory credentials on exit so teardown heap holds nothing live.
        self._run_token = ""
        self._mobile_password = ""
        os.environ.pop("RADIENT_API_KEY", None)

    # -- Top-level strict lifecycle -----------------------------------------

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, lambda: self.state.begin_drain("sigterm"))
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    async def run(
        self,
        *,
        token: str | None = None,
        token_fd: int | None = None,
        allow_reexec: bool = True,
        install_signals: bool = True,
    ) -> int:
        """Execute §3.2 steps 1–8 in strict order, then serve until drain."""
        t_total = time.monotonic()
        # Steps 1: harden prctl BEFORE token load, then load token via fd + re-exec.
        apply_prctl_hardening()
        if token is not None:
            run_token = token.strip()
            os.environ.pop(ENV_RUN_TOKEN, None)
            if not run_token:
                return 2
        else:
            run_token, _ = load_initial_run_token(token_fd=token_fd, allow_reexec=allow_reexec)
        self._run_token = run_token

        raw_origin = str(self._env.get(ENV_SERVER_BASE_URL) or DEFAULT_CLOUD_SERVER_BASE_URL)
        self.origin = validate_cloud_server_base_url(raw_origin)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_root / "tmp").mkdir(parents=True, exist_ok=True, mode=0o700)
        # Write config.yml BEFORE step-3 probes so child_environment() reflects it.
        write_runner_config(self.config_dir, self.origin)

        if self.control is None:
            self.control = RunnerControlClient(
                cloud_server_base_url=self.origin, run_token=run_token
            )

        restoring = False
        try:
            # Bound elapsed server time conservatively from BEFORE the fetch:
            # boot, probes, restores and clock steps must never extend a segment.
            self._bootstrap_started_ns = time.monotonic_ns()
            # Step 2: fetch runner bootstrap & verify generation / port equality.
            t_phase = time.monotonic()
            if hasattr(self.control, "fetch_bootstrap"):
                bootstrap = await self.control.fetch_bootstrap()
                if (
                    isinstance(self.control, RunnerControlClient)
                    and self.control.bootstrap_started_ns is not None
                ):
                    self._bootstrap_started_ns = self.control.bootstrap_started_ns
            else:
                st, body, _ = await self.control.post("bootstrap", {}, timeout=30.0)
                if not (200 <= st < 300) or body is None:
                    raise RunnerBootError(f"Bootstrap request failed (HTTP {st}).")
                bootstrap = body

            gen_env = self._env.get(ENV_GENERATION)
            expected_gen: int
            if gen_env is not None and str(gen_env).strip() != "":
                try:
                    expected_gen = int(str(gen_env).strip())
                except ValueError:
                    raise RunnerBootError("LOP_CLOUD_GENERATION is not an integer.") from None
            else:
                expected_gen = int(bootstrap.get("active_generation") or 0)

            checked = self.validate_bootstrap(bootstrap, expected_gen)
            self.state.cloud_session_id = str(bootstrap["cloud_session_id"])
            env_sid = self._env.get(ENV_SESSION_ID)
            if env_sid and str(env_sid) != self.state.cloud_session_id:
                raise RunnerBootError("LOP_CLOUD_SESSION_ID does not match bootstrap.")
            self.state.active_generation = int(bootstrap["active_generation"])
            self.gateway_port = int(checked["gateway_port"])
            snap_init = bootstrap.get("latest_snapshot")
            if isinstance(snap_init, Mapping):
                self.state.latest_snapshot_pair = {
                    "workspace_snapshot_id": snap_init.get("workspace_snapshot_id"),
                    "session_snapshot_id": snap_init.get("session_snapshot_id"),
                    "workspace_sha256": snap_init.get("workspace_sha256"),
                    "session_sha256": snap_init.get("session_sha256"),
                }
            self.segment_deadline_unix = _parse_deadline_unix(
                bootstrap.get("deadline_at")
                or bootstrap.get("segment_deadline_at")
                or bootstrap.get("segment_deadline")
            )
            if self.segment_deadline_unix <= 0:
                self.segment_deadline_unix = time.time() + DEFAULT_SEGMENT_DURATION_S
            t_phase = _log_phase("step2_bootstrap", t_phase)

            # Step 3: strict isolation probes BEFORE model env assignment and daemon.
            await asyncio.to_thread(self._run_probes_sync, bootstrap)
            logger.info("runner step 3 isolation probes passed")
            t_phase = _log_phase("step3_probes", t_phase)

            # Step 4: refuse prior-state failures before there is any daemon,
            # external ingress, lease material, or executable schedule index.
            restoring = not _fresh_bootstrap(bootstrap)
            if await self._step4_restore_snapshots(bootstrap) == "history_only":
                raise RunnerBootError("Prior session could not be restored.")
            t_phase = _log_phase("step4_restore", t_phase)

            # Step 4b: clone requested repo after restore, before daemon start / queued prompts.
            await self._prepare_repo_workspace(bootstrap)
            t_phase = _log_phase("step4b_repo", t_phase)

            # Step 4c: definitions profile -> mcp.json (references only).
            self._apply_definitions_profile(bootstrap)
            t_phase = _log_phase("step4c_profile", t_phase)

            # Step 5: in-process loopback mobile/daemon uvicorn + config + model env.
            await self._step5_start_mobile_daemon(
                restore_config=bootstrap["session_config"] if restoring else None
            )
            t_phase = _log_phase("step5_daemon", t_phase)

            # Step 6: Gateway on gateway_port with max_stream_seconds=1800.
            await self._step6_start_gateway(bootstrap)
            t_phase = _log_phase("step6_gateway", t_phase)

            # Step 7: preserve relay/daemon startup overlap for fresh boots.
            # A recovery connects only after the exact owner acknowledges.
            if not restoring:
                await self._step7_start_relay(bootstrap)
                t_phase = _log_phase("step7_relay", t_phase)

            # Step 7b: credential leases. Fetched after the daemon is up and
            # BEFORE the session starts/drains queued commands so the first
            # turn sees the leased material; 404 (service not enabled) never
            # fails boot and skips the poll loop.
            await self._fetch_credential_leases()

            # Step 8: create/resume local session, report ready, drain queued commands.
            dsid = await self._step8_start_session_and_drain(bootstrap)
            self.state.daemon_session_id = dsid
            t_phase = _log_phase("step8_ready", t_phase)

            if install_signals:
                self._install_signal_handlers()

            # Runtime duty tasks (15s heartbeat, 5s lease renew, 60s dirty snapshot,
            # loopback SSE turn-end mirror, 2h segment roll / revoke watchdog,
            # 60s credential lease refresh when the lease service is enabled).
            self._tasks.extend(
                [
                    asyncio.create_task(self._heartbeat_loop(), name="rc-heartbeat"),
                    asyncio.create_task(self._lease_loop(), name="rc-lease-renew"),
                    asyncio.create_task(self._snapshot_loop(), name="rc-dirty-snapshot"),
                    asyncio.create_task(self._mirror_sse_loop(), name="rc-mirror-sse"),
                    asyncio.create_task(self._roll_watchdog_loop(), name="rc-roll-watchdog"),
                ]
            )
            if not self._credential_leases_disabled and self.control is not None:
                self._tasks.append(
                    asyncio.create_task(self._credential_lease_loop(), name="rc-credential-leases")
                )
            logger.info("runner ready in %.2fs", time.monotonic() - t_total)
            await self.state.drain_event.wait()
            code = await self._perform_drain()
            self.state.exit_code = code
            return code
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — fail closed before/at serving
            if isinstance(exc, _IncompleteCheckpoint):
                # No manifest is returned on this authenticated conflict. Use
                # only the task's own binding; /sync independently checks both
                # against its principal. Never borrow IDs from an error body.
                sid = self._env.get(ENV_SESSION_ID)
                generation = self._env.get(ENV_GENERATION, "")
                if sid and re.fullmatch(r"[1-9][0-9]{0,18}", generation):
                    self.state.cloud_session_id = sid
                    self.state.active_generation = int(generation)
                    await self._refuse_restore()
            elif restoring and self.state.session_status != "running":
                await self._refuse_restore()
            # Log exception class and safe own-literal only; never bodies/tokens.
            msg = (
                str(exc)
                if isinstance(exc, (RunnerBootError, IsolationProbeError))
                else type(exc).__name__
            )
            logger.error("Cloud runner aborted (exit 1): %s: %s", type(exc).__name__, msg)
            self.state.exit_code = 1
            return 1
        finally:
            await self._cleanup()


# -- Re-exec token channel ----------------------------------------------------


def exec_token_reexec(
    token: str,
    *,
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    execve: Callable[[str, list[str], dict[str, str]], Any] = os.execve,
) -> None:
    """Replace this process image once so initial `envp` carries no run token.

    Writes ``token`` to a pipe, passes the read end across ``execve`` via
    ``LOP_RUN_TOKEN_FD`` + ``LOP_RUNNER_REEXECED=1`` in a scrubbed environment,
    and never returns in production. Tests inject ``execve`` to capture args.
    """
    target_argv = (
        list(argv)
        if argv is not None
        else [sys.executable, "-m", "local_operator.remote_compute.runner", *sys.argv[1:]]
    )
    base = dict(os.environ if env is None else env)
    rfd, wfd = os.pipe()
    try:
        os.write(wfd, token.encode("utf-8"))
        os.close(wfd)
        wfd = -1
        os.set_inheritable(rfd, True)
        clean = build_reexec_env(base, token_fd=rfd)
        # ``execve`` does not close non-CLOEXEC fds, so closing rfd in the child
        # happens in `read_token_from_fd` after re-exec.
        execve(sys.executable, target_argv, clean)
    finally:
        if wfd >= 0:
            try:
                os.close(wfd)
            except OSError:
                pass
        try:
            os.close(rfd)
        except OSError:
            pass


def load_initial_run_token(
    *,
    token_fd: int | None = None,
    allow_reexec: bool = True,
) -> tuple[str, bool]:
    """Read run token for step 1 and scrub it out of this process's envp.

    Returns ``(token, needs_supervisor_continue)``. When ``allow_reexec`` is True
    and the process was started with ``LOP_RUN_TOKEN`` in its environment (or an
    explicit ``token_fd``), this performs the single re-exec and never returns.
    On the post-re-exec boot it returns the token read from the inherited pipe.
    """
    reexeced = os.environ.get(ENV_REEXECED) == "1"
    env_token = os.environ.pop(ENV_RUN_TOKEN, None)
    fd_str = os.environ.get(ENV_RUN_TOKEN_FD, "").strip()
    os.environ.pop(ENV_RUN_TOKEN_FD, None)
    # RADIENT_API_KEY, if inherited from a parent shell, must never remain in envp.
    os.environ.pop("RADIENT_API_KEY", None)

    if reexeced:
        fd_str = str(token_fd) if token_fd is not None else fd_str
        if not fd_str or not fd_str.isdigit():
            raise RunnerBootError("Re-exec boot is missing its run-token descriptor.")
        return read_token_from_fd(int(fd_str), close_fd=True), False

    fd_to_read: int | None = token_fd if token_fd is not None else None
    if fd_to_read is None and fd_str.isdigit():
        fd_to_read = int(fd_str)
    token = env_token.strip() if env_token and env_token.strip() else ""
    if fd_to_read is not None:
        token = read_token_from_fd(fd_to_read, close_fd=True)
    if not token:
        raise RunnerBootError("No LOP_RUN_TOKEN supplied on inherited fd or environment.")
    if allow_reexec:
        exec_token_reexec(token)
        # os.execve never returns; if a test double returns, fail closed so we
        # never run with a contaminated initial envp thinking we re-executed.
        raise RunnerBootError("Run-token re-exec returned unexpectedly.")
    return token, False


# -- Runner control-plane HTTP client (RunTokenMiddleware endpoints) ----------


def _unwrap_envelope(body: Any) -> dict[str, Any] | None:
    if not isinstance(body, dict):
        return None
    if "result" in body and set(body.keys()) <= {"msg", "result", "code", "error"}:
        inner = body["result"]
        return inner if isinstance(inner, dict) else None
    return body


class RunnerControlClient:
    """Async client for `<LOP_CLOUD_SERVER_BASE_URL>/v1/remote-compute/runners/*`.

    Holds the run token in a private attribute (heap only). Never logs request
    bodies, response bodies, presigned URLs or tokens; never chains `httpx`
    transport exceptions (which carry request headers including the bearer).
    """

    def __init__(
        self,
        *,
        cloud_server_base_url: str,
        run_token: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.origin = validate_cloud_server_base_url(cloud_server_base_url)
        self.runners_base = f"{self.origin}/v1/remote-compute/runners"
        self.model_base_url = f"{self.origin}/v1"
        self._run_token = run_token
        self.bootstrap_started_ns: int | None = None
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def post(
        self, endpoint: str, body: dict[str, Any] | None = None, *, timeout: float = 30.0
    ) -> tuple[int, dict[str, Any] | None, float | None]:
        """One POST; returns `(http_status, unwrapped_dict_or_None, retry_after)`.

        `http_status` is `0` when no HTTP response arrived (timeout/network error).
        """
        url = f"{self.runners_base}/{endpoint.lstrip('/')}"
        network_failure = False
        try:
            resp = await self._client.post(
                url,
                json=body if body is not None else {},
                headers={
                    "Authorization": f"Bearer {self._run_token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=timeout,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            network_failure = True
            resp = None
        if network_failure or resp is None:
            return 0, None, None
        status = int(resp.status_code)
        retry_after: float | None = None
        ra_header = resp.headers.get("Retry-After")
        if ra_header and ra_header.strip().isdigit():
            retry_after = float(min(int(ra_header.strip()), 7200))
        payload: dict[str, Any] | None = None
        if status == 409 and endpoint == "bootstrap":
            try:
                conflict = resp.json()
            except (ValueError, RecursionError):
                conflict = None
            if isinstance(conflict, dict) and conflict.get("code") == "snapshot_incomplete":
                raise _IncompleteCheckpoint("Cloud checkpoint is incomplete.")
        if 200 <= status < 300 and (
            endpoint == "requests/commit"
            or (endpoint == "heartbeat" and body and "idle_quiet" in body)
            or (endpoint == "sync" and body and "idle_offer" in body)
        ):
            # This receipt is one authorization to settle. Unlike bootstrap,
            # never accept a nested envelope, duplicate keys or a clipped body.
            from local_operator.remote_compute.runner_request_wire import (
                MAX_COMMIT,
                decode,
            )

            try:
                return status, decode(resp.content, MAX_COMMIT), None
            except ValueError:
                return status, None, None
        if 200 <= status < 300:
            try:
                raw = resp.json()
            except ValueError:
                return status, None, retry_after
            if isinstance(raw, dict):
                payload = _unwrap_envelope(raw)
                if payload is None and isinstance(raw, dict):
                    payload = raw
        return status, payload, retry_after

    async def fetch_bootstrap(
        self, *, max_attempts: int = 10, retry_sleep_s: float = 2.0
    ) -> dict[str, Any]:
        """Step 2: POST `/runners/bootstrap` with bounded transient retries."""
        last_status = 0
        for attempt in range(max_attempts):
            # Pin the winning request, not time spent sleeping between retries:
            # server_time is freshly sampled for each authenticated bootstrap.
            self.bootstrap_started_ns = time.monotonic_ns()
            status, body, retry_after = await self.post("bootstrap", {}, timeout=30.0)
            last_status = status
            if 200 <= status < 300 and isinstance(body, dict):
                return body
            if status in (400, 401, 403, 404, 422):
                raise RunnerBootError(f"Runner bootstrap refused (HTTP {status}).")
            delay = min(retry_sleep_s * (attempt + 1), 15.0)
            if retry_after is not None:
                delay = min(max(delay, retry_after), 30.0)
            await asyncio.sleep(delay)
        raise RunnerBootError(
            f"Runner bootstrap unavailable after retries (last HTTP {last_status})."
        )


# -- Step 5: loopback daemon, cookie auth, runner config ----------------------


def loopback_cookie_header(mobile_password: str) -> str:
    """Exact `Cookie` header value for loopback `mobile/daemon` calls (heap only)."""
    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    return f"{COOKIE_NAME}={sign_cookie(mobile_password)}"


def loopback_headers(
    mobile_password: str,
    *,
    accept: str = "application/json",
    port: int = MOBILE_LOOPBACK_PORT,
) -> dict[str, str]:
    """Headers satisfying `authed` and `cross_origin_mutation` on loopback."""
    return {
        "Cookie": loopback_cookie_header(mobile_password),
        "Origin": f"http://{MOBILE_LOOPBACK_HOST}:{port}",
        "Accept": accept,
    }


def build_mobile_daemon(mobile_password: str, *, port: int = MOBILE_LOOPBACK_PORT) -> Any:
    """Construct the production `MobileDaemon` on loopback with random password.

    `push_lane` is left `None` (RFC §3.2: no tunnel push of cloud sessions to a
    home device; clients stream through `agent-server` instead), while
    `dial_registrants=True` keeps normal session attach behaviour and watcher
    hooks active exactly as `mobile/service.py` configures them.
    """
    from local_operator.mobile.daemon import MobileDaemon, SessionTable, build_app

    table = SessionTable()
    daemon = MobileDaemon(
        port=port,
        password=mobile_password,
        dial_registrants=True,
        push_lane=None,
        push_lane_factory=None,
        table=table,
    )
    daemon.password = mobile_password
    daemon.watch_display_settings()
    daemon.watch_ask_visibility()
    app = build_app(daemon, cloud_runner=True)
    return daemon, app


# -- Step 8: create/resume session and drain commands -------------------------


def deterministic_create_request_id(cloud_session_id: str, generation: int, kind: str) -> str:
    """`uuid5(NAMESPACE_URL, f'{cloud_session_id}:g:{active_generation}:{kind}')`."""
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{cloud_session_id}:g:{int(generation)}:{kind}",
        )
    )


def _extract_session_ids_from_listing(payload: Any) -> set[str]:
    rows: Any = payload
    if isinstance(payload, dict):
        for key in ("sessions", "result", "items"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
        else:
            return set()
    if not isinstance(rows, list):
        return set()
    ids: set[str] = set()
    for row in rows:
        if isinstance(row, str) and is_valid_daemon_session_id(row):
            ids.add(row)
        elif isinstance(row, dict):
            for key in ("session_id", "id"):
                val = row.get(key)
                if is_valid_daemon_session_id(val):
                    ids.add(str(val))
                    break
    return ids


async def wait_for_session_listed(
    loopback: httpx.AsyncClient,
    daemon_session_id: str,
    headers: Mapping[str, str],
    *,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.25,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            resp = await loopback.get("/api/sessions", headers=dict(headers), timeout=5.0)
            if 200 <= resp.status_code < 300:
                try:
                    payload = resp.json()
                except ValueError:
                    payload = None
                if daemon_session_id in _extract_session_ids_from_listing(payload):
                    return True
        except httpx.HTTPError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(poll_interval_s, remaining))


def build_start_body(
    *,
    session_config: Mapping[str, Any],
    cloud_session_id: str,
    generation: int,
    kind: str,
    default_cwd: str = "/workspace",
) -> dict[str, Any]:
    """Allowed JSON keys ONLY for `POST /api/sessions/start` (RFC §3.2 L187).

    `start_receipts.py` rejects unknown keys with 400 `invalid_start_request`:
    NEVER include `session_id`, `images` or unknown fields here.
    """
    model_id = session_config.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise RunnerBootError("session_config is missing model_id.")
    cwd = session_config.get("cwd") or default_cwd
    if not isinstance(cwd, str) or not cwd:
        cwd = default_cwd
    body: dict[str, Any] = {
        "create_request_id": deterministic_create_request_id(cloud_session_id, generation, kind),
        "cwd": cwd,
        "provider": "radient",
        "model_id": model_id,
    }
    effort = session_config.get("effort")
    if effort is not None:
        body["effort"] = effort
    return body


async def create_or_resume_daemon_session(
    loopback: httpx.AsyncClient,
    *,
    bootstrap: Mapping[str, Any],
    mobile_password: str,
    restore_state: str,
    default_cwd: str = "/workspace",
    resume_timeout_s: float = 30.0,
    loopback_port: int = MOBILE_LOOPBACK_PORT,
) -> tuple[str, bool, int | None]:
    """Step 8: only a positively fresh boot may create a daemon session.

    Returns `(daemon_session_id, used_resume, pid)`. `daemon_session_id` is validated
    to be 12 lowercase hex characters.
    """
    session_config = bootstrap.get("session_config")
    if not isinstance(session_config, Mapping):
        session_config = {}
    cloud_session_id = str(bootstrap["cloud_session_id"])
    generation = int(bootstrap["active_generation"])
    prior_id = session_config.get("prior_daemon_session_id")
    headers = loopback_headers(mobile_password, port=loopback_port)

    if restore_state == "restored" and is_hex_session_id(prior_id):
        try:
            resp = await loopback.post(
                "/api/sessions/resume",
                json={"session_id": prior_id},
                headers=dict(headers),
                timeout=resume_timeout_s,
            )
            if resp.status_code == 200:
                from local_operator.remote_compute.runner_request_wire import (
                    MAX_INPUT,
                    decode,
                )

                # Do not let a duplicate key turn a contradictory owner receipt
                # into a match via the JSON decoder's last-write-wins behavior.
                data = decode(resp.content, MAX_INPUT)
                if (
                    data.get("ok") is True
                    and data.get("session_id") == prior_id
                    and data.get("starting") is True
                    and type(data.get("pid")) is int
                    and data["pid"] > 0
                    and "error" not in data
                ):
                    return str(prior_id), True, data["pid"]
        except (httpx.HTTPError, ValueError):
            pass
        # An ambiguous reply can already have spawned a child. Do not retry
        # or send its command to an unverified owner, even for a paired restore.
        raise RunnerBootError("Resume did not acknowledge the original session.")

    if restore_state != "fresh" or not _fresh_bootstrap(bootstrap):
        raise RunnerBootError("Prior session could not be restored.")
    body = build_start_body(
        session_config=session_config,
        cloud_session_id=cloud_session_id,
        generation=generation,
        kind="start",
        default_cwd=default_cwd,
    )
    resp = await loopback.post(
        "/api/sessions/start",
        json=body,
        headers=dict(headers),
        timeout=resume_timeout_s,
    )
    if not (200 <= resp.status_code < 300):
        raise RunnerBootError(f"Local session start refused (HTTP {resp.status_code}).")
    try:
        data = resp.json()
    except ValueError:
        raise RunnerBootError("Local session start returned non-JSON response.") from None
    if not isinstance(data, dict) or data.get("ok") is not True:
        raise RunnerBootError("Local session start did not acknowledge ok=true.")
    sid = data.get("session_id")
    if not is_hex_session_id(sid):
        raise RunnerBootError("Local session start returned invalid session_id shape.")
    daemon_session_id = str(sid)
    if data.get("starting") is True:
        listed = await wait_for_session_listed(loopback, daemon_session_id, headers, timeout_s=30.0)
        if not listed:
            raise RunnerBootError("Local session did not appear in /api/sessions within 30s.")
    return daemon_session_id, False, data.get("pid")


async def dispatch_daemon_prompt_command(
    loopback: httpx.AsyncClient,
    *,
    daemon_session_id: str,
    command_id: str,
    text: str,
    mobile_password: str,
    retry_window_s: float = 30.0,
    loopback_port: int = MOBILE_LOOPBACK_PORT,
) -> bool:
    """POST prompt command with `delivery: queue`; retry transient 409/425 <=30s.

    Retries reuse the SAME `command_id` so daemon-side command deduplication
    collapses any command whose response was lost after execution.
    """
    if not is_hex_session_id(daemon_session_id) or not command_id:
        return False
    payload = {
        "op": "prompt",
        "command_id": command_id,
        "text": text,
        "delivery": "queue",
    }
    headers = loopback_headers(mobile_password, port=loopback_port)
    deadline = time.monotonic() + retry_window_s
    delay = 0.5
    while True:
        transient = False
        try:
            resp = await loopback.post(
                f"/api/sessions/{daemon_session_id}/command",
                json=payload,
                headers=dict(headers),
                timeout=25.0,
            )
            if resp.status_code == 200:
                return True
            if resp.status_code in (409, 425) or (
                resp.status_code == 400 and "starting" in resp.text[:256].lower()
            ):
                transient = True
            elif resp.status_code == 503:
                transient = True
        except httpx.HTTPError:
            transient = True
        if not transient:
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 2, 2.0)


def _parse_deadline_unix(value: Any) -> float:
    """Parse ISO-8601 or epoch seconds into float epoch (0.0 when absent/bad)."""
    import datetime as _dt

    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else 0.0
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.replace(".", "", 1).isdigit():
            return float(raw)
        try:
            dt = _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return 0.0
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return dt.timestamp()
    return 0.0


def _parse_iso_epoch(value: Any) -> float | None:
    """Parse an ISO-8601 timestamp into epoch seconds, or ``None`` when unreadable."""
    import datetime as _dt

    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.replace(".", "", 1).isdigit():
        return float(raw) if float(raw) > 0 else None
    try:
        dt = _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp()


def _self_test_fd_scrub_child() -> int:
    """Child mode used by tests: re-exec scrub then report environ cleanliness.

    Invoked with `--self-test-fd-scrub` and `LOP_RUN_TOKEN` in the initial env.
    Performs real `execve` via `load_initial_run_token`, then prints a JSON
    report proving neither `os.environ` nor Linux `/proc/self/environ` carries
    the token (kernel `envp` is read before `prctl` non-dumpable hardening).
    """
    token, _ = load_initial_run_token(allow_reexec=True)
    proc_clean: bool | None = None
    # PR_SET_DUMPABLE=0 makes /proc/self/environ root-owned 0400 on Linux, so the
    # non-root child itself gets EACCES if it reads after prctl. Read right after
    # re-exec and before prctl; tolerate OSError on masked/hidepid /proc mounts
    # (proc_clean stays None, which `proc_clean is not False` treats as unmeasured).
    if sys.platform.startswith("linux") and Path("/proc/self/environ").exists():
        try:
            raw = Path("/proc/self/environ").read_bytes()
        except OSError:
            raw = None
        if raw is not None:
            proc_clean = token.encode("utf-8") not in raw and b"LOP_RUN_TOKEN=" not in raw
    prctl_info = apply_prctl_hardening()
    env_clean = (
        ENV_RUN_TOKEN not in os.environ
        and "RADIENT_API_KEY" not in os.environ
        and token.encode("utf-8") not in json.dumps(dict(os.environ)).encode("utf-8")
    )
    ok = env_clean and proc_clean is not False
    print(
        json.dumps(
            {
                "ok": ok,
                "reexec_marker": os.environ.get(ENV_REEXECED) == "1",
                "env_clean": env_clean,
                "proc_self_environ_clean": proc_clean,
                "prctl_applied": bool(prctl_info),
            }
        ),
        flush=True,
    )
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry (`lop-cloud-runner` and `python -m local_operator.remote_compute.runner`)."""
    logging.basicConfig(
        level=os.environ.get("LOP_CLOUD_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(prog="lop-cloud-runner")
    parser.add_argument(
        "--token-fd",
        type=int,
        default=None,
        help="Inherited file descriptor carrying the run token (never an argv token).",
    )
    parser.add_argument("--self-test-fd-scrub", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_test_fd_scrub:
        return _self_test_fd_scrub_child()
    sup = CloudRunnerSupervisor()
    try:
        return asyncio.run(sup.run(token_fd=args.token_fd))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
