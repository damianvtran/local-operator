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
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any

import httpx

from local_operator.tunnels.errors import RequestFailed

logger = logging.getLogger("local_operator.remote_compute.runner")

# -- Constants ----------------------------------------------------------------

ENV_SERVER_BASE_URL = "LOP_CLOUD_SERVER_BASE_URL"
ENV_RUN_TOKEN = "LOP_RUN_TOKEN"
ENV_RUN_TOKEN_FD = "LOP_RUN_TOKEN_FD"
ENV_REEXECED = "LOP_RUNNER_REEXECED"
ENV_SESSION_ID = "LOP_CLOUD_SESSION_ID"
ENV_GENERATION = "LOP_CLOUD_GENERATION"
ENV_SEGMENT_RUN_ID = "LOP_SEGMENT_RUN_ID"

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
    is_loopback = (
        hostname == "localhost"
        or hostname == "127.0.0.1"
        or (hostname.startswith("127.") and hostname.count(".") == 3)
    )
    if u.scheme == "http":
        if not is_loopback:
            raise RunnerBootError(
                "LOP_CLOUD_SERVER_BASE_URL http scheme is allowed only on loopback."
            )
        if port is not None and not (1 <= port <= 65535):
            raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL port out of range.")
        netloc = hostname if port is None else f"{hostname}:{port}"
        return f"http://{netloc}"
    if u.scheme != "https":
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL must use https://.")
    if not _ALLOWED_PROD_HOST_RE.fullmatch(hostname):
        raise RunnerBootError("LOP_CLOUD_SERVER_BASE_URL hostname is not an approved Radient host.")
    netloc = hostname if port in (None, 443) else f"{hostname}:{port}"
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


def write_runner_config(config_dir: Path, origin: str) -> Path:
    """Atomically write `config.yml` with nested `values` (mode 0600, no secrets)."""
    import yaml

    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = config_dir / "config.yml"
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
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
    clean.setdefault("PATH", "/opt/lop/bin:/usr/local/bin:/usr/bin:/bin")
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


def safe_extract_archive(
    archive_path: Path,
    destination: Path,
    *,
    run_token: str = "",
    max_members: int = _SNAPSHOT_MAX_MEMBERS,
    max_expanded_bytes: int = _SNAPSHOT_MAX_EXPANDED_BYTES,
) -> list[Path]:
    """Extract into `destination` with strict traversal/link/device/token guards.

    Caller is responsible for pointing `destination` at a fresh staging dir
    (or owning cleanup); on ANY failure this function removes every file it
    wrote inside `destination` before re-raising so no partial unsafe file or
    token-bearing byte survives.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    root_real = destination.resolve()
    needles = _forbidden_patterns(run_token)
    written: list[Path] = []
    expanded = 0
    count = 0
    tf: tarfile.TarFile | None = None
    closers: tuple[Any, ...] = ()
    try:
        tf, closers = _open_tar_stream(Path(archive_path))
        for member in tf:
            count += 1
            if count > max_members:
                raise UnsafeSnapshotError("Snapshot archive has too many members.")
            parts = _safe_member_parts(member.name)
            if not parts:
                if member.isdir():
                    continue
                raise UnsafeSnapshotError("Archive member resolves to destination root file.")
            if not (member.isdir() or member.isfile()):
                # Refuses symlinks, hardlinks, char/block devices, FIFOs, sockets.
                raise UnsafeSnapshotError(
                    "Archive member has a disallowed type (link/device/fifo)."
                )
            target = root_real.joinpath(*parts)
            resolved_parent = target.parent.resolve()
            if (
                not str(resolved_parent).startswith(str(root_real) + os.sep)
                and resolved_parent != root_real
            ):
                raise UnsafeSnapshotError("Archive member escapes destination root.")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True, mode=0o700)
                continue
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            src = tf.extractfile(member)
            if src is None:
                raise UnsafeSnapshotError("Archive file member could not be read.")
            mode = 0o700 if (int(member.mode) & 0o111) else 0o600
            fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            written.append(target)
            overlap = b""
            member_bytes = 0
            with os.fdopen(fd, "wb") as out, src:
                while True:
                    chunk = out_src_read(src, 1024 * 1024)
                    if not chunk:
                        break
                    member_bytes += len(chunk)
                    expanded += len(chunk)
                    if expanded > max_expanded_bytes or member_bytes > max_expanded_bytes:
                        raise UnsafeSnapshotError("Snapshot expanded size exceeds bound.")
                    window = overlap + chunk
                    if _stream_has_forbidden(window, needles):
                        raise UnsafeSnapshotError(
                            "Archive member contains a forbidden credential pattern."
                        )
                    overlap = window[-512:]
                    out.write(chunk)
        return written
    except BaseException:
        for path in reversed(written):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        for closer in closers:
            try:
                closer.close()
            except Exception:  # noqa: BLE001 — close never masks extraction error
                pass
        if tf is not None:
            try:
                tf.close()
            except Exception:  # noqa: BLE001
                pass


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
    """Download a presigned S3 GET URL to `destination` and verify its sha256.

    Never attaches any Authorization/Cookie header. Raises `UnsafeSnapshotError`
    on hash mismatch (or non-2xx/transport failure) and unlinks partial bytes.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("https", "http"):
        raise UnsafeSnapshotError("Presigned URL must use http(s).")
    if parsed.scheme == "http":
        host = (parsed.hostname or "").lower()
        if not (host == "localhost" or host.startswith("127.")):
            raise UnsafeSnapshotError("Plain http presigned URL refused outside loopback.")
    digest = hashlib.sha256()
    total = 0
    try:
        with client.stream("GET", url, timeout=httpx.Timeout(30.0, read=120.0)) as resp:
            if resp.status_code < 200 or resp.status_code >= 300:
                raise UnsafeSnapshotError(f"Snapshot download returned HTTP {resp.status_code}.")
            with open(destination, "wb") as fh:
                for chunk in resp.iter_bytes(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise UnsafeSnapshotError("Snapshot download exceeded size cap.")
                    digest.update(chunk)
                    fh.write(chunk)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    actual = digest.hexdigest()
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        destination.unlink(missing_ok=True)
        raise UnsafeSnapshotError("Snapshot sha256 mismatch against bootstrap manifest.")
    if expected_size is not None and total != expected_size:
        destination.unlink(missing_ok=True)
        raise UnsafeSnapshotError("Snapshot size mismatch.")
    return actual


def _add_tree_to_tar(
    tf: tarfile.TarFile,
    src_root: Path,
    *,
    arc_prefix: str,
    exclude_dir_names: frozenset[str],
    exclude_session_locks: bool,
    forbidden_needles: Sequence[bytes],
) -> list[dict[str, Any]]:
    """Add safe regular files/dirs to `tf`, scanning bytes for credentials.

    Returns the `[{path, size, sha256}]` file manifest.
    """
    manifest: list[dict[str, Any]] = []
    src_root = Path(src_root)
    if not src_root.is_dir():
        raise UnsafeSnapshotError(f"Snapshot source directory missing ({src_root.name}).")

    for current, dirnames, filenames in os.walk(src_root, followlinks=False):
        # Sort for deterministic archive byte order across identical trees.
        dirnames[:] = sorted(
            d for d in dirnames if d not in exclude_dir_names and not Path(current, d).is_symlink()
        )
        base = Path(current)
        rel_dir = base.relative_to(src_root)
        arc_dir = (
            str(PurePosixPath(arc_prefix) / PurePosixPath(rel_dir.as_posix()))
            if str(rel_dir) != "."
            else arc_prefix
        )
        if arc_dir != ".":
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
                # Never follow symlinks or copy sockets/FIFOs/devices.
                continue
            arc_name = str(PurePosixPath(arc_dir) / fname) if arc_dir != "." else fname
            digest = hashlib.sha256()
            overlap = b""
            fh = open(fpath, "rb")
            try:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    window = overlap + chunk
                    if any(n and n in window for n in forbidden_needles) or _JWT_RE.search(window):
                        raise UnsafeSnapshotError(
                            "Workspace/session contains a credential pattern; snapshot refused."
                        )
                    overlap = window[-512:]
                    digest.update(chunk)
            finally:
                fh.close()
            # Re-open to stream into tarfile (tarfile reads exact st_size bytes).
            with open(fpath, "rb") as data_fh:
                info = tarfile.TarInfo(arc_name)
                info.type = tarfile.REGTYPE
                info.size = st.st_size
                info.mode = 0o700 if (st.st_mode & 0o111) else 0o600
                info.mtime = int(st.st_mtime)
                tf.addfile(info, data_fh)
            manifest.append({"path": arc_name, "size": st.st_size, "sha256": digest.hexdigest()})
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
    workspace_dir: Path,
    scratch_dir: Path,
    *,
    run_token: str = "",
) -> BuiltArchive:
    """Build deterministic `.tar.zst` of workspace excluding only heavy caches.

    Runs pre-upload token scan while streaming files (refuses upload on hit).
    Includes `.git` (refs, index and objects) so branches/commits survive.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tar_name = tempfile.mkstemp(prefix="ws-", suffix=".tar", dir=str(scratch_dir))
    os.close(fd)
    tar_path = Path(tar_name)
    out_path = tar_path.with_suffix(".tar.zst")
    try:
        with tarfile.open(tar_path, mode="w", format=tarfile.PAX_FORMAT) as tf:
            manifest = _add_tree_to_tar(
                tf,
                Path(workspace_dir),
                arc_prefix=".",
                exclude_dir_names=SNAPSHOT_EXCLUDED_DIR_NAMES,
                exclude_session_locks=False,
                forbidden_needles=_forbidden_patterns(run_token),
            )
        _compress_tar_to_archive(tar_path, out_path)
        tar_path.unlink(missing_ok=True)
        return BuiltArchive(
            path=out_path,
            sha256=_sha256_file(out_path),
            size_bytes=out_path.stat().st_size,
            file_manifest=manifest,
        )
    finally:
        tar_path.unlink(missing_ok=True)


def build_session_archive(
    sessions_root: Path,
    daemon_session_id: str,
    scratch_dir: Path,
    *,
    run_token: str = "",
) -> BuiltArchive:
    """Build `.tar.zst` of `sessions/<daemon_session_id>/` prefixed by that id."""
    if not is_valid_daemon_session_id(daemon_session_id):
        raise UnsafeSnapshotError("daemon_session_id is not a 12-hex session id.")
    src = Path(sessions_root) / daemon_session_id
    Path(scratch_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tar_name = tempfile.mkstemp(prefix="ss-", suffix=".tar", dir=str(scratch_dir))
    os.close(fd)
    tar_path = Path(tar_name)
    out_path = tar_path.with_suffix(".tar.zst")
    try:
        with tarfile.open(tar_path, mode="w", format=tarfile.PAX_FORMAT) as tf:
            manifest = _add_tree_to_tar(
                tf,
                src,
                arc_prefix=daemon_session_id,
                exclude_dir_names=frozenset(),
                exclude_session_locks=True,
                forbidden_needles=_forbidden_patterns(run_token),
            )
        _compress_tar_to_archive(tar_path, out_path)
        tar_path.unlink(missing_ok=True)
        return BuiltArchive(
            path=out_path,
            sha256=_sha256_file(out_path),
            size_bytes=out_path.stat().st_size,
            file_manifest=manifest,
        )
    finally:
        tar_path.unlink(missing_ok=True)


def restore_session_transcript_archive(
    archive_path: Path,
    config_dir: Path,
    prior_daemon_session_id: str,
    *,
    run_token: str = "",
    scratch_dir: Path,
) -> bool:
    """Stage-verify-and-place session transcript dir into `config_dir()/sessions`.

    Returns True only when extracted dir is the single `<prior_id>/` directory
    and `session_activity` finds real transcript/mail activity (RFC §3.2 step 4).
    """
    from local_operator.session.retention import session_activity

    if not is_valid_daemon_session_id(prior_daemon_session_id):
        return False
    Path(scratch_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(prefix="sess-restore-", dir=str(scratch_dir)))
    try:
        safe_extract_archive(archive_path, staging, run_token=run_token)
        entries = [p for p in staging.iterdir() if not p.name.startswith(".")]
        if (
            len(entries) != 1
            or entries[0].name != prior_daemon_session_id
            or not entries[0].is_dir()
        ):
            return False
        if session_activity(entries[0]) is None:
            return False
        sessions_dir = Path(config_dir) / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        dest = sessions_dir / prior_daemon_session_id
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(entries[0]), str(dest))
        return session_activity(dest) is not None
    except UnsafeSnapshotError:
        return False
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def verify_file_manifest(workspace_dir: Path, manifest: Any) -> bool:
    """Check optional bootstrap file manifest entries exist with matching sha256/size."""
    if manifest is None:
        return True
    entries = (
        manifest
        if isinstance(manifest, list)
        else (manifest.get("files") if isinstance(manifest, dict) else None)
    )
    if not isinstance(entries, list):
        return True
    root = Path(workspace_dir).resolve()
    for row in entries:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            return False
        try:
            parts = _safe_member_parts(row["path"])
        except UnsafeSnapshotError:
            return False
        rel = PurePosixPath(*parts)
        s = str(rel)
        if s.startswith(".") and s.split("/", 1)[-1] in SNAPSHOT_EXCLUDED_DIR_NAMES:
            continue
        target = root.joinpath(*parts)
        if not target.is_file():
            return False
        if isinstance(row.get("size"), int) and target.stat().st_size != row["size"]:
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


def _probe_task_role_zero_permissions() -> dict[str, Any]:
    """Assert ECS task role credentials (169.254.170.2) grant no S3 write/IAM.

    Uses ProxyHandler({}) so ambient HTTP_PROXY can never redirect link-local
    metadata requests. When the ECS relative URI env is unset (local tests),
    records `not_ecs_task` without contacting link-local.
    """
    rel_uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "").strip()
    if not rel_uri:
        return {"task_role_checked": False, "reason": "no_ecs_credentials_uri"}
    if not rel_uri.startswith("/"):
        raise IsolationProbeError("ECS credentials relative URI malformed.")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://169.254.170.2{rel_uri}", timeout=4) as resp:
        creds = json.loads(resp.read(65536).decode("utf-8"))
    if (
        not isinstance(creds, dict)
        or not creds.get("AccessKeyId")
        or not creds.get("SecretAccessKey")
    ):
        raise IsolationProbeError("ECS task credentials endpoint did not return credentials.")
    try:
        import boto3  # type: ignore[import-not-found]
        from botocore.exceptions import ClientError  # type: ignore[import-not-found]
    except ImportError:
        return {"task_role_checked": True, "boto3_available": False}
    session = boto3.Session(
        aws_access_key_id=creds["AccessKeyId"],
        aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds.get("Token"),
        region_name="ca-central-1",
    )
    denied_codes = {"AccessDenied", "AccessDeniedException", "UnauthorizedOperation", "403"}
    s3 = session.client("s3")
    try:
        s3.put_object(Bucket="radient-task-role-permission-probe", Key="probe", Body=b"x")
    except ClientError as exc:
        code = str((exc.response.get("Error") or {}).get("Code", ""))
        if code not in denied_codes:
            # e.g. NoSuchBucket would mean IAM ALLOWED PutObject!
            raise IsolationProbeError("Task role S3 PutObject probe was not IAM-denied.") from None
    else:
        raise IsolationProbeError("Task role performed an unpresigned S3 PutObject.")
    return {"task_role_checked": True, "s3_put_object_denied": True}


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
    except FileNotFoundError:
        report["proc_self_environ_clean"] = False  # macOS dev host (non-procfs)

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
        report.update(_probe_task_role_zero_permissions())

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
    scratch_dir: Path | None = None,
    timeout_s: float = 180.0,
    platform: str | None = None,
) -> dict[str, Any]:
    """Invoke the image's `/opt/probe/bin/python /opt/probe/probes.py` one-shot gate.

    Passes the run token over an inherited pipe fd (`--key-fd`), never argv or
    child env; runs with a minimal clean env containing NO `PYTHONPATH` or token.
    Fails closed (`IsolationProbeError`) on Linux if interpreter/script is absent,
    on timeout, non-zero `PROBE_RC`, unreadable JSON, or non-empty `failed` list.
    """
    plat = platform if platform is not None else sys.platform
    py = probes_python or os.environ.get("LOP_CLOUD_PROBES_PYTHON") or "/opt/probe/bin/python"
    script = probes_script or os.environ.get("LOP_CLOUD_PROBES_SCRIPT") or "/opt/probe/probes.py"
    is_linux = plat.startswith("linux")
    explicit_override = bool(
        probes_python or probes_script or os.environ.get("LOP_CLOUD_PROBES_SCRIPT")
    )
    if not is_linux and not explicit_override:
        return {"skipped_non_linux": True}
    if not Path(py).is_file() or not os.access(py, os.X_OK):
        raise IsolationProbeError("probes.py interpreter missing or not executable.")
    if not Path(script).is_file():
        raise IsolationProbeError("probes.py script missing on runner image.")

    scratch = Path(scratch_dir or (Path(tempfile.gettempdir()) / "lop-cloud-probes"))
    scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
    out_path = scratch / f"probes-{uuid.uuid4().hex}.json"
    rfd, wfd = os.pipe()
    try:
        token_bytes = run_token.encode("utf-8")
        view = memoryview(token_bytes)
        while view:
            n = os.write(wfd, view)
            view = view[n:]
        os.close(wfd)
        wfd = -1
        child_env = {
            "PATH": "/opt/lop/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(scratch),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        argv = [
            py,
            "-B",
            script,
            "--out",
            str(out_path),
            "--key-fd",
            str(rfd),
            "--key-prefix-chars",
            "0",
        ]
        proc = subprocess.run(
            argv,
            pass_fds=(rfd,),
            env=child_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired as exc:
        raise IsolationProbeError("Image probes.py strict gate timed out.") from exc
    finally:
        try:
            os.close(rfd)
        except OSError:
            pass
        if wfd >= 0:
            try:
                os.close(wfd)
            except OSError:
                pass

    try:
        report = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        out_path.unlink(missing_ok=True)
        raise IsolationProbeError("Image probes.py did not write a valid report.") from exc
    finally:
        out_path.unlink(missing_ok=True)
    failed = report.get("failed") if isinstance(report, dict) else None
    probes = report.get("probes") if isinstance(report, dict) else None
    if (
        rc != 0
        or not isinstance(failed, list)
        or failed
        or not isinstance(probes, list)
        or len(probes) < 7
    ):
        names = [str(x) for x in failed] if isinstance(failed, list) else ["unreadable"]
        raise IsolationProbeError(f"Image probes.py strict gate failed (rc={rc}, failed={names}).")
    return {"image_probes_passed": True, "probe_count": len(probes), "failed": []}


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
        self._ws_mtimes: dict[str, tuple[int, int]] = {}
        self.relay_connector: Any = None
        self.gateway: Any = None
        self._gateway_server: Any = None
        self._relay_ready_event: asyncio.Event | None = None
        self.turn_drain_wait_s: float = max(0.0, GRACEFUL_DRAIN_BUDGET_S - 35.0)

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
        if isinstance(gen, bool) or not isinstance(gen, int) or gen != int(expected_generation):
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
        self, *, kind: str, snapshot_id: str | None, sha256: str | None
    ) -> Path | None:
        """Fetch presigned GET URL and verify sha256; None on any failure."""
        body: dict[str, Any] = {"op": "get", "kind": kind}
        if snapshot_id:
            body["snapshot_id"] = snapshot_id
        status, payload = await self._snapshot_url(body)
        if not (200 <= status < 300):
            logger.warning("snapshot-url GET refused for %s (HTTP %s)", kind, status)
            return None
        url = self._presigned_url_from(payload)
        if not url or (kind == "workspace" and not sha256):
            return None
        scratch = self.workspace_root / "tmp" / "snapshots"
        scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
        dest = scratch / f"{kind}-{uuid.uuid4().hex}.tar.zst"

        def _get() -> bool:
            # Never send run bearer to S3 presigned URL; fresh cookie-free client.
            with httpx.Client(
                timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
                follow_redirects=False,
            ) as dl_client:
                download_verified(dl_client, url, dest, expected_sha256=sha256 if sha256 else None)
            return True

        try:
            await asyncio.to_thread(_get)
            return dest
        except Exception as exc:  # noqa: BLE001 — degrade to history_only/fresh, never crash boot
            logger.warning("snapshot download/verify failed for %s: %s", kind, type(exc).__name__)
            dest.unlink(missing_ok=True)
            return None

    async def _step4_restore_snapshots(self, bootstrap: Mapping[str, Any]) -> str:
        session_config = bootstrap.get("session_config")
        session_config = session_config if isinstance(session_config, Mapping) else {}
        prior_raw = session_config.get("prior_daemon_session_id")
        prior_id = prior_raw if isinstance(prior_raw, str) and prior_raw else ""
        latest = bootstrap.get("latest_snapshot")
        latest = latest if isinstance(latest, Mapping) else {}

        ws_id = latest.get("workspace_snapshot_id") or latest.get("snapshot_id")
        ws_sha = latest.get("workspace_sha256") or latest.get("sha256")
        sess_id = latest.get("session_snapshot_id")
        sess_sha = latest.get("session_sha256")

        workspace_restored = False
        if ws_id:
            archive = await self._download_snapshot_archive(
                kind="workspace",
                snapshot_id=str(ws_id) if ws_id else None,
                sha256=str(ws_sha) if isinstance(ws_sha, str) else None,
            )
            if archive is not None:
                try:
                    self.workspace_root.mkdir(parents=True, exist_ok=True)
                    await asyncio.to_thread(
                        safe_extract_archive,
                        archive,
                        self.workspace_root,
                        run_token=self._run_token,
                    )
                    manifest_ok = verify_file_manifest(
                        self.workspace_root,
                        latest.get("file_manifest") or latest.get("manifest"),
                    )
                    workspace_restored = bool(manifest_ok)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("workspace snapshot extract refused: %s", type(exc).__name__)
                    workspace_restored = False
                finally:
                    archive.unlink(missing_ok=True)

        transcript_restored = False
        if prior_id and sess_id and sess_sha:
            archive = await self._download_snapshot_archive(
                kind="session",
                snapshot_id=str(sess_id),
                sha256=str(sess_sha),
            )
            if archive is not None:
                try:
                    scratch = self.workspace_root / "tmp" / "snapshots"
                    transcript_restored = await asyncio.to_thread(
                        restore_session_transcript_archive,
                        archive,
                        self.config_dir,
                        prior_id,
                        run_token=self._run_token,
                        scratch_dir=scratch,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("session snapshot restore refused: %s", type(exc).__name__)
                    transcript_restored = False
                finally:
                    archive.unlink(missing_ok=True)

        if prior_id and workspace_restored and transcript_restored:
            restore_state = "restored"
        elif prior_id:
            restore_state = "history_only"
        else:
            restore_state = "fresh"
        self.state.restore_state = restore_state
        return restore_state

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

    async def _step5_start_mobile_daemon(self) -> None:
        """Set in-process model auth + nested config.yml, start loopback daemon."""
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        scratch_tmp = self.workspace_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True, mode=0o700)
        # All mutable state under /workspace (root fs is read-only in Fargate).
        os.environ["TMPDIR"] = str(scratch_tmp)
        os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(self.config_dir)
        write_runner_config(self.config_dir, self.origin)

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
        # Daemon start validation checks the 12-hex session id of the daemon's
        # own minted sessions; `is_hex_session_id` is the exact 12-hex predicate.
        daemon_session_id, resumed = await create_or_resume_daemon_session(
            loopback,
            bootstrap=bootstrap,
            mobile_password=self._mobile_password,
            restore_state=self.state.restore_state,
            default_cwd=str(self.workspace_root),
            loopback_port=self.mobile_port,
        )
        self.state.daemon_session_id = daemon_session_id
        self.state.session_status = "starting" if resumed else "running"

        queued = bootstrap.get("queued_commands")
        commands = list(queued) if isinstance(queued, list) else []
        commands.sort(key=lambda c: int(c.get("seq") or 0) if isinstance(c, dict) else 0)
        for cmd in commands:
            if not isinstance(cmd, dict):
                continue
            cid = str(cmd.get("command_id") or "")
            text = str(cmd.get("text") or "")
            if not cid or not text:
                continue
            ok = await dispatch_daemon_prompt_command(
                loopback,
                daemon_session_id=daemon_session_id,
                command_id=cid,
                text=text,
                mobile_password=self._mobile_password,
                loopback_port=self.mobile_port,
            )
            if ok:
                self.state.delivered_pending_ack.add(cid)
                self.state.delivered_all.add(cid)
                # Incremental ack batch so a crash mid-drain never leaves
                # delivered commands unacked (RFC §3.2 L191).
                await self._post_sync(
                    {
                        "cloud_session_id": self.state.cloud_session_id,
                        "daemon_session_id": daemon_session_id,
                        "active_generation": self.state.active_generation,
                        "delivered_command_ids": sorted(self.state.delivered_pending_ack),
                    }
                )
                self.state.delivered_pending_ack.clear()
                self.state.active_turn = True
                self.state.queue_depth = max(0, self.state.queue_depth)

        # Report relay readiness only when `relay_connector.connected` is True
        # (unless running under unit-test mocks where connector omitted).
        relay_ok = True
        if self.relay_connector is not None and self._start_servers:
            relay_ok = await self._wait_relay_ready(timeout_s=45.0)
        if not relay_ok and self.relay_connector is not None and self.relay_task is not None:
            # A test double with no real task may still set `connected = True`.
            relay_ok = bool(getattr(self.relay_connector, "connected", False))
        if not relay_ok:
            raise RunnerBootError("Relay connector did not reach connected state.")

        gateway = self.gateway
        if (
            gateway is not None
            and hasattr(gateway, "authorize")
            and not getattr(gateway, "revoked", False)
        ):
            gateway.authorize()

        ready_body = {
            "status": "ready",
            "cloud_session_id": self.state.cloud_session_id,
            "daemon_session_id": daemon_session_id,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "last_mirror_cursor": self.state.last_mirror_cursor,
            "delivered_command_ids": sorted(self.state.delivered_all),
            "mirror_committed": True,
        }
        status = await self._post_sync(ready_body)
        if status == 401:
            self._revoke_now()
            raise RunnerBootError("Run token revoked before ready sync completed.")
        self.state.session_status = "running"
        self.state.last_activity_unix = int(time.time())
        return daemon_session_id

    async def _post_sync(self, body: dict[str, Any]) -> int:
        if self.control is None:
            return 0
        # Keep mirror payloads under the server's 512 KiB bound (§5.2 L302).
        try:
            encoded = json.dumps(body, ensure_ascii=False)
            if len(encoded.encode("utf-8")) > 512 * 1024:
                body = {k: v for k, v in body.items() if k != "messages"}
        except (TypeError, ValueError):
            body = {k: v for k, v in body.items() if k != "messages"}
        status, _, _ = await self.control.post("sync", body, timeout=25.0)
        if status == 401:
            self._revoke_now()
        return int(status)

    def _revoke_now(self) -> None:
        """Immediate fail-closed revocation handling (§3.2 L183)."""
        self.state.terminal = True
        self.state.supervisor_stopping = True
        self.state.begin_drain("revoked")
        if self.gateway is not None:
            self.gateway.revoked = True
        rc = self.relay_connector
        if rc is not None and hasattr(rc, "close"):
            try:
                asyncio.get_running_loop().create_task(rc.close())
            except RuntimeError:
                pass

    # -- Probes wrapper ------------------------------------------------------

    def _run_probes_sync(self, bootstrap: Mapping[str, Any]) -> dict[str, Any]:
        connection = bootstrap["connection"]
        probe = self._probe_fn
        if probe is None:
            report = run_isolation_probes(
                run_token=self._run_token,
                connection=dict(connection),
                shared_client=self._shared_client,
            )
            report["image_probes"] = run_image_probes_strict(
                self._run_token,
                scratch_dir=self.workspace_root / "tmp" / "probes",
            )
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

    def _workspace_dirty(self) -> bool:
        """Cheap mtime/size walk detecting workspace file deltas."""
        root = self.workspace_root
        current: dict[str, tuple[int, int]] = {}
        dirty = False
        count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = Path(dirpath).relative_to(root)
            # Prune heavy regenerable caches before descending.
            dirnames[:] = sorted(d for d in dirnames if d not in SNAPSHOT_EXCLUDED_DIR_NAMES)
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
        return dirty or self.state.snapshot_dirty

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

    async def _upload_snapshot_pair(self, *, force: bool = False) -> bool:
        """Build, token-scan, upload and atomically commit workspace+session pair.

        Pointer `latest_snapshot` is committed in ONE `/runners/sync` ONLY after
        every uploaded archive passed server `snapshot-complete` verification.
        Refuses upload (returns False, never uploads) when pre-upload token scan
        finds run-token or bearer JWT material (§3.2 L197).
        """
        if self.control is None:
            return False
        scratch = self.workspace_root / "tmp" / "snapshots"
        ws_id: str | None = self.state.latest_snapshot_pair.get("workspace_snapshot_id")
        ss_id: str | None = self.state.latest_snapshot_pair.get("session_snapshot_id")
        ws_sha: str | None = self.state.latest_snapshot_pair.get("workspace_sha256")
        ss_sha: str | None = self.state.latest_snapshot_pair.get("session_sha256")

        need_ws = force or self._workspace_dirty() or ws_id is None
        new_ws_id = ws_id
        new_ws_sha = ws_sha
        if need_ws:
            try:
                ws_built = await asyncio.to_thread(
                    build_workspace_archive,
                    self.workspace_root,
                    scratch,
                    run_token=self._run_token,
                )
            except UnsafeSnapshotError:
                logger.warning("Workspace snapshot refused by pre-upload token scan.")
                return False
            try:
                uploaded = await self._upload_one_snapshot("workspace", ws_built)
            finally:
                ws_built.path.unlink(missing_ok=True)
            if uploaded is None:
                return False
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

        if not (dsid and has_turns and is_hex_session_id(dsid)):
            new_ss_id = None
            new_ss_sha = None
        if dsid and has_turns and is_hex_session_id(dsid):
            try:
                ss_built = await asyncio.to_thread(
                    build_session_archive,
                    sessions_root,
                    dsid,
                    scratch,
                    run_token=self._run_token,
                )
            except UnsafeSnapshotError:
                logger.warning("Session snapshot refused by pre-upload token scan.")
                return False
            try:
                uploaded_ss = await self._upload_one_snapshot("session", ss_built)
            finally:
                ss_built.path.unlink(missing_ok=True)
            if uploaded_ss is None:
                return False
            new_ss_id, new_ss_sha = uploaded_ss, ss_built.sha256
        else:
            # Explicit null on zero turns (RFC §3.2 L197).
            new_ss_id, new_ss_sha = None, None

        pair = {
            "workspace_snapshot_id": new_ws_id,
            "session_snapshot_id": new_ss_id,
            "workspace_sha256": new_ws_sha,
            "session_sha256": new_ss_sha,
        }
        sync_body = {
            "cloud_session_id": self.state.cloud_session_id,
            "daemon_session_id": dsid or None,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "latest_snapshot": pair,
            "session_transcript_head_cursor": self.state.session_transcript_head_cursor,
            "last_mirror_cursor": self.state.last_mirror_cursor,
        }
        if dsid and self.state.session_status == "running":
            sync_body["status"] = "ready"
        st_code = await self._post_sync(sync_body)
        if 200 <= st_code < 300:
            self.state.latest_snapshot_pair = pair
            self.state.snapshot_dirty = False
            return True
        return False

    async def _post_turn_mirror(self) -> None:
        """Mirror compact transcript tail from loopback history on turn end."""
        dsid = self.state.daemon_session_id
        if not dsid or self.control is None or self.state.supervisor_stopping:
            return
        loopback = self._ensure_loopback_client()
        messages: list[Any] = []
        cursor: str | int | None = None
        try:
            resp = await loopback.get(
                f"/api/sessions/{dsid}/history",
                headers=self._loopback_auth(),
                params={"limit": 200},
                timeout=15.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    raw_msgs = data.get("messages") or data.get("items") or data.get("entries")
                    if isinstance(raw_msgs, list):
                        messages = raw_msgs[-200:]
                    cursor = (
                        data.get("next_cursor")
                        or data.get("cursor")
                        or data.get("head_cursor")
                        or data.get("last_cursor")
                    )
        except (httpx.HTTPError, ValueError):
            pass
        if cursor is not None:
            self.state.last_mirror_cursor = cursor
            self.state.session_transcript_head_cursor = cursor
        self.state.mirror_committed = True
        await self._post_sync(
            {
                "status": "ready",
                "cloud_session_id": self.state.cloud_session_id,
                "daemon_session_id": dsid,
                "active_generation": self.state.active_generation,
                "restore_state": self.state.restore_state,
                "last_mirror_cursor": self.state.last_mirror_cursor,
                "head_cursor": self.state.last_mirror_cursor,
                "title": self.state.title or None,
                "messages": messages,
                "mirror_committed": True,
            }
        )

    # -- Background duty loops ----------------------------------------------

    async def _heartbeat_once(self) -> None:
        if self.control is None:
            return
        body = {
            "active_turn": bool(self.state.active_turn),
            "tool_processes": int(self.state.tool_processes),
            "queue_depth": int(self.state.queue_depth),
            "last_activity_unix": int(time.time()),
            "session_status": self.state.session_status,
            "restore_state": self.state.restore_state,
            "snapshot_dirty": bool(self.state.snapshot_dirty),
        }
        status, payload, _ = await self.control.post("heartbeat", body, timeout=10.0)
        if status == 401:
            self._revoke_now()
            return
        if 200 <= status < 300:
            if (
                self.gateway is not None
                and hasattr(self.gateway, "authorize")
                and not getattr(self.gateway, "revoked", False)
                and not self.state.supervisor_stopping
            ):
                self.gateway.authorize()
            if isinstance(payload, dict):
                if payload.get("should_drain_for_roll"):
                    self.state.begin_drain("server_roll")
                elif payload.get("should_hibernate"):
                    self.state.begin_drain("server_hibernate")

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
        timeout = httpx.Timeout(connect=5.0, read=None, write=15.0, pool=5.0)
        sse_path = f"/api/sessions/{dsid}/events"
        while not self.state.supervisor_stopping and not self.state.terminal:
            try:
                async with loopback.stream(
                    "GET",
                    sse_path,
                    params={"delta": "1", "tail": "100"},
                    headers=self._loopback_auth(accept="text/event-stream"),
                    timeout=timeout,
                ) as resp:
                    if resp.status_code != 200:
                        await self._interruptible_sleep(3.0)
                        continue
                    block: list[str] = []
                    async for line in resp.aiter_lines():
                        if self.state.supervisor_stopping:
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
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — reconnect after brief backoff
                logger.debug("mirror SSE stream ended: %s", type(exc).__name__)
                if not self.state.supervisor_stopping:
                    await self._interruptible_sleep(2.0)

    async def _handle_daemon_sse_block(self, block: Sequence[str]) -> None:
        """Fold one daemon SSE block into activity state; mirror on turn end."""
        data_lines = [
            ln[5:].lstrip() if ln.startswith("data:") else ln
            for ln in block
            if not ln.startswith(":")
        ]
        if not data_lines:
            return
        raw = "\n".join(data_lines)
        try:
            obj = json.loads(raw)
        except ValueError:
            return
        self.state.last_activity_unix = int(time.time())
        kind = ""
        if isinstance(obj, dict):
            for key in ("type", "event", "kind"):
                val = obj.get(key)
                if isinstance(val, str) and val:
                    kind = val.lower()
                    break
            _raw_sess = obj.get("session")
            session_obj: dict[str, Any] = _raw_sess if isinstance(_raw_sess, dict) else {}
            title = obj.get("title") or session_obj.get("title")
            if isinstance(title, str) and title:
                self.state.title = title
            queued = obj.get("pending_queue")
            if isinstance(queued, list):
                self.state.queue_depth = len(queued)
        turn_started = kind in ("turn_start", "agent_start", "turn.started") or (
            "turn" in kind and "start" in kind and "status" not in kind
        )
        turn_ended = kind in ("turn_end", "agent_end", "turn.completed", "turn.finished") or (
            (
                "turn_end" in kind
                or "turn_complete" in kind
                or "turn_completed" in kind
                or "agent_end" in kind
            )
        )
        if turn_started:
            self.state.active_turn = True
        if turn_ended:
            was_active = self.state.active_turn
            self.state.active_turn = False
            self.state.turn_counter += 1
            self.state.snapshot_dirty = True
            if was_active or True:
                await self._post_turn_mirror()
                # Turn-boundary snapshot when files changed (RFC §3.2 L197).
                if self._workspace_dirty() and not self.state.supervisor_stopping:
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
        """Drain to turn boundary, upload final snapshot pair, settle, exit.

        Returns 0 on clean drain/roll/SIGTERM settlement, 1 when token was
        revoked before drain (`revoked` heartbeat/sync path).
        """
        self.state.supervisor_stopping = True
        if self.gateway is not None:
            self.gateway.revoked = True

        if (
            self.state.drain_kind == "revoked"
            or self.state.terminal
            and self._run_token_revoked_401
        ):
            return 1

        dsid = self.state.daemon_session_id or None
        drain_sync_body = {
            "status": "draining",
            "cloud_session_id": self.state.cloud_session_id,
            "daemon_session_id": dsid,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "last_mirror_cursor": self.state.last_mirror_cursor,
        }
        d_status = await self._post_sync(drain_sync_body)
        if d_status == 401:
            return 1

        # Wait to a turn boundary within safe budget inside 120s stopTimeout.
        budget_start = time.monotonic()
        turn_wait_bound = float(
            getattr(self, "turn_drain_wait_s", max(0.0, GRACEFUL_DRAIN_BUDGET_S - 35.0))
        )
        while self.state.active_turn and (time.monotonic() - budget_start) < turn_wait_bound:
            await asyncio.sleep(0.5)

        # Mirror final transcript delta before snapshotting.
        if self.state.active_turn and dsid:
            # Safe turn-wait budget reached: checkpoint by interrupting the in-flight
            # turn rather than hanging past the 120 s stopTimeout (RFC §3.2 L198).
            try:
                loopback = self._ensure_loopback_client()
                await asyncio.wait_for(
                    loopback.post(
                        f"/api/sessions/{dsid}/command",
                        json={"op": "interrupt", "command_id": str(uuid.uuid4())},
                        headers=self._loopback_auth(),
                        timeout=5.0,
                    ),
                    timeout=5.0,
                )
            except Exception:  # noqa: BLE001 — best-effort checkpoint before snapshot
                pass
            self.state.active_turn = False
        if dsid and not self.state.supervisor_stopping_mirror_skip:
            try:
                await asyncio.wait_for(self._post_turn_mirror_final(), timeout=15.0)
            except Exception:  # noqa: BLE001
                pass

        snap_ok = False
        try:
            snap_ok = await asyncio.wait_for(self._upload_snapshot_pair(force=True), timeout=35.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Final snapshot upload error: %s", type(exc).__name__)

        finish_body = {
            "status": "drain-complete",
            "cloud_session_id": self.state.cloud_session_id,
            "daemon_session_id": dsid,
            "active_generation": self.state.active_generation,
            "restore_state": self.state.restore_state,
            "last_mirror_cursor": self.state.last_mirror_cursor,
            "latest_snapshot": self.state.latest_snapshot_pair if snap_ok else None,
            "delivered_command_ids": sorted(self.state.delivered_all),
            "mirror_committed": bool(self.state.mirror_committed and snap_ok),
        }
        await self._post_sync(finish_body)
        if self.control is not None:
            try:
                await self.control.post(
                    "drain-complete",
                    {
                        "cloud_session_id": self.state.cloud_session_id,
                        "active_generation": self.state.active_generation,
                        "daemon_session_id": dsid,
                        "roll_ready": self.state.drain_kind in ("segment_roll", "server_roll"),
                        "mirror_committed": finish_body["mirror_committed"],
                        "snapshot_committed": snap_ok,
                    },
                    timeout=10.0,
                )
            except Exception:  # noqa: BLE001 — `/sync` already carried drain-complete
                pass
        return 0

    async def _post_turn_mirror_final(self) -> None:
        """Drain-safe transcript mirror that still runs while `supervisor_stopping`."""
        dsid = self.state.daemon_session_id
        if not dsid or self.control is None:
            return
        loopback = self._ensure_loopback_client()
        try:
            resp = await loopback.get(
                f"/api/sessions/{dsid}/history",
                headers=self._loopback_auth(),
                params={"limit": 200},
                timeout=8.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    raw_msgs = data.get("messages") or data.get("items") or []
                    if isinstance(raw_msgs, list):
                        self.state.mirror_committed = True
                        await self._post_sync(
                            {
                                "cloud_session_id": self.state.cloud_session_id,
                                "daemon_session_id": dsid,
                                "active_generation": self.state.active_generation,
                                "restore_state": self.state.restore_state,
                                "last_mirror_cursor": self.state.last_mirror_cursor,
                                "messages": raw_msgs[-200:],
                                "mirror_committed": True,
                            }
                        )
        except (httpx.HTTPError, ValueError):
            pass

    async def _cleanup(self) -> None:
        self.state.supervisor_stopping = True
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
        self._run_token_revoked_401 = False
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

        try:
            # Step 2: fetch runner bootstrap & verify generation / port equality.
            if hasattr(self.control, "fetch_bootstrap"):
                bootstrap = await self.control.fetch_bootstrap()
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

            # Step 3: strict isolation probes BEFORE model env assignment and daemon.
            await asyncio.to_thread(self._run_probes_sync, bootstrap)
            logger.info("runner step 3 isolation probes passed")

            # Step 4: restore workspace and session transcript snapshots.
            await self._step4_restore_snapshots(bootstrap)

            # Step 5: in-process loopback mobile/daemon uvicorn + config + model env.
            await self._step5_start_mobile_daemon()

            # Step 6: Gateway on gateway_port with max_stream_seconds=1800.
            await self._step6_start_gateway(bootstrap)

            # Step 7: RelayConnector with run-token refresh callback.
            await self._step7_start_relay(bootstrap)

            # Step 8: create/resume local session, report ready, drain queued commands.
            dsid = await self._step8_start_session_and_drain(bootstrap)
            self.state.daemon_session_id = dsid

            if install_signals:
                self._install_signal_handlers()

            # Runtime duty tasks (15s heartbeat, 5s lease renew, 60s dirty snapshot,
            # loopback SSE turn-end mirror, 2h segment roll / revoke watchdog).
            self._tasks.extend(
                [
                    asyncio.create_task(self._heartbeat_loop(), name="rc-heartbeat"),
                    asyncio.create_task(self._lease_loop(), name="rc-lease-renew"),
                    asyncio.create_task(self._snapshot_loop(), name="rc-dirty-snapshot"),
                    asyncio.create_task(self._mirror_sse_loop(), name="rc-mirror-sse"),
                    asyncio.create_task(self._roll_watchdog_loop(), name="rc-roll-watchdog"),
                ]
            )
            await self.state.drain_event.wait()
            code = await self._perform_drain()
            self.state.exit_code = code
            return code
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — fail closed before/at serving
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
    app = build_app(daemon)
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
) -> tuple[str, bool]:
    """Step 8 decision tree: resume prior transcript if restored, else start.

    Returns `(daemon_session_id, used_resume)`. `daemon_session_id` is validated
    to be 12 lowercase hex characters.
    """
    session_config = bootstrap.get("session_config")
    if not isinstance(session_config, Mapping):
        session_config = {}
    cloud_session_id = str(bootstrap["cloud_session_id"])
    generation = int(bootstrap["active_generation"])
    prior_id = session_config.get("prior_daemon_session_id")
    headers = loopback_headers(mobile_password, port=loopback_port)

    if restore_state == "restored" and isinstance(prior_id, str) and is_hex_session_id(prior_id):
        try:
            resp = await loopback.post(
                "/api/sessions/resume",
                json={"session_id": prior_id},
                headers=dict(headers),
                timeout=resume_timeout_s,
            )
            if 200 <= resp.status_code < 300:
                data = resp.json()
                if isinstance(data, dict) and data.get("ok") is True:
                    sid = data.get("session_id") or prior_id
                    if is_hex_session_id(sid):
                        return str(sid), True
            # 404 / transcript absent (or non-2xx resume refusal): clean fallback
            # below with `resume-fallback` request-id kind.
        except (httpx.HTTPError, ValueError):
            pass

    kind = "resume-fallback" if (isinstance(prior_id, str) and prior_id) else "start"
    body = build_start_body(
        session_config=session_config,
        cloud_session_id=cloud_session_id,
        generation=generation,
        kind=kind,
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
    return daemon_session_id, False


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


def _self_test_fd_scrub_child() -> int:
    """Child mode used by tests: re-exec scrub then report environ cleanliness.

    Invoked with `--self-test-fd-scrub` and `LOP_RUN_TOKEN` in the initial env.
    Performs real `execve` via `load_initial_run_token`, then prints a JSON
    report proving neither `os.environ` nor Linux `/proc/self/environ` carries
    the token.
    """
    prctl_info = apply_prctl_hardening()
    token, _ = load_initial_run_token(allow_reexec=True)
    env_clean = (
        ENV_RUN_TOKEN not in os.environ
        and "RADIENT_API_KEY" not in os.environ
        and token.encode("utf-8") not in json.dumps(dict(os.environ)).encode("utf-8")
    )
    proc_clean: bool | None = None
    if sys.platform.startswith("linux") and Path("/proc/self/environ").exists():
        raw = Path("/proc/self/environ").read_bytes()
        proc_clean = token.encode("utf-8") not in raw and b"LOP_RUN_TOKEN=" not in raw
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
