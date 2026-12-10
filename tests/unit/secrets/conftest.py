"""Isolation for every secret-store test.

`AGENTS.md` is explicit that ``LOCAL_OPERATOR_CONFIG_DIR`` alone is not
isolation, and that a redirected READ path is not automatically a redirected
WRITE path — the analytics backfill wrote 612 rows into the operator's real
database from a run that looked sandboxed. This store writes to
``config_dir()/secrets``, so the fixture redirects ``HOME`` as well and the
tests below assert the store landed under ``tmp_path`` rather than trusting it.

The broker/runtime-dir sweep that used to live here now sits in
``tests/conftest.py``: the TUI registers a session at startup, so tests well
outside this directory spawn brokers too, and a fixture scoped here could not
see them (QA Q7).
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from local_operator.paths import CONFIG_DIR_ENV
from local_operator.secrets import keys as _secret_keys
from local_operator.secrets.crypto import generate_master_key
from local_operator.secrets.store import SecretStore

#: Fast scrypt work factor for unit tests under ``tests/unit/secrets/``.
#: Production ships ``SCRYPT_N = 2**15`` (~182-400 ms per wrap/unwrap); keeping
#: that cost across dozens of passphrase/broker unit tests burns tens of CPU
#: seconds without testing KDF strength. ``test_hardening.py`` carries an
#: explicit unpatched test (``_use_shipped_scrypt = True``) verifying the
#: shipped production defaults (``2**15``, ``r=8``, ``p=1``) and running one
#: real wrap/unwrap round-trip at production cost.
_TEST_SCRYPT_N = 2**10


@pytest.fixture(autouse=True)
def fast_scrypt_for_secrets_unit_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lower ``keys.SCRYPT_N`` in-process for unit tests unless opted out.

    Tests carrying ``@pytest.mark.allow_secret_broker`` spawn real ``brokerd``
    subprocesses that import unpatched production ``SCRYPT_N = 2**15``. Because
    ``SCRYPT_N`` is a module constant (not encoded in the wrapped-key header),
    wrapping a key in-process at ``2**10`` writes a blob the real daemon cannot
    unwrap; those tests must keep the shipped production work factor.
    """
    if getattr(request.function, "_use_shipped_scrypt", False):
        return
    if request.node.get_closest_marker("allow_secret_broker") is not None:
        return
    monkeypatch.setattr(_secret_keys, "SCRYPT_N", _TEST_SCRYPT_N)


@pytest.fixture
def config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private config dir; both HOME and the override point inside tmp_path."""
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))
    (tmp_path / "home").mkdir()
    return root


@contextmanager
def owned_broker_children() -> Iterator[list[subprocess.Popen[bytes]]]:
    """Reap the exact children created by the test before its roots disappear.

    Keep Popen handles, not pids reported by a socket: the broker may not have
    bound yet, and another process answering is not ours. The suite-wide sweep
    stays a backstop, not the owner of these children.
    """
    children: list[subprocess.Popen[bytes]] = []
    forced = []
    try:
        yield children
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                forced.append(child.pid)
                child.kill()
                child.wait(timeout=5)
            finally:
                if child.stdin is not None:
                    child.stdin.close()
        assert not forced, f"test-owned brokers did not stop on SIGTERM: {forced}"


@pytest.fixture
def master_key() -> bytes:
    return generate_master_key()


@pytest.fixture
def store(config_root: Path, master_key: bytes) -> SecretStore:
    """An initialised store under the isolated config dir."""
    instance = SecretStore(master_key, base=config_root)
    instance.initialize()
    assert instance.path.is_relative_to(config_root), "store escaped the sandbox"
    return instance
