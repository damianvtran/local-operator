"""Secure Enclave key-agent preservation for macOS source/snapshot generations.

Never touches the host's real ``/Library`` anchor, real generations store or real
``codesign``/Secure Enclave: ``HOME`` is redirected to ``tmp_path``, ``load_anchor``
and ``verify_bundle`` are monkeypatched, and installers run through fake runners.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Callable

import pytest

from local_operator import install_transaction as tx
from local_operator import update as update_mod
from local_operator.operator import trust
from local_operator.operator.macos.keyagent import KeyagentError


def _se_anchor_load(backend: str | None) -> trust.AnchorLoad:
    anchor = None
    if backend is not None:
        anchor = trust.OperatorAnchor(
            key_id="ab" * 16,
            spki=b"\x04" + b"\x01" * 64,
            backend=backend,
            presence=backend == "secure-enclave",
        )
    return trust.AnchorLoad(
        anchor=anchor,
        path=trust.anchor_path(),
        root_owned=anchor is not None,
        reason="test anchor" if anchor is not None else "no anchor",
        exists=anchor is not None,
    )


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LOP_INSTALL_ROOT", raising=False)
    monkeypatch.setattr(update_mod, "_fresh_publication", lambda _t, _m: None)
    monkeypatch.setattr(update_mod, "_verify_candidate_runtime", lambda _g: None)
    monkeypatch.setattr(update_mod, "_publish_team_runtime", lambda *_a, **_k: None)
    monkeypatch.setattr(update_mod, "write_stable_launchers", lambda _g: ([], []))
    monkeypatch.setattr(update_mod, "ensure_daemon_image", lambda _g: None)
    monkeypatch.setattr(update_mod, "_HOST_IS_MACOS", True)
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load(None))

    # Path-specific destination failure hook: (app_path, marker_bytes) -> raise or None
    hooks: list[Callable[[Path, bytes], None] | None] = [None]
    verified_paths: list[Path] = []

    def fake_verify_bundle(app: Path) -> str:
        app = Path(app)
        verified_paths.append(app)
        exe = app / "Contents" / "MacOS" / "lop-keyagent"
        marker = app / "Contents" / "bundle.marker"
        if not app.is_dir() or not exe.is_file():
            raise KeyagentError("absent", f"no key agent bundle at {app}")
        if not os.access(exe, os.X_OK):
            raise KeyagentError("absent", "key agent executable is not runnable")
        if not marker.is_file():
            raise KeyagentError("unverified", "bundle has no test marker")
        content = marker.read_bytes()
        hook = hooks[0]
        if hook is not None:
            hook(app, content)
        if content.startswith(b"BAD"):
            raise KeyagentError("unverified", "bad test bundle")
        return "fake verified"

    monkeypatch.setattr("local_operator.operator.macos.keyagent.verify_bundle", fake_verify_bundle)
    monkeypatch.setattr(update_mod, "_TEST_VERIFY_HOOKS", hooks, raising=False)
    monkeypatch.setattr(update_mod, "_TEST_VERIFIED_PATHS", verified_paths, raising=False)
    return tmp_path


def _hooks(home: Path) -> list[Callable[[Path, bytes], None] | None]:
    return getattr(update_mod, "_TEST_VERIFY_HOOKS")


def _site(generation: Path) -> Path:
    return (
        generation
        / "tools"
        / "local-operator"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )


def _bundle(generation: Path) -> Path:
    return _site(generation) / "local_operator" / "operator" / "macos" / "lop-keyagent.app"


def _write_bundle(
    generation: Path,
    marker: bytes,
    *,
    exe_mode: int = 0o755,
    extra_file: str | None = None,
    with_symlink: bool = False,
) -> Path:
    app = _bundle(generation)
    (app / "Contents" / "MacOS").mkdir(parents=True, exist_ok=True)
    exe = app / "Contents" / "MacOS" / "lop-keyagent"
    exe.write_bytes(b"FAKE-MACHO-BYTES-" + marker)
    os.chmod(exe, exe_mode)
    (app / "Contents" / "bundle.marker").write_bytes(marker)
    (app / "Contents" / "Info.plist").write_bytes(b"<plist>" + marker + b"</plist>")
    if extra_file:
        (app / "Contents" / extra_file).write_bytes(b"extra-" + marker)
    if with_symlink:
        os.symlink("bundle.marker", app / "Contents" / "marker-link")
    return app


def _make_generation(
    name: str,
    *,
    version: str = "0.70.6",
    marker: bytes | None = None,
    mtime_offset: float = 0.0,
    extra_file: str | None = None,
) -> Path:
    gen = update_mod.generations_dir() / name
    dist = _site(gen) / f"local_operator-{version}.dist-info"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n"
    )
    (gen / ".lop-source").write_text(f"test {version}\n")
    if marker is not None:
        _write_bundle(gen, marker, extra_file=extra_file)
    moment = time.time() + mtime_offset
    os.utime(gen, (moment, moment))
    return gen


def _fake_runner(version: str, *, include_bundle: bytes | None = None):
    def run(_argv: list[str], env: dict[str, str]) -> int:
        generation = Path(env["UV_TOOL_DIR"]).parent
        dist = _site(generation) / f"local_operator-{version}.dist-info"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n"
        )
        pkg = _site(generation) / "local_operator"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("")
        if include_bundle is not None:
            _write_bundle(generation, include_bundle)
        return 0

    return run


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, bytes]]:
    """Path -> (mode, mtime_ns, sha256-like bytes digest) for read-only proof."""
    import hashlib

    out: dict[str, tuple[int, int, bytes]] = {}
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = (stat.S_IMODE(st.st_mode), st.st_mtime_ns, os.readlink(p).encode())
        elif p.is_file():
            out[rel] = (
                stat.S_IMODE(st.st_mode),
                st.st_mtime_ns,
                hashlib.sha256(p.read_bytes()).digest(),
            )
        else:
            out[rel] = (stat.S_IMODE(st.st_mode), st.st_mtime_ns, b"dir")
    return out


def _current_resolved() -> Path:
    current = update_mod.current_generation()
    assert current is not None
    return current.resolve()


def test_carries_from_current_preserving_modes_bytes_symlinks_and_source_readonly(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load("secure-enclave"))
    donor = _make_generation("20261201T000000Z-donor", marker=b"GOOD-CURRENT")
    # Rebuild donor bundle with executable + symlink extras for byte/mode checks.
    _write_bundle(donor, b"GOOD-CURRENT", exe_mode=0o755, extra_file="codesig", with_symlink=True)
    # Lower exe mode on source copy to verify byte-preserved mode, not hardcoded 0755.
    exe_src = _bundle(donor) / "Contents" / "MacOS" / "lop-keyagent"
    os.chmod(exe_src, 0o755)
    update_mod.flip_pointer(donor)
    before = _snapshot_tree(donor / "tools")

    src_dir = home / "checkout"
    src_dir.mkdir()
    promoted = update_mod.install_into_generation(
        src_dir,
        version="0.70.7",
        commit="abc123def456",
        runner=_fake_runner("0.70.7"),
    )
    assert promoted.resolve() != donor.resolve()
    assert _current_resolved() == promoted.resolve()

    dest_app = _bundle(promoted)
    assert (dest_app / "Contents" / "bundle.marker").read_bytes() == b"GOOD-CURRENT"
    assert (dest_app / "Contents" / "MacOS" / "lop-keyagent").read_bytes() == (exe_src.read_bytes())
    assert stat.S_IMODE((dest_app / "Contents" / "MacOS" / "lop-keyagent").stat().st_mode) == 0o755
    assert (dest_app / "Contents" / "marker-link").is_symlink()
    assert (dest_app / "Contents" / "marker-link").read_bytes() == b"GOOD-CURRENT"

    # Donor generation was strictly read-only (same inodes' bytes, modes, mtimes).
    assert _snapshot_tree(donor / "tools") == before
    assert not (promoted / tx.ATTEMPT_NAME).exists()
    verified: list[Path] = getattr(update_mod, "_TEST_VERIFIED_PATHS")
    assert any(
        p.resolve() == dest_app.resolve() for p in verified
    ), "verify_bundle must run on the DESTINATION candidate bundle"


def test_candidate_already_carrying_verified_bundle_is_kept(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load("secure-enclave"))
    donor = _make_generation("20261201T000000Z-donor", marker=b"GOOD-DONOR")
    update_mod.flip_pointer(donor)
    promoted = update_mod.install_into_generation(
        home / "src",
        version="0.70.7",
        runner=_fake_runner("0.70.7", include_bundle=b"GOOD-CANDIDATE"),
    )
    assert (_bundle(promoted) / "Contents" / "bundle.marker").read_bytes() == b"GOOD-CANDIDATE"


def test_carryover_tries_next_source_after_failed_destination_verify_and_cleans_partial(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load("secure-enclave"))
    # Newer mtimes on older name would confuse priority if name-sorted only; make
    # current the failing donor so current-first priority is exercised too.
    good = _make_generation("20261201T000000Z-good", marker=b"GOOD-NEXT", mtime_offset=-500.0)
    bad = _make_generation(
        "20261202T000000Z-bad",
        marker=b"HOOK-FAIL",
        extra_file="stale-from-bad",
        mtime_offset=-100.0,
    )
    update_mod.flip_pointer(bad)

    bad_bundle_resolved = _bundle(bad).resolve()

    def dest_hook(app: Path, content: bytes) -> None:
        # Source pre-verify on bad donor passes; DESTINATION verify on candidate fails.
        if app.resolve() != bad_bundle_resolved and content == b"HOOK-FAIL":
            raise KeyagentError("unverified", "simulated destination signature failure")

    hooks: list[Callable[[Path, bytes], None] | None] = getattr(update_mod, "_TEST_VERIFY_HOOKS")
    hooks[0] = dest_hook

    promoted = update_mod.install_into_generation(
        home / "src",
        version="0.70.7",
        runner=_fake_runner("0.70.7"),
    )
    dest_app = _bundle(promoted)
    assert (dest_app / "Contents" / "bundle.marker").read_bytes() == b"GOOD-NEXT"
    assert not (
        dest_app / "Contents" / "stale-from-bad"
    ).exists(), "partial copy from failed donor must be removed before next donor"
    assert good.resolve() != promoted.resolve()


def test_carryover_skips_symlink_attempt_and_partial_trees(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load("secure-enclave"))
    # Outside directory with a valid bundle, symlinked into generations/.
    outside = _write_bundle(home / "outside-gen", b"GOOD-OUTSIDE")
    gdir = update_mod.generations_dir()
    gdir.mkdir(parents=True, exist_ok=True)
    os.symlink(home / "outside-gen", gdir / "20261209T000000Z-link")

    attempt_gen = gdir / "20261208T000000Z-attempt"
    _write_bundle(attempt_gen, b"GOOD-ATTEMPT")
    (attempt_gen / tx.ATTEMPT_NAME).write_text("{}")

    partial_dir = gdir / "20261207T000000Z.partial"
    _write_bundle(partial_dir, b"GOOD-PARTIAL")

    dot_attempt_dir = gdir / "20261206T000000Z.attempt"
    _write_bundle(dot_attempt_dir, b"GOOD-DOTATTEMPT")

    prev = _make_generation("20261201T000000Z-prev", marker=None)
    update_mod.flip_pointer(prev)

    with pytest.raises(update_mod.UpdateError, match="Secure Enclave"):
        update_mod.install_into_generation(
            home / "src", version="0.70.7", runner=_fake_runner("0.70.7")
        )
    # None of the skipped bundles was copied anywhere into current's tree.
    assert not _bundle(prev).exists()
    assert (outside / "Contents" / "bundle.marker").read_bytes() == b"GOOD-OUTSIDE"


def test_secure_enclave_host_refuses_without_bundle_leaves_pointer_and_no_leak(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load("secure-enclave"))
    prev = _make_generation("20261201T000000Z-prev", marker=None)
    update_mod.flip_pointer(prev)
    before_ops = (
        set((update_mod.stable_root() / ".update-operations").glob("*.json"))
        if (update_mod.stable_root() / ".update-operations").exists()
        else set()
    )

    with pytest.raises(update_mod.UpdateError) as caught:
        update_mod.install_into_generation(
            home / "src",
            version="0.70.7",
            commit="deadbeefcafe",
            runner=_fake_runner("0.70.7"),
        )
    text = str(caught.value)
    assert "Secure Enclave" in text and "lop-keyagent.app" in text
    assert "lop update" in text and "--backend file-only" in text

    # Prior current pointer unchanged.
    assert _current_resolved() == prev.resolve()
    # No leftover generation directories, no attempt records.
    gens = sorted(p.name for p in update_mod.generations_dir().iterdir())
    assert gens == [prev.name], gens
    assert not list(update_mod.generations_dir().rglob(tx.ATTEMPT_NAME))
    # New durable operation records are finalized as 'failed', never leaked 'prepared'.
    ops_dir = update_mod.stable_root() / ".update-operations"
    new_ops = [p for p in ops_dir.glob("*.json") if p not in before_ops]
    assert new_ops, "install_into_generation must have recorded an operation"
    for p in new_ops:
        row = json.loads(p.read_text())
        assert row["phase"] == "failed", row


@pytest.mark.parametrize(
    ("is_mac", "anchor_backend"),
    [(True, "file-only"), (True, None), (False, "secure-enclave")],
)
def test_source_install_without_bundle_unchanged_when_not_secure_enclave_host(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_mac: bool,
    anchor_backend: str | None,
) -> None:
    monkeypatch.setattr(update_mod, "_HOST_IS_MACOS", is_mac)
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load(anchor_backend))
    promoted = update_mod.install_into_generation(
        home / "src", version="0.70.7", runner=_fake_runner("0.70.7")
    )
    assert _current_resolved() == promoted.resolve()
    assert not _bundle(promoted).exists()


def test_verify_signed_candidate_source_bundle_and_promotion_belt_and_braces(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cand = _make_generation("20261205T000000Z-cand", version="0.70.7", marker=b"GOOD-SRC")
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load(None))
    update_mod._verify_signed_candidate(cand, "source")

    # Broken bundle present -> refused even on a non-secure-enclave host.
    (_bundle(cand) / "Contents" / "bundle.marker").write_bytes(b"BAD-SRC")
    with pytest.raises(update_mod.UpdateError, match="key agent verification failed"):
        update_mod._verify_signed_candidate(cand, "source")

    # Missing bundle directory on secure-enclave host refused by _verify_signed_candidate
    # AND belt-and-braces inside _promotion_transaction for direct callers.
    import shutil

    shutil.rmtree(_bundle(cand))
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: _se_anchor_load("secure-enclave"))
    with pytest.raises(update_mod.UpdateError, match="Secure Enclave"):
        update_mod._verify_signed_candidate(cand, "source")
    with pytest.raises(update_mod.UpdateError, match="Secure Enclave"):
        with update_mod._promotion_transaction(cand, "0.70.7", "source", None):
            pytest.fail("must not reach promotion body without key agent")

    # With a verified bundle in place, _promotion_transaction admits the candidate.
    _write_bundle(cand, b"GOOD-RESTORED")
    with update_mod._promotion_transaction(cand, "0.70.7", "source", None):
        pass
