"""The generation layout: one tree per build, and a pointer resolved at exec.

This is Phase 1 of the fix for 2026-09-15, when ``uv tool install --force``
recreated ``~/.local/share/uv/tools/local-operator`` in place while ~24 live
runtimes imported from it: 36 sessions died with no exit record and 113 crash
reports named the planted libpython dylib. The layout, its retention policy and
the atomic flip are all here in ``local_operator.update``; what these tests pin
is the set of properties the incident turned on, each of them a property a
future edit could quietly remove:

* the flip is atomic and never leaves ``current`` dangling;
* an install lands in its OWN generation (the per-generation uv environment is
  the mechanism, so the argv alone is not enough to assert);
* pruning cannot delete the tree the pointer names or one a live record names;
* the disk read follows the POINTER while the boot read stays this process's
  own tree — the distinction the whole design rests on;
* a spawn resolves the pointer's interpreter concretely, and falls back to
  ``sys.executable`` when there is no pointer to resolve.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import atomic_files
from local_operator import update as update_mod

# ``_real`` is the non-raising realpath the layout itself compares with; these
# tests must compare the two spellings of one path the same way it does.
from local_operator.update import BuildStamp, UpdateError, _real

NEW = BuildStamp(version="0.52.0", source_ref="bbbbbbb2222")
OLD = BuildStamp(version="0.51.9", source_ref="aaaaaaa1111")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated ``$HOME``, which is what relocates the whole layout.

    ``stable_root()`` derives from ``Path.home()`` at every call precisely so
    this works: a module-level absolute path would write into the operator's
    real home from inside a test, and these tests build and delete installs.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LOP_INSTALL_ROOT", raising=False)
    # These legacy layout fixtures synthesize dist-info, not published signed
    # wheels. Keep publication/signing explicit test seams; the positive and
    # negative mutation-evidence contract lives in test_install_transaction.
    monkeypatch.setattr(update_mod, "_fresh_publication", lambda _target, _mode: None)
    monkeypatch.setattr(update_mod, "_verify_signed_candidate", lambda _generation, _mode: None)
    monkeypatch.setattr(update_mod, "_verify_candidate_runtime", lambda _generation: None)
    monkeypatch.setattr(
        update_mod,
        "_verify_in_place_install",
        lambda root: type("R", (), {"ok": True, "dependency_issues": (), "runtime_error": ""})(),
    )
    return tmp_path


class FakeUv:
    """Stand in for ``uv tool install``, and record what it was asked to do.

    It builds the layout uv really builds — the venv, the console-script shims,
    the distribution metadata with its console-script entry points, and the
    interpreter — because several properties under test are about what the
    NEXT reader finds there (the launchers, the shim's fallback, the version
    ``disk_build`` reports) rather than about uv itself.
    """

    def __init__(self, version: str = "0.52.0", exit_code: int = 0) -> None:
        self.version = version
        self.exit_code = exit_code
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, argv: list[str], env: dict[str, str]) -> int:
        self.calls.append((argv, env))
        if self.exit_code == 0:
            _build_tree(
                Path(env["UV_TOOL_DIR"]) / "local-operator",
                Path(env["UV_TOOL_BIN_DIR"]),
                self.version,
            )
        return self.exit_code


def _build_tree(venv: Path, bin_dir: Path, version: str) -> None:
    """The files uv would leave for one generation, including its scripts.

    The console scripts are the shape ``uv tool install`` really writes — an
    ABSOLUTE shebang naming the venv they were installed into, plus a Python body
    — and they print the ``sys.prefix`` they ended up on. That is what makes them
    exec-able evidence: running one through the launcher chain reports which
    INTERPRETER actually answered, which is the only way the migration's
    shebang rebinding (:func:`local_operator.update._rebind_scripts`) can be
    asserted at all (review round 1, R-1/R-5: a fixture whose scripts said
    ``#!/bin/sh`` could not represent a migrated tree, so the test that should
    have caught the blocker passed for a tree that could not exhibit it).
    """
    # The site-packages directory name is derived from THIS interpreter rather
    # than hardcoded: a child started from the generation looks for
    # ``lib/python<major>.<minor>/site-packages`` under its own prefix, so a
    # hardcoded 3.12 made this file red on any other venv while CI (3.12) stayed
    # green — a false negative for whoever ran it locally (QA round 2, Q2).
    version_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for directory in (venv / "bin", venv / "lib" / version_dir / "site-packages", bin_dir):
        directory.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text("home = /nonexistent\n", encoding="utf-8")
    interpreter = venv / "bin" / "python3"
    if not interpreter.exists():
        # A symlink to the test process's own interpreter, so the scripts below
        # can actually run: ``pyvenv.cfg`` beside it is what makes the child
        # report THIS venv as its prefix.
        os.symlink(sys.executable, interpreter)
    for name in ("lop", "local-operator"):
        script = venv / "bin" / name
        script.write_text(
            f"#!{interpreter}\n" "import sys\n" "print('PREFIX', sys.prefix)\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        os.symlink(script, bin_dir / name)
    dist = venv / "lib" / version_dir / "site-packages" / f"local_operator-{version}.dist-info"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n", encoding="utf-8"
    )
    entry_points = "[console_scripts]\n" + "".join(
        f"{name} = local_operator.cli:main\n" for name in ("lop", "local-operator")
    )
    (dist / "entry_points.txt").write_text(entry_points, encoding="utf-8")


def _skip_as_root() -> None:
    """Skip a file-mode test when this process ignores file modes."""
    if getattr(os, "geteuid", lambda: 1)() == 0:  # pragma: no cover — root ignores modes
        pytest.skip("file modes do not bind this process")


def _clear_inside_generation(target: Path, generation: Path) -> None:
    """Remove a directory ONLY if it is a real directory inside ``generation``.

    WHY A GUARD IN A TEST HELPER (review round 3, R3-4). ``_real_generation``
    below deletes the copied tree's ``site-packages`` so it can be replaced by a
    link, and on 2026-09-16 the fixture was momentarily changed so that
    ``install_root`` was a symlink at this checkout: the glob then resolved
    THROUGH it and the delete took this worktree's own
    ``.venv/lib/python3.12/site-packages`` with it. A venv had to be rebuilt. The
    containment check and the symlink refusal turn that shape into a loud failure
    instead of a lost environment.

    The removal lives in here rather than at the call site so a future edit cannot
    check and then delete a different path.
    """
    if target.is_symlink():
        raise AssertionError(f"refusing to remove the symlink {target}")
    if not target.is_dir():
        raise AssertionError(f"refusing to remove {target}: not a directory")
    if not target.resolve().is_relative_to(generation.resolve()):
        raise AssertionError(f"refusing to remove {target}: outside {generation}")
    shutil.rmtree(target)


#: What the child prints: the same call a runtime makes to stamp
#: ``SessionRecord.install_root``. Run in a child rather than imported here
#: because the value under test is what a RUNNING process reports.
_REPORT_INSTALL_ROOT = (
    "from local_operator.update import process_install_root as reported; print(reported())"
)


def _real_generation(name: str, version: str = "0.55.10") -> Path:
    """A generation whose venv directory is REAL, as a real install's is.

    ``_build_tree`` writes the tree uv would leave — which includes a real
    ``pyvenv.cfg`` and ``bin/python3`` — and its ``site-packages`` is then
    replaced by a symlink to this checkout's, so a child launched from here
    imports this distribution and its dependencies the way a real one does. The
    VENV DIRECTORY itself is what must stay real: ``process_install_root()``
    resolves symlinks, and a generation reached through one reports the tree it
    points at instead of itself (review round 2, R2-1).
    """
    generation = update_mod.generations_dir() / name
    install_root = generation / "tools" / "local-operator"
    _build_tree(install_root, generation / "bin", version)
    site_packages = next(install_root.glob("lib/python*/site-packages"))
    # ``install_root`` must NOT be a symlink: the glob above would follow it out
    # of the generation, and the removal below would delete this checkout's venv
    # instead (see ``_remove_inside_generation`` — it happened, 2026-09-16).
    _clear_inside_generation(site_packages, install_root)
    os.symlink(next(Path(sys.prefix).glob("lib/python*/site-packages")), site_packages)
    return install_root


def _reported_root(interpreter: Path, cwd: Path) -> Path:
    """``process_install_root()`` exactly as a child of ``interpreter`` reports it.

    ``__PYVENV_LAUNCHER__`` is stripped unconditionally rather than checked for:
    it is exported down the process tree by the launcher on macOS, and an
    inherited value makes the child report the LAUNCHER's prefix instead of its
    own — observed first-hand while measuring a real ``lop`` session's children,
    not read out of a doc (review round 3, R3-5: an earlier version of this
    comment cited a section that does not discuss the variable, so the claim is
    recorded here where the strip is). ``cwd`` is the temp directory the caller
    owns, so neither child can satisfy the import by accident through
    ``sys.path[0]`` pointing at the checkout.
    """
    env = {key: value for key, value in os.environ.items() if key != "__PYVENV_LAUNCHER__"}
    done = subprocess.run(  # noqa: S603 — fixed argv, no shell
        [str(interpreter), "-c", _REPORT_INSTALL_ROOT],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
        cwd=cwd,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return Path(done.stdout.strip())


class TestTheRecordedInstallRoot:
    """``install_root`` is evidence only when the generation it names is real.

    The e2e busy-runtime cell asserts its premise from ``SessionRecord.install_root``
    — the child's own ``sys.prefix`` — because that is the one reading a
    mis-launched child cannot fake. It can only fail for that, though, if the two
    launch paths report DIFFERENT roots, which is the property this test measures
    directly and cheaply: two short-lived interpreters, no TUI, no daemon.
    """

    def test_a_real_generation_reports_itself_where_the_checkout_does_not(
        self, home: Path, tmp_path: Path
    ) -> None:
        install_root = _real_generation("20260101T000000Z-old")
        from_generation = _reported_root(install_root / "bin" / "python3", tmp_path)
        from_checkout = _reported_root(Path(sys.executable), tmp_path)
        assert from_generation == install_root.resolve(), from_generation
        assert from_checkout == Path(sys.prefix).resolve(), from_checkout
        assert from_generation != from_checkout, (
            "a generation whose venv is a symlink into the checkout resolves to the "
            "same tree whichever interpreter started the child, so the e2e premise "
            "assertion would pass for a mis-launched child (R2-1)"
        )


def _install(version: str = "0.52.0", commit: str = "", ref: str = "") -> Path:
    """One generation, built by the fake uv, with the pointer flipped onto it."""
    return update_mod.install_into_generation(
        runner=FakeUv(version=version),
        version=version,
        commit=commit,
        ref=ref,
        origin=update_mod.SNAPSHOT_SOURCE_TOKEN if commit else update_mod.PYPI_SOURCE_TOKEN,
    )


# -- the flip ------------------------------------------------------------------


class TestTheFlip:
    def test_a_flip_creates_the_pointer_and_names_the_generation(self, home: Path) -> None:
        generation = _install("0.52.0")
        assert update_mod.pointer_path().is_symlink()
        assert update_mod.current_generation() == generation.resolve()
        assert (
            update_mod.current_install_root() == (generation / "tools" / "local-operator").resolve()
        )

    def test_the_spawn_path_never_names_the_mutable_pointer(self, home: Path) -> None:
        """A child handed ``<pointer>/bin/python3`` imports through ``current``.

        That is the original failure wearing a new hat: CPython resolves a venv
        from the directory of the path it was invoked by, so launching the
        pointer gives a process whose ``sys.path`` a later flip redirects. The
        interpreter this layout offers is built from the RESOLVED pointer, and
        this pins it.
        """
        _install("0.52.0")
        interpreter = update_mod.current_interpreter()
        assert interpreter is not None
        assert "current" not in str(interpreter)
        assert interpreter.parent.parent == update_mod.current_install_root()

    def test_a_flip_replaces_an_existing_pointer(self, home: Path) -> None:
        first = _install("0.51.9")
        second = _install("0.52.0")
        assert first != second
        assert update_mod.current_generation() == second.resolve()

    def test_a_flip_refuses_a_generation_that_is_not_there(self, home: Path) -> None:
        """The one state every reader of this layout must never observe."""
        update_mod.generations_dir().mkdir(parents=True)
        with pytest.raises(UpdateError, match="missing generation"):
            update_mod.flip_pointer(update_mod.generations_dir() / "nope")

    def test_the_pointer_still_names_the_old_generation_until_the_rename(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """THE ATOMICITY CLAIM, deterministically: a rename, never an unlink.

        Observed at the last instant before the swap — the moment a concurrent
        reader would be looking. A ``current`` written as unlink-then-create is
        absent at exactly this point, which is the failure a ``lop`` exec would
        report as "No such file or directory"; a staging symlink plus
        ``os.replace`` (``atomic_files.atomic_symlink``) leaves the old
        generation named until the replacement lands.
        """
        first = _install("0.51.9")
        second = _install("0.52.0")
        observed: list[Path | None] = []
        real_replace = os.replace

        def _observe(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            if str(dst) == str(update_mod.pointer_path()):
                observed.append(update_mod.current_generation())
            real_replace(src, dst)

        monkeypatch.setattr(os, "replace", _observe)
        update_mod.flip_pointer(first)
        assert observed == [second]
        assert update_mod.current_generation() == first

    def test_a_racing_reader_never_lands_on_a_generation_that_is_not_there(
        self, home: Path
    ) -> None:
        """Under continuous flipping, every read is a REAL generation or a
        TRANSIENT hiccup — never a pointer that names nothing.

        The distinction is the guarantee. ``os.rename`` makes the pointer always
        name a live generation, so a read that fails (macOS raises EINVAL on
        both ``readlink`` and ``realpath`` when the link is replaced underneath
        it — measured by this test) must be followed by a successful one; a
        pointer left dangling by an unlink-then-create would fail the retry
        immediately, and it is that retry, not the first read, that decides.
        """
        generations = [_install(f"0.52.{index}") for index in range(4)]
        known = {_real(path) for path in generations}
        pointer = update_mod.pointer_path()
        staged_path = pointer.with_name("current.staged")
        failures: list[str] = []
        flips = 0
        stop = threading.Event()

        def _flip() -> None:
            """The SAME shape ``flip_pointer`` uses: stage a sibling, rename."""
            nonlocal flips
            index = 0
            while not stop.is_set():
                try:
                    staged_path.unlink(missing_ok=True)
                    os.symlink(generations[index % len(generations)], staged_path)
                    os.rename(staged_path, pointer)
                except OSError as exc:  # pragma: no cover — only on a broken flip
                    failures.append(f"flip: {exc}")
                    return
                index += 1
                flips += 1

        reader = threading.Thread(target=_flip, daemon=True)
        reader.start()
        seen = 0
        hiccups = 0
        try:
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                try:
                    target = update_mod.current_generation()
                except OSError:
                    hiccups += 1
                    continue
                if target is None:
                    hiccups += 1
                    if update_mod.current_generation() is None:
                        failures.append("read: the pointer names nothing, twice")
                        break
                    continue
                if _real(target) not in known:  # pragma: no cover — a third generation
                    failures.append(f"read: {target} is not one of the four")
                    break
                seen += 1
        finally:
            stop.set()
            reader.join(timeout=5)
            update_mod.flip_pointer(generations[0])
        # CONCURRENCY, not throughput: the counts only have to show that both
        # sides really ran against each other (the reader is GIL-bound by the
        # flipping thread, so a per-second rate here would be measuring the
        # host rather than the flip).
        assert flips > 5, f"the flipper never got going ({flips})"
        assert seen > 5, f"the reader never got a turn ({seen})"
        assert failures == []

    def test_the_flip_stages_beside_the_pointer(self, home: Path) -> None:
        """A staging name in another directory could cross a filesystem.

        ``os.rename`` is only atomic within one, so the temp symlink has to be a
        SIBLING of ``current`` — a property worth pinning because a "tidier"
        temp dir is an easy edit with no visible symptom until a host has the
        layout on two mounts.
        """
        generation = _install("0.52.0")
        staged: list[Path] = []
        real_symlink = os.symlink

        def _record(
            target: str | os.PathLike[str],
            link: str | os.PathLike[str],
            **kwargs: object,
        ) -> None:
            # ``**kwargs`` and not a two-argument signature: the pointer's target
            # is a DIRECTORY, so the call carries ``target_is_directory=True``
            # (a no-op on POSIX, the link's type on Windows) and a recorder that
            # could not see it would fail the flip it is observing.
            staged.append(Path(str(link)))
            real_symlink(target, link, **kwargs)  # type: ignore[arg-type]

        original = update_mod.os.symlink
        update_mod.os.symlink = _record  # type: ignore[assignment]
        try:
            update_mod.flip_pointer(generation)
        finally:
            update_mod.os.symlink = original  # type: ignore[assignment]
        assert staged, "no staged symlink was written"
        assert all(path.parent == update_mod.pointer_path().parent for path in staged)


# -- the install ---------------------------------------------------------------


class TestInstallIntoGeneration:
    def test_the_environment_aims_uv_at_one_generation(self, home: Path) -> None:
        """``UV_TOOL_DIR``/``UV_TOOL_BIN_DIR`` are the mechanism, not decoration.

        Without them uv installs into the shared default tool dir and rewrites
        the tree the running fleet imports from — the incident this layout
        exists to end. They are per-generation and absolute.

        The argv is asserted here too, and it carries the version PIN and
        ``--refresh-package`` (2026-09-26): ``lop update`` fetches the version
        fresh, while an unpinned uv resolves "latest" from its cached copy of
        the simple index — up to ten minutes of cache lifetime in which the two
        reads can disagree, which is how a 0.63.3 update built a 0.63.2 tree.
        The pin makes the installer resolve EXACTLY the checked version (the
        other end — a tree that still disagrees — is
        ``test_a_tree_that_reports_another_version_is_refused_before_the_flip``),
        and the refresh forces that read against the live index.
        """
        fake = FakeUv(version="0.52.0")
        generation = update_mod.install_into_generation(runner=fake, version="0.52.0")
        assert len(fake.calls) == 1
        argv, env = fake.calls[0]
        assert argv == [
            "uv",
            "tool",
            "install",
            "--force",
            "--refresh-package",
            "local-operator",
            "local-operator==0.52.0",
        ]
        assert env["UV_TOOL_DIR"] == str(generation / "tools")
        assert env["UV_TOOL_BIN_DIR"] == str(generation / "bin")
        # The real ~/.local/bin must never be uv's target: its entries are this
        # layout's stable launchers.
        assert env["UV_TOOL_BIN_DIR"] != str(Path.home() / ".local" / "bin")

    def test_a_generation_is_built_with_its_bytecode(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """uv ships no ``.pyc`` unless asked, and then every session started on a
        fresh build compiles the import graph itself, slower and larger. An
        operator's own value still wins.

        The desktop app's ``PYTHONPYCACHEPREFIX`` must not reach the installer:
        uv honours it, and would put every ``.pyc`` in the app's cache and none in
        the build."""
        monkeypatch.delenv("UV_COMPILE_BYTECODE", raising=False)
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(home / "app-bytecode-cache"))
        fake = FakeUv(version="0.52.0")
        update_mod.install_into_generation(runner=fake, version="0.52.0")
        env = fake.calls[0][1]
        assert env["UV_COMPILE_BYTECODE"] == "1"
        assert "PYTHONPYCACHEPREFIX" not in env

        monkeypatch.setenv("UV_COMPILE_BYTECODE", "0")
        env = update_mod._generation_env(update_mod.generations_dir() / "g1")
        assert env["UV_COMPILE_BYTECODE"] == "0"

    def test_a_snapshot_source_rides_as_from(self, home: Path) -> None:
        """A source install resolves the tree it was HANDED, so the PyPI
        defences must not ride along: ``--refresh-package`` names a PyPI
        distribution and an ``==`` pin names a PyPI version, neither of which is
        a question a local directory answers. The exact argv is the assertion,
        so their absence is what a future edit fails on.
        """
        fake = FakeUv(version="0.52.0")
        update_mod.install_into_generation(
            "/tmp/some-tree", runner=fake, version="0.52.0", commit="a" * 40, ref="main"
        )
        argv, _env = fake.calls[0]
        assert argv == [
            "uv",
            "tool",
            "install",
            "--force",
            "--from",
            "/tmp/some-tree",
            "local-operator",
        ]

    def test_a_tree_that_reports_another_version_is_refused_before_the_flip(
        self, home: Path
    ) -> None:
        """THE 2026-09-26 INCIDENT AS A GUARD: a stale resolution must not go current.

        On that date ``lop update`` fetched PyPI fresh, announced 0.63.3, and
        the unpinned installer resolved 0.63.2 out of uv's cached index
        metadata; the run ended exit 0 with ``current`` flipped onto a 0.63.2
        tree whose marker claimed ``pypi 0.63.3``. The tree's own dist-info is
        where the two claims meet, so the install verifies it BEFORE the marker
        and the flip: a tree that disagrees is refused and removed instead.
        """
        stale = FakeUv(version="0.63.2")
        with pytest.raises(UpdateError) as refused:
            update_mod.install_into_generation(runner=stale, version="0.63.3")
        message = str(refused.value)
        assert "0.63.2" in message and "0.63.3" in message, message
        assert "nothing was made current" in message, message
        assert update_mod.current_generation() is None, "nothing was made current"
        assert not update_mod.pointer_path().is_symlink()
        assert list(update_mod.generations_dir().iterdir()) == [], "the refused tree is gone"

    def test_a_matching_tree_flips_and_records_the_pypi_marker(self, home: Path) -> None:
        """The success side of the same guard: agreement flips, and the marker
        names the verified version — ``pypi 0.63.3``, the exact pair the
        incident run printed while its tree carried 0.63.2."""
        generation = update_mod.install_into_generation(
            runner=FakeUv(version="0.63.3"), version="0.63.3"
        )
        marker = generation / "tools" / "local-operator" / ".lop-source"
        assert marker.read_text(encoding="utf-8") == "pypi 0.63.3\n"
        assert update_mod.current_generation() == generation.resolve()

    def test_the_marker_is_written_before_the_pointer_moves(self, home: Path) -> None:
        language = _install("0.52.0", commit="c" * 40, ref="main")
        marker = language / "tools" / "local-operator" / ".lop-source"
        assert marker.read_text(encoding="utf-8") == f"{'c' * 40} main\n"
        assert update_mod.current_generation() == language.resolve()

    def test_a_deliberate_downgrade_composes_into_the_marker_note(self, home: Path) -> None:
        """The audit trail the override promises: the note rides in ``.lop-source``.

        A rollback must stay legible after the fact — that is what distinguishes
        it from the silent downgrade ``classify_snapshot_downgrade`` refuses —
        and the annotation slot composes: when the route also fell back (a
        source build for an unreleased ref), its reason stays first and the
        downgrade token follows, so neither fact is lost.
        """
        generation = update_mod.install_into_generation(
            runner=FakeUv(version="0.63.2"),
            version="0.63.2",
            commit="d" * 40,
            ref="v0.63.2",
            origin=update_mod.SNAPSHOT_SOURCE_TOKEN,
            note="unreleased-ref downgrade-allowed",
        )
        marker = generation / "tools" / "local-operator" / ".lop-source"
        assert (
            marker.read_text(encoding="utf-8")
            == f"{'d' * 40} v0.63.2 unreleased-ref downgrade-allowed\n"
        )
        # The wheel shape records the same token after ``pypi <version>``, which
        # is the shape the incident's downgrade would have carried.
        pypi = update_mod.install_into_generation(
            runner=FakeUv(version="0.63.1"), version="0.63.1", note="downgrade-allowed"
        )
        marker = pypi / "tools" / "local-operator" / ".lop-source"
        assert marker.read_text(encoding="utf-8") == "pypi 0.63.1 downgrade-allowed\n"

    def test_a_failed_install_leaves_nothing_behind_and_no_flip(self, home: Path) -> None:
        good = _install("0.51.9")
        with pytest.raises(UpdateError, match="exited 9"):
            update_mod.install_into_generation(runner=FakeUv(exit_code=9), version="0.52.0")
        assert update_mod.current_generation() == good.resolve()
        assert sorted(path.name for path in update_mod.generations_dir().iterdir()) == [good.name]

    def test_a_raising_runner_is_reported_as_an_install_failure(self, home: Path) -> None:
        def _explode(_argv: list[str], _env: dict[str, str]) -> int:
            raise OSError("uv is not on PATH")

        with pytest.raises(UpdateError):
            update_mod.install_into_generation(runner=_explode, version="0.52.0")
        assert list(update_mod.generations_dir().iterdir()) == []

    def test_a_read_only_bin_fails_the_migration_and_takes_the_copy_with_it(
        self, home: Path, tmp_path: Path
    ) -> None:
        """R2-4 (R3-1): the refusal, reached by the shape that actually reaches it.

        The migration's one promise is that the copy runs from the copy: a copy
        whose console scripts could not be re-pointed must not flip the pointer and
        print success, because the operator would then be running the legacy venv
        through a "successful" migration — R-1's symptom with a success message.

        THE READ-ONLY THING IS THE ``bin`` DIRECTORY, not the script. A ``chmod
        000`` on the legacy script never arrives here: ``copytree`` opens the
        source for reading, so the same permission stops the COPY and the test
        passes on a different refusal that merely shares the word "lop" (review
        round 3, R3-1 — measured, and it passed with this refusal disabled).
        ``copytree`` writes the files before ``copystat`` tightens the copy's
        directory mode, so a 0555 source directory copies fine and the REBINDING
        write is what fails, which is the branch this covers.

        Both halves of the promise are asserted, because both were wrong in the
        last round: the refusal names the scripts, and the copy is REAL gone —
        ``shutil.rmtree`` cannot empty a 0555 directory, so the second assertion
        fails without ``_remove_tree``'s chmod-and-retry (review round 3, R3-2).
        """
        _skip_as_root()
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        os.chmod(legacy / "bin", 0o555)
        try:
            with pytest.raises(UpdateError) as refused:
                update_mod.clone_into_generation(legacy)
        finally:
            # So pytest's own cleanup of ``tmp_path`` is not fighting the mode.
            os.chmod(legacy / "bin", 0o755)
        assert "could not re-point" in str(refused.value), refused.value
        assert "lop" in str(refused.value), refused.value
        assert not update_mod.pointer_path().is_symlink(), "the pointer must not move"
        assert not list(
            update_mod.generations_dir().glob("*")
        ), "the refused copy must be gone, not left on disk"

    def test_remove_tree_retries_the_symlinks_a_bin_holds(self, tmp_path: Path) -> None:
        """R5-1: the retry's motivating shape is a venv's ``bin/``, links and all.

        A read-only ``bin`` holding a symlink is the shape the retry exists for —
        that is where a venv keeps its interpreter — and gating the retry on the
        TARGET being a symlink (rather than on the reported callable) dropped it:
        ``bin/`` kept the link, never emptied, and ``_remove_tree`` answered False,
        which is R3-2 reintroduced by its fix (review round 5, R5-1).
        """
        _skip_as_root()
        tree = tmp_path / "tree"
        (tree / "bin").mkdir(parents=True)
        os.symlink("/usr/bin/python3", tree / "bin" / "python")
        (tree / "bin" / "plain").write_text("x", encoding="utf-8")
        os.chmod(tree / "bin", 0o500)
        try:
            assert update_mod._remove_tree(tree) is True
            assert not tree.exists()
        finally:
            if tree.exists():  # pragma: no cover — only on failure
                os.chmod(tree / "bin", 0o700)

    def test_remove_tree_survives_a_symlink_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R5-2: resolving the root must not break "never raises".

        ``Path.resolve()`` — and ``Path.exists()``, which reaches ELOOP through
        ``stat()`` — raise ``RuntimeError`` on a loop, and a loop is exactly the
        input that reaches the helper: ``exists()`` raises, ``is_symlink()`` is
        True, so the guard does not short-circuit. A cleanup path that raises
        replaces the caller's real error with a traceback about a tree it was
        merely tidying.

        THE REAL `rmtree` HERE, not a stub, and that is the correction of round 5's
        account of the ``TypeError``: it came from this function re-issuing
        ``os.open`` — the callable rmtree's fd walk reports an ``ELOOP`` with —
        against a single path, not from the test harness (QA round 3, Q3). Only
        ``os.unlink``/``os.rmdir`` are retried now and the retry cannot raise, so a
        loop reaches the end of the function and answers ``False``.
        """
        loop = tmp_path / "loop"
        os.symlink(loop, loop)
        assert update_mod._remove_tree(loop) is False
        assert loop.is_symlink()

    def test_remove_tree_does_not_chmod_through_a_symlink(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """R4-1: the write-bit retry stays inside the tree it was asked to delete.

        ``shutil.rmtree`` reports a top-level symlink by calling the callback with
        ``os.path.islink`` and the LINK, and ``stat``/``chmod`` follow links — so
        an unguarded retry restores owner bits on the link's TARGET, a directory
        this call was never asked to touch. Asserted the only way that shape can
        be: the outside directory's mode is read before and after, and its
        contents are still there.
        """
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "file").write_text("x", encoding="utf-8")
        os.chmod(outside, 0o500)  # r-x: anything that ORs 0o700 in is visible
        link = tmp_path / "link"
        os.symlink(outside, link)
        try:
            with caplog.at_level(logging.WARNING, logger="local_operator.update"):
                assert update_mod._remove_tree(link) is False, "a symlink is not removable"
            assert (
                stat.S_IMODE(outside.stat().st_mode) == 0o500
            ), "the retry followed the link and chmod'ed its target"
            assert (outside / "file").is_file(), "the link's target was emptied"
            assert "still on disk" in caplog.text
        finally:
            os.chmod(outside, 0o755)

    def test_prune_never_hands_a_symlinked_entry_to_the_remover(
        self, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R4-1's other half: a link under ``generations/`` is not a candidate.

        ``Path.is_dir()`` follows symlinks, so the marker-less branch would have
        handed one straight to the remover. The layout never writes a link there
        (``_reserve_generation`` uses ``mkdir``), and following one would delete
        whatever it points at. ``_remove_tree`` is wrapped to record the paths it
        was offered, so this fails if the entry is merely refused rather than
        never considered.
        """
        real = tmp_path / "not-a-generation"
        real.mkdir()
        (real / "keep").write_text("x", encoding="utf-8")
        generations = update_mod.generations_dir()
        generations.mkdir(parents=True, exist_ok=True)
        link = generations / "20200101T000000Z-link"
        os.symlink(real, link)
        # AGED, because that is the shape that reaches the remover: a fresh
        # marker-less entry is treated as in-flight and kept by the age rule
        # (``path.stat()`` follows the link, so the target's mtime is what
        # counts). Without the ageing this test passes for that reason instead of
        # for the filter — the trap this PR has been caught by three times.
        aged = time.time() - update_mod._PARTIAL_TTL_S - 60
        os.utime(real, (aged, aged))
        attempted: list[Path] = []
        original = update_mod._remove_tree

        def _recording(path: Path) -> bool:
            attempted.append(path)
            return original(path)

        monkeypatch.setattr(update_mod, "_remove_tree", _recording)
        assert update_mod.prune_generations(keep=0).removed == ()
        assert link not in attempted, "prune handed a symlinked entry to the remover"
        assert (real / "keep").is_file(), "prune followed a symlink out of generations/"

    def test_remove_tree_says_whether_the_tree_is_gone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """R3-2's second half: a caller that PRINTS a removal must not be lied to.

        ``prune_generations`` reports the paths it removed, so what
        ``_remove_tree`` answers is what keeps a ``removed:`` line honest when a
        tree cannot be deleted. The read-only shape is the one that could not be:
        that is why write bits are restored and the call retried.
        """
        _skip_as_root()
        read_only = tmp_path / "read-only"
        (read_only / "bin").mkdir(parents=True)
        (read_only / "bin" / "lop").write_text("#!/bin/sh\n", encoding="utf-8")
        os.chmod(read_only / "bin", 0o555)
        assert update_mod._remove_tree(read_only) is True
        assert not read_only.exists(), "the write-bit retry must empty a read-only tree"

        def _refuse(*_args: object, **_kwargs: object) -> None:
            raise OSError("still there")

        stubborn = tmp_path / "stubborn"
        stubborn.mkdir()
        monkeypatch.setattr(update_mod.shutil, "rmtree", _refuse)
        with caplog.at_level(logging.WARNING, logger="local_operator.update"):
            assert update_mod._remove_tree(stubborn) is False
        assert stubborn.exists()
        # The other half of "logged rather than swallowed": a tree that survived
        # is announced, so a reader of the log is not left with the boolean only
        # (review round 4, R4-3).
        assert "still on disk" in caplog.text

    def test_rebind_reports_the_scripts_it_could_not_rewrite(self, tmp_path: Path) -> None:
        """R2-4: the helper's report, asserted at the call site rather than through a refusal.

        ``clone_into_generation`` can only act on what this returns, so the report
        is worth asserting directly: a silent "[]" here is the whole defect.
        """
        _skip_as_root()
        source, copy = tmp_path / "source", tmp_path / "copy"
        for root in (source, copy):
            (root / "bin").mkdir(parents=True)
        for root in (source, copy):
            # The COPY names the SOURCE, which is what a verbatim copy of a real
            # install looks like and why the rewrite has anything to do.
            (root / "bin" / "lop").write_text(f"#!{source}/bin/python3\n", encoding="utf-8")
        os.chmod(copy / "bin", 0o555)
        try:
            rewritten, failed = update_mod._rebind_scripts(copy, source)
        finally:
            os.chmod(copy / "bin", 0o755)
        assert rewritten == []
        assert [path.name for path in failed] == ["lop"]

    def test_a_migration_that_cannot_write_its_launcher_rolls_back(
        self, home: Path, tmp_path: Path
    ) -> None:
        """D1: half a layout is worse than none, and it must not be reported as success.

        With ``~/.local/bin`` unwritable the migration used to copy the tree, flip
        the pointer, plant the daemon shim, print the whole success block and exit
        0 — leaving ``lop`` on PATH running the LEGACY tree while the supervised
        units had moved to the new one (design review round 1, D1). The refusal
        must name what it could not write and put the machine back.
        """
        _skip_as_root()
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        bin_dir = Path.home() / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(bin_dir, 0o500)
        try:
            with pytest.raises(UpdateError) as refused:
                update_mod.clone_into_generation(legacy)
        finally:
            os.chmod(bin_dir, 0o700)
        assert "could not write" in str(refused.value), refused.value
        assert str(bin_dir / "lop") in str(refused.value), refused.value
        assert not update_mod.pointer_path().is_symlink(), "the flip must be undone"
        assert not update_mod.daemon_image_path().exists(), "the shim must be undone"
        assert not list(update_mod.generations_dir().glob("*")), "the copy must be gone"
        # Q1: THE SENTENCE SAYS WHAT HAPPENED. It listed all three steps as "gone";
        # on a machine that had not adopted the layout yet that is true, and this is
        # the arm that pins the words for it — the one this test builds.
        text = str(refused.value)
        assert "the pointer removed" in text, text
        # R1-2: ``remove_shim`` is "there was none before this run", and the only
        # plant happens AFTER the step that failed — so on this machine there was
        # nothing to remove, and the clause said otherwise until review round 1.
        assert "no daemon shim to remove" in text, text
        assert re.search(r"the copy \S+ removed", text), text
        assert (
            "so this machine is as it was" in text
        ), "every step landed, so the claim is earned here"

    def test_a_failed_migration_puts_back_the_pointer_it_replaced(
        self, home: Path, tmp_path: Path
    ) -> None:
        """R6-1: the undo must not delete a pointer this run did not create.

        On a machine that has ALREADY adopted the layout, ``~/.local/bin`` can be
        unwritable for a launcher the migration wants to ADD (a new entry point
        between releases, a launcher deleted by hand) while the existing ones are
        satisfied — ``_atomic_symlink`` short-circuits when the target already
        matches. The old undo unlinked ``current`` anyway, because after the flip
        it names this generation either way: `lop` on PATH then dangled and the
        generation that had been current became unreferenced, while the refusal
        said the machine was as it was.
        """
        _skip_as_root()
        adopted = _install("0.52.0")
        assert update_mod.current_generation() == adopted.resolve()
        # The shim is part of the ADOPTED state this test is about: the machine
        # already carried one from the migration that adopted it, so the undo must
        # KEEP it. Planted rather than assumed, because ``ensure_daemon_image``
        # deliberately declines to name a machine-level artefact from a source
        # checkout, which is what this test process is — and planted as the REAL shim
        # text, because this test EXECUTES it below rather than reading a link.
        shim = update_mod.daemon_image_path()
        shim.parent.mkdir(parents=True, exist_ok=True)
        shim.write_text(update_mod._DAEMON_SHIM, encoding="utf-8")
        shim.chmod(0o755)
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        # One entry point the adopted launcher set does not have: that is how a
        # refusal is reached without disturbing the two launchers that match.
        dist_info = next(legacy.glob("lib/python*/site-packages/local_operator-*.dist-info"))
        entry_points = dist_info / "entry_points.txt"
        entry_points.write_text(
            entry_points.read_text(encoding="utf-8") + "lop-doctor = local_operator.cli:main\n",
            encoding="utf-8",
        )
        extra = legacy / "bin" / "lop-doctor"
        extra.write_text(f"#!{legacy}/bin/python3\n", encoding="utf-8")
        extra.chmod(0o755)
        bin_dir = Path.home() / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(bin_dir, 0o500)
        try:
            with pytest.raises(UpdateError) as refused:
                update_mod.clone_into_generation(legacy)
        finally:
            os.chmod(bin_dir, 0o700)
        assert "lop-doctor" in str(refused.value), refused.value
        assert update_mod.pointer_path().is_symlink(), "the pointer must survive"
        assert (
            update_mod.current_generation() == adopted.resolve()
        ), "a failed migration must leave the machine on the generation it was on"
        # Q1: AND THE SENTENCE SAYS THAT, in the operator's words. It used to list
        # all three steps as "gone", and on THIS machine — the already-adopted state
        # R6-1 created — the pointer is PUT BACK and the existing shim is KEPT, so
        # two of the three clauses described the opposite of what the undo did.
        text = str(refused.value)
        assert f"the pointer put back to {adopted.name}" in text, text
        assert "the daemon shim that was already there kept" in text, text
        # R1-4: the NAME is pinched too — a widened clause that drops it ("the copy
        # removed") is a different sentence, and the weaker "the copy" + "removed"
        # pair passed with it.
        assert re.search(r"the copy \S+ removed", text), text
        assert "are gone" not in text, text
        assert "so this machine is as it was" in text, text
        # ...AND BOTH CONSUMERS REALLY RESOLVE THROUGH IT. The sentence is not the
        # property: the round-2 arm said the shim was "kept" and was measured at
        # rc=126, so the two consumers are EXECUTED here. This is the other half of
        # "no consumer is dead after any undo arm" — the raced arm is the test above.
        shim_ran = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(shim), "--version"], capture_output=True, text=True, timeout=60
        )
        assert shim_ran.returncode == 0, shim_ran.stdout + shim_ran.stderr
        assert shim_ran.stdout.startswith("Python "), shim_ran.stdout
        launcher_ran = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(Path.home() / ".local" / "bin" / "lop")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert launcher_ran.returncode == 0, launcher_ran.stdout + launcher_ran.stderr

    def test_a_prune_between_the_flip_and_the_undo_keeps_both_consumers_working(
        self, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R7-1, Q1 and Q-R2-1 together: no consumer is dead after the raced undo.

        ``flip_pointer`` answers a target that no longer exists with ``UpdateError``,
        not ``OSError``, and the undo caught only the latter — so the refusal escaped
        a function documented never to raise, from its FIRST step, and the two steps
        after it never ran (review round 7, R7-1). The race is this layout's own:
        nothing holds a generation a migration has only captured as ``previous``
        while ``lop install prune`` runs beside it, and ``write_stable_launchers`` is
        the seam because it sits between the flip and the undo. It runs FOR REAL
        here, so the set it reports is the set the undo is asked to keep alive.

        TWO CONSUMERS RESOLVE THROUGH ``current``, and both insist on the layout's
        shape: ``~/.local/bin/lop`` names ``<current>/bin/lop``, and the supervised
        shim resolves the pointer once and execs ``<current>/tools/local-operator/
        bin/python3``. Round 1 removed the pointer and killed the first (``lop
        --version`` → *No such file or directory*); round 2 moved it to the install
        the run came from — a venv whose install sits at its OWN root — and killed the
        second (``/bin/sh`` exiting 126 before the shim's own ``exit 78`` could fire,
        review round 2, Q-R2-1). Both arms are asserted here: the launcher is
        EXECUTED and the shim is EXECUTED, because a green symlink assertion proves
        neither.
        """
        _skip_as_root()
        adopted = _install("0.52.0")
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        # One entry point the adopted generation does not have, so the launcher write
        # has something to fail on while the two that already name the pointer stay
        # written: the split QA measured as ``written=2 failed=['lop-doctor']``.
        dist_info = next(legacy.glob("lib/python*/site-packages/local_operator-*.dist-info"))
        entry_points = dist_info / "entry_points.txt"
        entry_points.write_text(
            entry_points.read_text(encoding="utf-8") + "lop-doctor = local_operator.cli:main\n",
            encoding="utf-8",
        )
        extra = legacy / "bin" / "lop-doctor"
        extra.write_text(f"#!{legacy}/bin/python3\n", encoding="utf-8")
        extra.chmod(0o755)
        bin_dir = Path.home() / ".local" / "bin"
        os.chmod(bin_dir, 0o500)

        real_write = update_mod.write_stable_launchers

        def _race(generation: Path) -> tuple[list[Path], list[Path]]:
            # A concurrent prune takes the generation captured as ``previous``, and
            # then the launcher write runs unchanged.
            assert update_mod._remove_tree(adopted) is True
            return real_write(generation)

        monkeypatch.setattr(update_mod, "write_stable_launchers", _race)
        try:
            with pytest.raises(UpdateError) as refused:
                update_mod.clone_into_generation(legacy)
        finally:
            os.chmod(bin_dir, 0o700)

        # 1. THE SUPERVISED SHIM EXECS, ASSERTED FIRST because it is the consumer each
        #    earlier arm killed in a different way: round 1 removed the pointer and the
        #    shim answered its own rc=78 *"no current install generation"*, and round 2
        #    moved the pointer to a tree with no ``tools/local-operator`` under it, so
        #    `/bin/sh` exited 126 on an exec path that cannot exist — before the shim's
        #    deliberate diagnostic could fire.
        shim = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(update_mod.daemon_image_path()), "--version"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert shim.returncode == 0, shim.stdout + shim.stderr
        assert shim.stdout.startswith("Python "), shim.stdout

        # 2. `lop` ON PATH RUNS, and reaches the copy's own install root. Executed
        #    rather than inspected: the fixture's console script prints the
        #    ``sys.prefix`` that answered, so this asserts which INTERPRETER the
        #    operator's own command reaches now.
        kept = update_mod.current_generation()
        assert kept is not None, "the pointer must keep naming a real generation"
        ran = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(bin_dir / "lop")], capture_output=True, text=True, timeout=60
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert (
            Path(ran.stdout.split()[-1]).resolve() == (kept / "tools" / "local-operator").resolve()
        ), ran.stdout

        # 3. The refused copy STAYS and the pointer names IT: it is the only
        #    generation-shaped tree in this scenario, which is the shape both
        #    consumers resolve through, and what ``flip_pointer`` had already named
        #    when the failure happened.
        assert kept.is_dir()
        assert sorted(path.name for path in update_mod.generations_dir().iterdir()) == [kept.name]
        assert _real(kept) != _real(legacy), "the copy, not the install it came from"

        # 4. The refusal the CALLER is reporting, not the one the cleanup tripped over.
        text = str(refused.value)
        assert "could not write" in text, text
        assert "refusing to point current at a missing generation" not in text, text
        # 5. And it says the copy was KEPT, without claiming a clean rollback: the
        #    machine's own generation is gone, so it is not "as it was" — and the
        #    "kept" clause is true here in a way round 2's was not (the shim runs).
        assert f"the copy {kept.name} kept" in text, text
        assert "the daemon shim that was already there kept" in text, text
        assert "the copy " + kept.name + " removed" not in text, text
        assert "as it was" not in text, text

    def test_a_pointer_whose_target_was_pruned_is_put_on_the_copy(
        self, home: Path, tmp_path: Path
    ) -> None:
        """R1-1 plus round 2's Q-R2-1: a DEAD pointer is put on the copy.

        A prune that read the pointer before the flip takes the tree the pointer
        names, so ``current_generation()`` answers ``None`` while the pointer is
        still a symlink — and every reader of the layout reads a symlink as a
        machine that has a current generation. Unlinking it leaves the launchers
        resolving nothing, and moving it to the install the run came from aims the
        shim at a tree with no ``tools/local-operator`` under it. The copy is kept
        and the pointer is put on it.
        """
        bin_dir = Path.home() / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        pointer = update_mod.pointer_path()
        pointer.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(update_mod.generations_dir() / "20260101T000000Z-vanished", pointer)
        # A launcher resolving through the pointer, and the shim a supervised unit
        # names: between them, the pointer has consumers and must keep working.
        os.symlink(pointer / "bin" / "lop", bin_dir / "lop")
        shim = update_mod.daemon_image_path()
        shim.parent.mkdir(parents=True, exist_ok=True)
        shim.write_text(update_mod._DAEMON_SHIM, encoding="utf-8")
        shim.chmod(0o755)
        copy = update_mod.generations_dir() / "20260101T000000Z-migrate-legacy"
        (copy / "tools" / "local-operator" / "bin").mkdir(parents=True)
        legacy = tmp_path / "legacy-venv"
        legacy.mkdir()

        outcome = update_mod._undo_migration(copy, remove_shim=False, previous=None)

        text = ", ".join(outcome.parts)
        assert f"the copy {copy.name} kept" in text, text
        assert "naming another generation" not in text, text
        put_back = update_mod.current_generation()
        assert put_back is not None, "a dead pointer is what this arm must not leave"
        assert _real(put_back) == _real(copy), "the copy, not the install the run came from"
        assert copy.is_dir(), "the tree the pointer resolves through must survive"
        assert outcome.complete is False, "a kept copy is not the machine it was"

    def test_what_resolves_through_the_pointer_is_asked_of_the_filesystem(self, home: Path) -> None:
        """Q-R2-3: the gate is RESOLUTION, not what this run wrote.

        ``write_stable_launchers`` reports a launcher as written only when the link
        is byte-identical to the absolute target, so a link spelled relatively — or
        written by an older build, or by a different ``UV_TOOL_BIN_DIR`` — is
        load-bearing while being invisible to that return value. Gating on it put a
        machine whose launcher DID resolve through the pointer into the unlink arm,
        which is round-1 Q1's symptom by a narrower path.
        """
        _install("0.52.0")
        bin_dir = Path.home() / ".local" / "bin"
        launcher = bin_dir / "lop"
        launcher.unlink()
        relative = os.path.relpath(update_mod.pointer_path() / "bin" / "lop", bin_dir)
        os.symlink(relative, launcher)
        assert launcher in update_mod._pointer_consumers(), "a relative spelling still resolves"

        elsewhere = bin_dir / "elsewhere"
        os.symlink("/usr/bin/true", elsewhere)
        assert elsewhere not in update_mod._pointer_consumers()

        shim = update_mod.daemon_image_path()
        shim.parent.mkdir(parents=True, exist_ok=True)
        shim.write_text(update_mod._DAEMON_SHIM, encoding="utf-8")
        assert (
            shim in update_mod._pointer_consumers()
        ), "a supervised unit names the shim, and the shim resolves the pointer at exec"

    def test_a_symlinked_install_path_still_re_points_the_copy(
        self, home: Path, tmp_path: Path
    ) -> None:
        """D2: the file's spelling is not necessarily the caller's.

        ``sys.prefix`` is already RESOLVED by CPython while uv wrote the spelling
        it was given, so on a host with a symlinked install path (``/tmp`` is
        ``/private/tmp`` on macOS) a string search finds nothing, nothing fails,
        and the migration reports success with a copy that still executes the
        legacy venv. The check is on the venv's identity instead.
        """
        real = tmp_path / "real-legacy"
        real.mkdir()
        link = tmp_path / "legacy-link"
        os.symlink(real, link)
        # The tree's own scripts name the LINK, as uv's would: it was installed
        # through the spelling the caller handed it.
        _build_tree(link, tmp_path / "legacy-bin", "0.51.9")
        generation = update_mod.clone_into_generation(real)
        install_root = generation / "tools" / "local-operator"
        shebang = (install_root / "bin" / "lop").read_text(encoding="utf-8").splitlines()[0]
        assert shebang == f"#!{install_root / 'bin' / 'python3'}", shebang
        activate = install_root / "bin" / "activate"
        if activate.is_file():
            assert str(link) not in activate.read_text(encoding="utf-8")

    def test_a_flip_that_cannot_happen_is_a_refusal_and_leaves_no_tree(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R-9: an unwritable stable root must not raise a bare ``OSError``.

        The flip used to sit OUTSIDE the handler that removes a tree on failure,
        so ``EACCES``/``ENOSPC`` escaped as ``OSError`` — not the "one refusal
        sentence" the neighbouring comment promises — and left a fully built,
        marker-bearing generation that no reader references. The pointer itself
        is untouched either way (``os.rename`` either happened or it did not),
        which is the property asserted here alongside the tree being gone.
        """
        good = _install("0.51.9")

        def _boom(_generation: Path) -> None:
            raise OSError(13, "Permission denied")

        monkeypatch.setattr(update_mod, "flip_pointer", _boom)
        with pytest.raises(UpdateError, match="could not point current"):
            _install("0.52.0")
        assert update_mod.current_generation() == good.resolve()
        assert sorted(path.name for path in update_mod.generations_dir().iterdir()) == [good.name]

    def test_two_installs_get_two_generations(self, home: Path) -> None:
        first = _install("0.52.0")
        second = _install("0.52.0")
        assert first != second
        assert update_mod.current_generation() == second.resolve()

    def test_the_stable_launchers_name_the_pointer(self, home: Path) -> None:
        _install("0.52.0")
        launcher = Path.home() / ".local" / "bin" / "lop"
        assert launcher.is_symlink()
        assert os.readlink(launcher) == str(update_mod.pointer_path() / "bin" / "lop")
        # It must EXECUTE: the chain resolves to the generation's own shim.
        generation = update_mod.current_generation()
        assert generation is not None
        assert launcher.resolve() == (generation / "bin" / "lop").resolve()

    def test_the_daemon_shim_resolves_the_pointer_at_exec(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shim is what a launchd/systemd unit names, and it is a SCRIPT.

        A symlink at that path loses the venv entirely (CPython decides "am I in
        a venv" from the parent directory of the path it was executed through —
        verified, it resolves to the base interpreter with no site-packages), so
        the shape is load-bearing rather than stylistic.

        ``process_install_root`` is monkeypatched because the whole daemon-image
        offer is gated on THIS process running from a generation: the test
        process runs from a worktree venv, which is exactly the case that must
        keep its pre-generation plists.
        """
        generation = _install("0.52.0")
        monkeypatch.setattr(
            update_mod,
            "process_install_root",
            lambda: str(generation / "tools" / "local-operator"),
        )
        shim = update_mod.ensure_daemon_image()
        assert shim == update_mod.daemon_image_path()
        assert shim is not None and shim.is_file() and os.access(shim, os.X_OK)
        body = shim.read_text(encoding="utf-8")
        assert "pwd -P" in body, "the pointer must be resolved, not followed in place"
        assert update_mod.daemon_image() == shim
        # Point the pointer elsewhere and the SAME file resolves the new tree.
        second = _install("0.52.1")
        assert second != generation
        probe = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(shim), "-c", "import sys; print(sys.prefix)"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert probe.returncode == 0, probe.stderr
        assert (
            Path(probe.stdout.strip()).resolve() == (second / "tools" / "local-operator").resolve()
        )

    def test_no_daemon_shim_without_a_generation_layout(self, home: Path) -> None:
        """A checkout or a pip install must keep its pre-generation plists."""
        assert update_mod.ensure_daemon_image() is None
        assert update_mod.daemon_image() is None


# -- the disk read -------------------------------------------------------------


class TestDiskBuild:
    def test_the_pointer_answers_not_this_process(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install("0.52.0")
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: update_mod.InstallKind.UV_TOOL)
        assert update_mod.disk_build() == BuildStamp(version="0.52.0", source_ref="")

    def test_a_second_generation_moves_the_disk_build(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install("0.51.9")
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: update_mod.InstallKind.UV_TOOL)
        assert update_mod.disk_build() == BuildStamp(version="0.51.9", source_ref="")
        _install("0.52.0")
        assert update_mod.disk_build() == BuildStamp(version="0.52.0", source_ref="")

    def test_a_source_checkout_has_no_disk_build(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """design-build-skew §6.5: a worktree must not retire on the global pointer."""
        _install("0.52.0")
        monkeypatch.setattr(
            update_mod, "install_kind", lambda **_k: update_mod.InstallKind.EDITABLE
        )
        assert update_mod.disk_build() is None

    def test_an_explicit_root_is_read_wholesale(self, home: Path) -> None:
        """The e2e seam: a tree with metadata answers with ITS version and ref."""
        generation = _install("0.52.0", commit="d" * 40, ref="main")
        assert update_mod.disk_build(generation / "tools" / "local-operator") == BuildStamp(
            version="0.52.0", source_ref="d" * 40
        )

    def test_an_explicit_root_without_metadata_keeps_the_running_version(
        self, home: Path, tmp_path: Path
    ) -> None:
        """``LOP_BUILD_PREFIX``'s shape: a temp dir carrying only a marker."""
        fake = tmp_path / "fake"
        fake.mkdir()
        (fake / ".lop-source").write_text("e" * 40 + " main\n", encoding="utf-8")
        stamp = update_mod.disk_build(fake)
        assert stamp is not None
        assert stamp.source_ref == "e" * 40
        assert stamp.version == update_mod.installed_version()

    def test_an_unreadable_pointer_is_no_answer(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A pointer that EXISTS and names nothing is a generation layout with a pruned
        # target. With NO pointer at all the install upgrades in place and reads its own
        # tree instead (``TestDiskBuildInPlace`` in test_update.py).
        update_mod.pointer_path().parent.mkdir(parents=True, exist_ok=True)
        update_mod.pointer_path().symlink_to(home / "pruned-away")
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: update_mod.InstallKind.UV_TOOL)
        assert update_mod.disk_build() is None

    def test_installed_build_still_describes_this_process(self, home: Path) -> None:
        """``lop --version`` must not start reporting the pointer's build."""
        _install("0.52.0")
        assert update_mod.installed_build().version == update_mod.installed_version()


# -- pruning -------------------------------------------------------------------


class TestPruning:
    def test_the_pointer_target_is_never_removed(self, home: Path) -> None:
        generations = [_install(f"0.52.{index}") for index in range(5)]
        removed = update_mod.prune_generations().removed
        assert update_mod.current_generation() == generations[-1].resolve()
        assert generations[-1] not in removed

    def test_a_live_record_holds_its_generation(self, home: Path) -> None:
        """The one thing that makes pruning safe on a busy machine."""
        generations = [_install(f"0.52.{index}") for index in range(5)]
        held = generations[0]
        removed = update_mod.prune_generations(
            referenced=[held / "tools" / "local-operator"],
        ).removed
        assert held not in removed
        assert held.is_dir()
        assert not any(path == held for path in removed)

    def test_the_last_two_unreferenced_generations_survive(self, home: Path) -> None:
        generations = [_install(f"0.52.{index}") for index in range(5)]
        removed = update_mod.prune_generations().removed
        survivors = [path for path in generations if path.is_dir()]
        assert len(survivors) == update_mod.DEFAULT_KEEP_GENERATIONS + 1  # + the pointer's
        assert generations[0] in removed
        assert generations[1] in removed
        assert generations[-1].is_dir()

    def test_an_install_in_flight_is_not_pruned(self, home: Path) -> None:
        """No marker means uv is still writing there; only age calls it debris."""
        _install("0.52.0")
        in_flight = update_mod.generations_dir() / "20260101T000000Z-writing"
        in_flight.mkdir()
        (in_flight / "tools" / "local-operator").mkdir(parents=True)
        assert update_mod.prune_generations(keep=0).removed.count(in_flight) == 0
        assert in_flight.is_dir()

    def test_an_abandoned_tree_is_reclaimed_once_it_is_old(self, home: Path) -> None:
        _install("0.52.0")
        debris = update_mod.generations_dir() / "20260101T000000Z-crashed"
        debris.mkdir()
        (debris / "tools" / "local-operator").mkdir(parents=True)
        removed = update_mod.prune_generations(
            keep=0, now=time.time() + update_mod._PARTIAL_TTL_S + 1
        ).removed
        assert debris in removed
        assert not debris.exists()

    def test_an_in_flight_tree_does_not_consume_a_margin_slot(self, home: Path) -> None:
        """QA Q3: the margin counts marker-carrying generations only.

        A marker-less tree is skipped by the age rule, so letting it hold one of
        the ``keep`` places shrank the protection for finished builds exactly while
        an install was running — the margin's documented job is the opposite.
        """
        oldest = _install("0.52.0")
        middle = _install("0.52.1")
        newest = _install("0.52.2")
        aged = time.time() - 100
        for offset, path in enumerate((oldest, middle, newest)):
            os.utime(path, (aged + offset, aged + offset))
        in_flight = update_mod.generations_dir() / "20260101T000000Z-writing"
        in_flight.mkdir()
        (in_flight / "tools" / "local-operator").mkdir(parents=True)
        plan = update_mod.prune_generations(keep=1)
        assert oldest in plan.removed
        assert middle not in plan.removed, "the margin must protect a FINISHED build"
        assert in_flight.is_dir()

    def test_a_bumped_directory_mtime_cannot_evict_the_running_tree(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """QA round 1 on #2173, T7: the evicted generation was the updater's own.

        The harness had ``rm``'d a stray file inside a stale generation, which moves
        that DIRECTORY's mtime; the prune picked its victim by mtime, so the touched
        tree jumped AHEAD of the one the updater was RUNNING from — unreferenced at
        that instant, because the install had already flipped ``current`` onto the
        new build. The victim was the running tree, and the command then died on a
        lazy ``local_operator.services`` import AFTER its install had landed
        (``ModuleNotFoundError``, rc=1; the #2173 QA matrix, T7).

        BOTH halves are pinned on the one state, because either alone leaves the
        shape reachable: the tree this process runs from is kept by IDENTITY, and
        the eviction order is the name (creation order) rather than the touchable
        mtime — so the bump neither saves the oldest generation nor moves the
        eviction onto its neighbour.
        """
        generations = [_install(f"0.52.{index}") for index in range(5)]
        running = generations[1]
        # The process this prune runs in imports from ``running``; the string is
        # the shape a record names, and this seam is the one the record readers
        # are exercised through.
        monkeypatch.setattr(
            update_mod,
            "process_install_root",
            lambda: str(running / "tools" / "local-operator"),
        )
        # THE HARNESS'S ACT, exactly: removing a file inside the oldest
        # generation's directory, which is what moves that directory's mtime to
        # now (the shape recorded in the #2173 QA matrix, incident 2).
        stray = generations[0] / "stray-file.txt"
        stray.write_text("x", encoding="utf-8")
        stray.unlink()

        plan = update_mod.prune_generations()

        assert running.is_dir(), "the tree this process is running from must never be evicted"
        assert running not in plan.removed
        assert plan.removed == (generations[0],), [path.name for path in plan.removed]
        assert generations[2].is_dir() and generations[3].is_dir()

    def test_the_tree_this_process_runs_from_is_never_a_candidate(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Order alone cannot close the class: the running tree can be the OLDEST.

        An update run from an old tree after two later generations were installed
        leaves a running generation that creation order would pick first, so the
        protection has to be the identity a record carries as ``install_root`` —
        never a sort position. The margin then counts the running tree like any
        other reference, so this prune reclaims what it safely can: nothing, here,
        because the two remaining unreferenced generations fill ``keep``.
        """
        generations = [_install(f"0.53.{index}") for index in range(4)]
        running = generations[0]
        monkeypatch.setattr(
            update_mod,
            "process_install_root",
            lambda: str(running / "tools" / "local-operator"),
        )

        plan = update_mod.prune_generations()

        assert running.is_dir()
        assert plan.removed == (), [path.name for path in plan.removed]
        assert "the tree this process is running from" in {
            decision.reason for decision in plan.decisions
        }, plan.decisions

    def test_an_mtime_bump_cannot_reorder_which_dead_generation_is_evicted(
        self, home: Path
    ) -> None:
        """With no running-tree protection in play, the order must still be the name.

        This process runs from a checkout's venv, not a generation, so the only
        property exercised is the eviction order: the oldest by NAME goes, the mtime
        bump on it changes nothing, and — the direction that picked the QA victim —
        the bump cannot divert the eviction onto its NEWER neighbour.
        """
        generations = [_install(f"0.54.{index}") for index in range(4)]
        stray = generations[0] / "stray-file.txt"
        stray.write_text("x", encoding="utf-8")
        stray.unlink()

        plan = update_mod.prune_generations()

        assert plan.removed == (generations[0],), [path.name for path in plan.removed]
        assert generations[1].is_dir(), "the bump must not move the eviction onto its neighbour"

    def test_a_generation_named_only_by_a_boot_record_is_kept(self, home: Path) -> None:
        """I1a: the ~1.2 s before the first heartbeat is a boot record's window.

        A runtime publishes its boot record BEFORE it listens and before its first
        ``SessionRecord`` heartbeat — the design measured that gap at ~1.2 s — so
        during it the tree the runtime is importing from is named by nothing the
        live-record reader can see. A prune in that window deleted the tree under a
        runtime that was mid-start, and this is the record that closes it.

        The record is built directly rather than through
        ``journal.write_boot_record``, which stamps ``sys.prefix`` of the process
        call: the property under test is which INSTALL_ROOT a boot record vouches
        for, and a test that could only name its own interpreter's tree could not
        ask whether a generation is protected by one.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.journal import BootRecord
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME

        generations = [_install(f"0.52.{index}") for index in range(5)]
        booted = generations[0]
        record = BootRecord(
            pid=os.getpid(),
            session_id="booting",
            install_root=str(booted / "tools" / "local-operator"),
        )
        registry.publish(record, home / ".local-operator", HOST_RUN_DIRNAME)

        plan = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )

        assert booted.is_dir(), "a tree named by a boot record must be kept"
        assert booted not in plan.removed
        assert generations[1] in plan.removed, "the others are still pruned"

    def test_a_generation_named_only_by_a_reaped_record_is_kept(self, home: Path) -> None:
        """I1a: a reaped record still describes a runtime that may exist.

        ``registry.scan`` MOVES a proven-dead record to ``reaped/`` instead of
        deleting it, because it is the evidence a death is classified from — and the
        generation it names may be exactly the tree the same session's successor
        imports from. Reading only the live directory made this the namespace where a
        record could vouch for nothing, and the scan that reaps is the same scan the
        reader runs, so the hole opened on the first prune.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SessionRecord

        generations = [_install(f"0.52.{index}") for index in range(5)]
        reaped = generations[0]
        record = SessionRecord(
            pid=2**22 + 91,  # never a live pid: the scan must prove this one dead
            kind="daemon",
            session_id="reapedonly",
            conversation_name="n",
            cwd="/",
            model_label="m",
            control_port=0,
            control_key="k",
            install_root=str(reaped / "tools" / "local-operator"),
        )
        root = home / ".local-operator"
        registry.publish(record, root)
        # The reap is the reader's own first step (``registry.scan``), which is why
        # the hole opened on the first prune rather than on some rare interleaving.
        registry.scan(root)
        live = root / "run" / "mobile" / f"{record.pid}.json"
        sidecar = root / "run" / "mobile" / registry.REAPED_DIRNAME / f"{record.pid}.json"
        assert not live.exists() and sidecar.exists(), "precondition: the record was reaped"

        plan = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )

        assert reaped.is_dir(), "a tree named by a reaped record must be kept"
        assert reaped not in plan.removed
        assert generations[1] in plan.removed, "the others are still pruned"

    def test_a_generation_a_live_runtime_reports_is_kept(self, home: Path, tmp_path: Path) -> None:
        """The live-argv link, closed: the process's OWN report is what holds it.

        Three links of this chain are pinned elsewhere — a real child reports its
        own generation (``TestTheRecordedInstallRoot``), a record naming a tree
        holds it, and an unreadable read keeps everything. What none of them
        closes is the JOINT the update lane's safety claim actually rests on: the
        string a RUNNING process reports for itself, published on its record, is
        what survives a prune of every other generation — so the tree kept is the
        one the runtime is importing from, not an assumption about where it was
        launched from. The value below is produced by executing the generation's
        own interpreter (``process_install_root``), which is exactly what a
        runtime stamps its record with at boot.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SessionRecord

        # The pointer lands on each ``_install`` in turn, so the first one is
        # unreferenced by the time the prune runs — the tree that proves the
        # prune still removes things beside the one the record holds.
        unreferenced = _install("0.52.0")
        newest = _install("0.52.1")
        install_root = _real_generation("20260101T000000Z-live")
        reported = _reported_root(install_root / "bin" / "python3", tmp_path)
        assert (
            reported == install_root.resolve()
        ), "precondition: the child's own report names the tree it runs from"

        record = SessionRecord(
            pid=os.getpid(),
            kind="daemon",
            session_id="liveargv",
            conversation_name="n",
            cwd="/",
            model_label="m",
            control_port=0,
            control_key="k",
            install_root=str(reported),
        )
        registry.publish(record, home / ".local-operator")

        plan = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )

        assert install_root.is_dir(), "a tree a live runtime reports must be kept"
        assert install_root not in plan.removed
        assert newest.is_dir(), "precondition: the pointer's own target survives"
        assert unreferenced in plan.removed, "the others are still pruned"

    def test_a_fresh_boot_record_vetoes_removal_without_attestation(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A real boot record published after the initial census keeps its tree.

        Removal is a spy, never a real delete. The registry reader and marker
        reader are the production paths against this test's isolated home.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.journal import BootRecord
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME, session_dir

        generations = [_install(f"0.52.{index}") for index in range(4)]
        doomed = generations[0]
        root = home / ".local-operator"
        # The conversation directory a live runtime has (its transcript lives there):
        # the marker goes INTO it, and ``registry.write_stop_marker`` deliberately
        # does not create one.
        session_dir(root, "doomed1").mkdir(parents=True)
        # The caller's snapshot, taken before this runtime existed.
        referenced = update_mod.referenced_install_roots()
        registry.publish(
            BootRecord(
                pid=4242,
                session_id="doomed1",
                install_root=str(doomed / "tools" / "local-operator"),
            ),
            root,
            HOST_RUN_DIRNAME,
        )

        attempted: list[Path] = []
        monkeypatch.setattr(update_mod, "_remove_tree", lambda path: attempted.append(path) or True)
        plan = update_mod.prune_generations(
            keep=0, referenced=referenced, actor=update_mod.ACTOR_PRUNE
        )

        assert doomed not in plan.removed, plan.decisions
        assert doomed not in attempted
        assert doomed.is_dir()
        assert registry.read_stop_marker(session_dir(root, "doomed1")) is None

    @staticmethod
    def _publish_session(root: Path, pid: int, session_id: str, install_root: str) -> None:
        """One live session record naming ``install_root``, written by the product's writer."""
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SessionRecord

        registry.publish(
            SessionRecord(
                pid=pid,
                kind="daemon",
                session_id=session_id,
                conversation_name=session_id,
                cwd="/",
                model_label="m",
                control_port=0,
                control_key="k",
                install_root=install_root,
            ),
            root,
        )

    @pytest.mark.parametrize("namespace", ["boot", "reaped", "live", "serve"])
    @pytest.mark.parametrize("listing", ["0.json", "zzz.json"])
    def test_a_malformed_record_beside_a_good_one_costs_only_itself(
        self, home: Path, namespace: str, listing: str
    ) -> None:
        """A torn record must not hide the good one beside it (round 1 BLOCKER).

        THE BUG THIS PINS, in the direction QA measured. Both readers rescued an
        unreadable entry with ``except (OSError, ValueError)``, while every record
        parser raises ``TypeError`` for a wrong-typed field and for a payload
        missing a required key — the shape both ``server/registry.py`` and the
        reaped sidecar's retention window make ordinary. The ``TypeError`` escaped
        the per-entry rescue, the reader's outer handler swallowed it, and the WHOLE
        namespace read as empty: measured as ``referenced roots read: 0`` with the
        good record's tree REMOVED, in EITHER listing order (``boot-malformed-early``
        and ``-late``), and unattested, because the same traversal feeds
        ``note_doomed_runtimes``.

        SO THE ASSERTION IS PER RECORD, not per namespace: the good root comes
        back, and the malformed entry buys the KEEP rule rather than a deletion —
        the tree IT might have named is not removed either, which is why nothing is
        removed at all here (see
        ``test_an_unreadable_record_keeps_the_tree_it_might_name``).
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.journal import BootRecord
        from local_operator.session.runtime.types import (
            HOST_RUN_DIRNAME,
            RUN_DIRNAME,
            SERVE_RUN_DIRNAME,
        )

        generations = [_install(f"0.53.{index}") for index in range(4)]
        good = generations[0]
        good_root = str(good / "tools" / "local-operator")
        root = home / ".local-operator"
        if namespace == "boot":
            registry.publish(
                BootRecord(pid=4242, session_id="ba", install_root=good_root),
                root,
                HOST_RUN_DIRNAME,
            )
            malformed = root / HOST_RUN_DIRNAME / listing
            payload = '{"pid": 222, "parent_pid": {"a": 1}}'
        elif namespace == "reaped":
            dead_pid = 2**22 + 91
            self._publish_session(root, dead_pid, "mf", good_root)
            # The reap is the reader's sibling step, and the sidecar it lands in is
            # the namespace a pre-upgrade record survives in for a day.
            registry.scan(root)
            malformed = root / RUN_DIRNAME / registry.REAPED_DIRNAME / listing
            payload = '{"pid": 999}'
        elif namespace == "serve":
            # The fourth namespace, and the one the round-1 matrix left out: the
            # same good-record-beside-a-torn-one case, in the namespace whose
            # reader is a different scan (review round 2, MINOR 2).
            from local_operator.server import registry as serve_registry

            serve_registry.publish(
                serve_registry.ServeRecord(
                    pid=os.getpid(),
                    host="127.0.0.1",
                    port=1,
                    instance_id="mf",
                    version="0.53.0",
                    source_ref="",
                    prefix=good_root,
                    install_kind="uv-tool",
                    desktop=False,
                ),
                root,
            )
            malformed = root / SERVE_RUN_DIRNAME / listing
            payload = '{"pid": 999}'
        else:
            self._publish_session(root, os.getpid(), "mflive", good_root)
            malformed = root / RUN_DIRNAME / listing
            payload = '{"pid": 999}'
        malformed.parent.mkdir(parents=True, exist_ok=True)
        malformed.write_text(payload, encoding="utf-8")

        referenced = update_mod.referenced_install_roots()
        roots = {Path(path).resolve() for path in referenced}
        assert (
            good / "tools" / "local-operator"
        ).resolve() in roots, "one malformed record must not hide the good one beside it"

        plan = update_mod.prune_generations(keep=0, referenced=referenced)

        assert good.is_dir(), "the good record's tree must be kept"
        assert good not in plan.removed
        assert plan.removed == (), "an unreadable record keeps the tree it might name"
        assert malformed.exists(), "a prune must not delete a record it could not read"
        assert update_mod._UNREADABLE_RECORD_REASON in {
            decision.reason for decision in plan.decisions
        }, plan.decisions

    @pytest.mark.parametrize(
        ("namespace", "payload"),
        [
            # An unparseable live record: not JSON at all, so nothing but the file
            # itself says a runtime was there.
            ("live", "{ this is not json"),
            # A ``lop serve`` record with the same defect.
            ("serve", "{ this is not json"),
            # JSON, but not a record of that kind — the parser's ``None``.
            ("reaped", "[not, a, record]"),
            # JSON object, wrong shape: a torn boot record.
            ("boot", "{}"),
        ],
    )
    def test_an_unreadable_record_keeps_the_tree_it_might_name(
        self, home: Path, namespace: str, payload: str
    ) -> None:
        """Q3, in all four namespaces: REMOVE becomes KEEP, deliberately.

        A record that cannot be read may name any candidate tree, and the read that
        would have said which is the one that failed — so no candidate is deleted on
        the strength of it. THIS IS A BEHAVIOUR CHANGE AND IS MEANT AS ONE: the code
        this replaced deleted the tree, in all four namespaces (the live-namespace
        half pre-existing), because an unreadable entry simply fell out of the root
        list and the prune read the omission as proof.

        WHY THE UNSAFE DIRECTION IS NOT THE DEFAULT: a tree removed while a runtime
        imports from it kills that runtime mid-turn, and the runtime cannot record
        anything afterwards (that is the 2026-09-18 shape, and the reason this whole
        change set exists). An unreadable record is the one case where "no root
        here" and "no root" are different answers, and the direction that keeps a
        tree costs disk — the direction that deletes it costs a session.

        THE CONTROL AT THE END IS PART OF THE TEST: with the file removed the same
        prune removes, so a PASS cannot come from a prune that never deletes.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import (
            HOST_RUN_DIRNAME,
            RUN_DIRNAME,
            SERVE_RUN_DIRNAME,
        )

        generations = [_install(f"0.54.{index}") for index in range(4)]
        root = home / ".local-operator"
        directory = {
            "live": root / RUN_DIRNAME,
            "serve": root / SERVE_RUN_DIRNAME,
            "reaped": root / RUN_DIRNAME / registry.REAPED_DIRNAME,
            "boot": root / HOST_RUN_DIRNAME,
        }[namespace]
        directory.mkdir(parents=True, exist_ok=True)
        unreadable = directory / "corrupt.json"
        unreadable.write_text(payload, encoding="utf-8")

        referenced = update_mod.referenced_install_roots()
        assert referenced.complete is False, "an entry that cannot be read is not a read"

        plan = update_mod.prune_generations(keep=0, referenced=referenced)

        reasons = {decision.reason for decision in plan.decisions}
        assert update_mod._UNREADABLE_RECORD_REASON in reasons, plan.decisions
        assert plan.removed == (), plan.decisions
        assert all(generation.is_dir() for generation in generations)

        unreadable.unlink()
        assert update_mod.referenced_install_roots().complete is True
        after = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )
        assert after.removed, "the KEEP must be the record's doing, not a prune that never removes"

    @pytest.mark.parametrize(
        ("payload", "parser_says"),
        [
            # ``from_json`` RAISES on this one: the pid parses and the NEXT field is
            # the wrong type, so a ``TypeError`` leaves the parse — the shape that
            # escaped ``prune_boot_records``' narrower rescue and, pre-existing on
            # main from #1175, every session BOOT with it. (The payload is the one
            # the round-1 matrix uses for exactly this reason; a wrong-typed ``pid``
            # returns ``None`` instead, which is the second arm below.)
            ('{"pid": 222, "parent_pid": {"a": 1}}', "raises"),
            # Neither of these raises; they parse to ``None`` — valid JSON, and not
            # a record of that kind.
            ("{}", "none"),
            ("[1, 2]", "none"),
        ],
    )
    def test_an_unreadable_boot_record_is_aged_out_so_reclamation_resumes(
        self, home: Path, payload: str, parser_says: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """MAJOR 1, ``run/host``: the KEEP the record buys must not be forever.

        THE STATE THIS PINS, and it is the one the round-2 review measured on this
        branch: one non-record file in ``run/host`` reads the whole namespace
        INCOMPLETE (``_entries_in_directory``), an incomplete read keeps EVERY
        generation (the deliberate KEEP), and nothing in the product removed the
        file — so every later ``lop update`` reclaimed nothing, permanently, and
        said nothing. Both halves of that are asserted here against the shapes that
        made it permanent:

        * the ``raises`` shape, where ``prune_boot_records`` itself raised
          ``TypeError`` (the exception escaping ``_bind_boot_instrumentation`` into
          every session boot is the pre-existing #1175 half of the finding), which
          is why the assertion below is that the call RETURNS rather than that it
          survives an ``except``;
        * the ``none`` shapes, which ``continue``d out of that same loop and were
          never aged out, whatever their age.

        THE AGE BOUND IS THE FIX, and it is the namespace's OWN policy rather than
        a new one: a record that cannot be parsed has no pid and no heartbeat, so
        its mtime is the only age there is — the same reasoning
        ``registry._prune_reaped`` applies to the sidecar. Fresh evidence is kept
        (a torn record written seconds ago is still worth one look, and this
        function is called at every boot); past the retention window it goes, the
        namespace reads whole again, and the prune resumes. The warning is asserted
        too, because "unclearable" was only half the finding — the other half was
        that it was SILENT.
        """
        from local_operator.session.runtime import journal, registry
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME

        generations = [_install(f"0.56.{index}") for index in range(4)]
        root = home / ".local-operator"
        directory = root / HOST_RUN_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)
        torn = directory / "corrupt.json"
        torn.write_text(payload, encoding="utf-8")

        assert update_mod.referenced_install_roots().complete is False

        with caplog.at_level(logging.WARNING):
            # A FRESH torn record: kept, and the boot does not die on it (the
            # #1175 half — this call is what every session boot makes).
            assert journal.prune_boot_records(root) == 0
        assert torn.exists(), "a torn record younger than the window is still evidence"
        said = caplog.text
        assert "corrupt.json" in said and HOST_RUN_DIRNAME in said, said
        assert str(root) in said, said
        assert update_mod.referenced_install_roots().complete is False

        # AGED: the namespace's own reaper takes it, and the KEEP goes with it.
        old = time.time() - registry.REAPED_MAX_AGE_S - 60.0
        os.utime(torn, (old, old))
        assert journal.prune_boot_records(root) == 1
        assert not torn.exists()
        assert update_mod.referenced_install_roots().complete is True

        after = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )
        assert after.removed, "reclamation must resume once the record is dealt with"
        assert len(after.removed) == 3, [path.name for path in after.removed]
        assert all(isinstance(generation, Path) for generation in generations)

    def test_a_daemon_boot_reaps_an_unreadable_serve_record(self, home: Path) -> None:
        """MAJOR 1, ``run/serve``: the namespace had NO reaper, so add one.

        ``serve_registry.scan``'s reaping default had no production caller at all —
        the only other call was this reader's own ``reap=False`` — so a torn serve
        record pinned ``_serve_records_under`` to ``complete=False`` on every later
        ``lop update`` and nothing could ever clear it. The fix is ownership rather
        than a new policy: the daemon's own boot reaps the namespace it is joining,
        exactly as the runtime's boot path reaps ``run/host``.

        AND IT REAPS IT ON THE SAME TERMS AS ``run/host`` (review round 3, MINOR 2):
        a record that landed seconds ago SURVIVES the first boot, because it is the
        only artifact that would name what was in it, and the same reaper clears it
        once it has outlived ``REAPED_MAX_AGE_S``. The direction was chosen over
        delete-on-sight because the two halves of one finding applied opposite
        policies to the same shape; the cost, stated rather than hidden, is that this
        namespace reads INCOMPLETE — and so the prune keeps every generation — for up
        to a day. Both halves are asserted, because either alone passes for a reaper
        that always deletes or one that never does.
        """
        from local_operator.server import registry as serve_registry
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SERVE_RUN_DIRNAME

        for index in range(3):
            _install(f"0.57.{index}")
        root = home / ".local-operator"
        directory = root / SERVE_RUN_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)
        torn = directory / "corrupt.json"
        torn.write_text("{ this is not json", encoding="utf-8")

        assert update_mod.referenced_install_roots().complete is False

        # FRESH: evidence for one look, so the boot leaves it where it is.
        assert serve_registry.prune_serve_records(root) == 0
        assert torn.exists(), "a torn serve record younger than the window is evidence"
        assert update_mod.referenced_install_roots().complete is False

        # AGED: the same reaper takes it, and the KEEP goes with it.
        old = time.time() - registry.REAPED_MAX_AGE_S - 60.0
        os.utime(torn, (old, old))
        assert serve_registry.prune_serve_records(root) == 1
        assert not torn.exists(), "the daemon's own boot is what clears this namespace"
        assert update_mod.referenced_install_roots().complete is True

        after = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )
        assert after.removed, "reclamation must resume once the record is dealt with"

    def test_a_dead_serve_record_is_reaped_and_a_live_one_is_left_alone(self, home: Path) -> None:
        """The control for the reaper above: it reaps the stale, never the live.

        Without this, ``prune_serve_records`` could pass its own test by sweeping
        the namespace every time — which would be the round-1 hazard rebuilt on the
        daemon's boot path: this reader's whole decision rests on a live daemon's
        record naming the tree it serves, and a reaper that took that one would
        turn a running daemon's install into a removable generation.
        """
        from local_operator.server import registry as serve_registry
        from local_operator.session.runtime.types import SERVE_RUN_DIRNAME

        root = home / ".local-operator"
        directory = root / SERVE_RUN_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)

        def _record(pid: int, prefix: str) -> serve_registry.ServeRecord:
            return serve_registry.ServeRecord(
                pid=pid,
                host="127.0.0.1",
                port=1,
                instance_id="r",
                version="0.57.0",
                source_ref="",
                prefix=prefix,
                install_kind="uv-tool",
                desktop=False,
            )

        serve_registry.publish(_record(os.getpid(), "/live/tree"), root)
        serve_registry.publish(_record(2**22 + 71, "/dead/tree"), root)

        assert serve_registry.prune_serve_records(root) == 1
        assert serve_registry.record_path(os.getpid(), root).exists()
        assert not serve_registry.record_path(2**22 + 71, root).exists()

    def test_the_upgrade_path_reports_an_incomplete_read_in_words(self, home: Path) -> None:
        """MAJOR 1, the SILENT half: a degraded prune must not look like a clean one.

        ``prune_notice_lines`` used to print one line per removal and nothing else,
        and an incomplete read removes nothing — so every later ``lop update``
        printed an empty list, indistinguishable from a prune with nothing to do,
        while the generations piled up. The line is asserted here on the plan the
        readers actually produce, in both directions: the degraded plan says so,
        and a complete plan says nothing extra.
        """
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME

        _install("0.58.0")
        root = home / ".local-operator"
        directory = root / HOST_RUN_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "corrupt.json").write_text("{}", encoding="utf-8")

        plan = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )
        assert plan.references_complete is False
        notice = "\n".join(update_mod.prune_notice_lines(plan))
        assert "no generations reclaimed" in notice, notice
        # AND THE LINE NAMES THE NAMESPACE (review round 3, NIT 2): "a session or
        # serve record could not be read" sent the operator looking for which one.
        assert HOST_RUN_DIRNAME in notice, notice

        (directory / "corrupt.json").unlink()
        clean = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )
        assert clean.references_complete is True
        assert "no generations reclaimed" not in "\n".join(update_mod.prune_notice_lines(clean))

    def test_reading_the_namespaces_creates_nothing(self, home: Path) -> None:
        """MINOR 1: the traversal claimed not to leave a directory, and did.

        ``_entry_names`` spells ``run/mobile`` itself rather than calling
        ``registry.run_dir`` — which CREATES the directory — with the rule stated in
        its own docstring. The registry-backed readers then called ``registry.scan``
        a few lines above, and ``scan`` resolves its directory through ``run_dir``,
        so one ``referenced_install_roots()`` on a machine with an install but no
        runtime records created ``run/``, ``run/mobile`` and ``run/serve``
        (measured). The rule is the right one — a read on a machine whose only
        problem is that something died must not write — so the readers now answer
        an absent namespace without calling ``scan`` at all, and this pins that as
        a fact about the traversal rather than a sentence about one function.

        THE SERVE ARM AND THE PARENT ARE ASSERTED HERE TOO (review round 3, MINOR 4),
        because this docstring named three directories while the body asserted two:
        reverting ONLY ``_serve_records_under``'s early return left all twelve related
        tests green, so a regression in that half would have shipped silently. The
        parent covers both arms at once, since ``registry.scan`` creates ``run/`` as
        well as the namespace it is asked about.
        """
        from local_operator.session.runtime.types import (
            HOST_RUN_DIRNAME,
            RUN_DIRNAME,
            SERVE_RUN_DIRNAME,
        )

        _install("0.59.0")
        root = home / ".local-operator"
        namespaces = (root / RUN_DIRNAME, root / SERVE_RUN_DIRNAME, root / HOST_RUN_DIRNAME)
        for directory in namespaces:
            assert not directory.exists()

        referenced = update_mod.referenced_install_roots()

        assert referenced.complete is True
        for directory in namespaces:
            assert not directory.exists(), f"a read must not leave {directory} behind"
        update_mod.prune_generations(keep=0, referenced=referenced)
        for directory in namespaces:
            assert not directory.exists(), f"neither may the prune that follows it: {directory}"

    @pytest.mark.parametrize(
        "obstructed", ["run/mobile", "run/serve", "run", "run/host", "run/mobile/reaped"]
    )
    def test_an_obstructed_namespace_keeps_every_generation(
        self, home: Path, obstructed: str
    ) -> None:
        """MAJOR 1 (review round 3): a path that is not a directory is UNREADABLE, not empty.

        The round-2 MINOR 1 fix answered "this namespace names nothing" for anything
        that failed ``is_dir()``, and two different states were filed under it: never
        created (nothing to protect) and EXISTS AND IS NOT A DIRECTORY — a stray file,
        an unpacked archive, a partial restore, a clobbered ``run/``. The second one
        is the dangerous reading, because the records that were there are gone and
        every runtime still importing from a generation has no record left to name it;
        answering it ``complete`` removed three generations where the build before it
        removed none (A/B on one store, both directions measured). The old code reached
        the safe answer by accident — ``scan``'s ``mkdir`` raised ``FileExistsError``
        on the obstruction and the outer handler called the read unreadable — so the
        fix restores it deliberately rather than by accident, and this pins it.

        THE CONTROL IS THE OTHER HALF: without it, a prune that simply never deletes
        anything passes this test, so the obstruction is removed and the SAME prune is
        required to reclaim.

        ALL FOUR READERS, NOT THE TWO THAT WERE FIXED FIRST (review round 4, MAJOR 1).
        The round-3 fix reached only ``_session_records_under`` and
        ``_serve_records_under``; ``_boot_records_under`` and the ``reaped/`` sidecar
        reader still listed through a glob that swallows the obstruction, so
        ``run/host`` and ``run/mobile/reaped`` — named here by the last two
        parameters — read "empty and COMPLETE" and the prune then deleted a generation
        that only that namespace vouched for (measured: four generations with a real
        boot record naming one of them, clobbered ``run/host`` → ``complete=True``,
        ``removed`` 1 → 2, that generation gone). The ``reaped`` parameter is why the
        sidecar reader's note is carried out of ``_reaped_records_under``: without it
        the read is still incomplete, but the namespace is not named.
        """
        generations = [_install(f"0.60.{index}") for index in range(4)]
        root = home / ".local-operator"
        blocked = root / obstructed
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_text("not a directory", encoding="utf-8")

        referenced = update_mod.referenced_install_roots()
        assert referenced.complete is False, f"a non-directory at {obstructed} is not an empty read"
        assert any(obstructed in gap for gap in referenced.gaps), referenced.gaps

        plan = update_mod.prune_generations(keep=0, referenced=referenced)
        assert plan.removed == (), plan.decisions
        assert all(generation.is_dir() for generation in generations)
        notice = "\n".join(update_mod.prune_notice_lines(plan))
        assert obstructed in notice, notice

        blocked.unlink()
        after = update_mod.prune_generations(
            keep=0, referenced=update_mod.referenced_install_roots()
        )
        assert len(after.removed) == 3, after.decisions

    def test_ordinary_churn_is_churn_and_a_torn_record_is_not(
        self, home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """MINOR 3 (review round 3): the count mismatch is churn as often as corruption.

        The registry-backed readers key on a COUNT mismatch, and ordinary churn
        produces exactly the same counts as a torn file — measured on a healthy
        machine: 2 listed/1 parsed when a session started between the scan and the
        listing, 0 listed/1 parsed when one exited. Both were reported at ``warning``
        with wording asserting a record that could not be read, and the plan then told
        the operator their records were unreadable on a machine where nothing was. The
        listing now brackets the read, so the shapes are told apart: a namespace that
        changed mid-read is ``info`` and says so, a record that was there the whole
        time and did not parse is the ``warning`` an operator can clear.

        BOTH DIRECTIONS ARE ASSERTED, because the direction is what must NOT move: the
        churn read is still INCOMPLETE (the record that appeared may name a tree), so
        the prune still keeps every candidate.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import RUN_DIRNAME

        generations = [_install(f"0.61.{index}") for index in range(3)]
        root = home / ".local-operator"
        self._publish_session(root, os.getpid(), "here", "/live/tree")

        real_scan = registry.scan

        # ``Any`` rather than ``object``: the probe must forward ``scan``'s own
        # arguments, and ``object`` is not assignable to any of its parameters — a
        # real pyright failure in CI's type-check job, caught there and not locally.
        def scan_with_a_session_starting_after_it(*args: Any, **kwargs: Any) -> Any:
            parsed = real_scan(*args, **kwargs)
            # THE MEASURED SHAPE: a session that starts between the read and the
            # listing, with no corrupt file anywhere on the machine.
            self._publish_session(root, 2**22 - 5, "arrived", "/other/tree")
            return parsed

        with monkeypatch.context() as patch:
            patch.setattr(registry, "scan", scan_with_a_session_starting_after_it)
            with caplog.at_level(logging.INFO):
                churned = update_mod.referenced_install_roots()

        assert churned.complete is False, "the record that appeared may name a tree"
        assert "changed while it was read" in caplog.text, caplog.text
        assert "could not read" not in caplog.text, caplog.text
        plan = update_mod.prune_generations(keep=0, referenced=churned)
        assert plan.removed == (), plan.decisions
        notice = "\n".join(update_mod.prune_notice_lines(plan))
        assert "changed while it was read" in notice, notice
        assert "could not be read" not in notice, notice
        assert all(generation.is_dir() for generation in generations)

        # THE OTHER SHAPE, on the same store: a record that was there for the whole
        # read and did not parse is the one that earns the warning.
        caplog.clear()
        (root / RUN_DIRNAME / "corrupt.json").write_text("{ not json", encoding="utf-8")
        with caplog.at_level(logging.INFO):
            torn = update_mod.referenced_install_roots()

        assert torn.complete is False
        assert "could not read" in caplog.text, caplog.text
        assert "changed while it was read" not in caplog.text, caplog.text
        assert any(r.levelno == logging.WARNING for r in caplog.records), caplog.records

    def test_a_record_stamped_in_the_future_cannot_be_immortal(
        self, home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """MINOR 1 (review round 3): one mtime shape was aged out by NEITHER bound.

        ``age > REAPED_MAX_AGE_S`` is NEGATIVE for a stamp in the future, so the age
        rule never fires; the count rule keeps the NEWEST ``REAPED_MAX_FILES``, which
        is exactly where a future-dated file sorts. Measured on the previous head: 250
        dead records pruned, the future-dated one surviving both — a record that could
        pin the namespace to ``incomplete`` forever, by mtime alone. Restore,
        ``os.utime`` and clock skew are the plausible producers. A negative age is
        stale now, and the line says why instead of promising a retention window that
        cannot apply.
        """
        from local_operator.session.runtime import journal, registry
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME

        monkeypatch.setattr(registry, "REAPED_MAX_FILES", 1)
        _install("0.62.0")
        root = home / ".local-operator"
        directory = root / HOST_RUN_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(3):
            (directory / f"{index}.json").write_text("{}", encoding="utf-8")
        ahead = directory / "ahead.json"
        ahead.write_text("{}", encoding="utf-8")
        future = time.time() + 10 * 365 * 24 * 3600.0
        os.utime(ahead, (future, future))

        with caplog.at_level(logging.WARNING):
            removed = journal.prune_boot_records(root)

        assert removed == 4, removed
        assert not ahead.exists(), "no mtime may make a record immortal"
        assert "stamped in the future" in caplog.text, caplog.text
        assert update_mod.referenced_install_roots().complete is True

    def test_a_keyerror_shaped_record_costs_only_itself(self, home: Path) -> None:
        """MINOR 3: the shared scan rescued a narrower list than its contract says.

        ``registry.scan``'s per-entry rescue was ``(OSError, ValueError,
        TypeError)``, which covers every ``from_json`` in the tree today — and is
        one shape away from the round-1 BLOCKER rebuilt one layer down: a parser
        raising anything else walks out of the loop and is swallowed by the
        caller's outer handler, so the WHOLE namespace's records are lost rather
        than one. Measured with a ``KeyError``-raising parser: ``complete=False``
        AND ``roots=[]``, i.e. every "held by a live session" line silently gone.
        The rescue is now the same ``except Exception`` the other reader uses, and
        this pins the two halves of that contract: one bad entry costs itself, and
        it is not the record BESIDE it that goes.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord

        root = home / ".local-operator"
        self._publish_session(root, os.getpid(), "ok", "/live/tree")
        (root / RUN_DIRNAME / "zzz-bad.json").write_text("{}", encoding="utf-8")

        def _keyerror_for_the_bad_one(data: dict[str, object]) -> SessionRecord:
            if "kind" not in data:
                raise KeyError("kind")
            return SessionRecord.from_json(data)

        parsed = registry.scan(root, RUN_DIRNAME, _keyerror_for_the_bad_one, reap=False)

        assert [record.session_id for record, _state in parsed] == ["ok"]

    def test_a_late_reference_is_vetoed_and_a_failed_removal_still_withdraws(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One pass, two properties, driven by spies so no tree is ever removed.

        * DISCRIMINATING AGAINST THE BASE: a boot record published after the
          caller's ``referenced`` snapshot names generation A. The fresh census
          must keep it, so A reaches neither ``note_doomed_runtimes`` nor
          ``_remove_tree``. Before the veto A was attested and then removed.
        * PRESERVED, NOT NEW: for every other candidate whose removal fails after
          an attestation was staged, ``withdraw_involuntary_stops`` must be called
          with that attestation and ``MECHANISM_GENERATION_PRUNE``. The branch
          needs a non-empty attestation, which the census veto now makes
          unreachable with real records, so the spy supplies one. This half passes
          on the base too; it is here so the branch keeps a test.
        """
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.journal import BootRecord
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME, session_dir

        generations = [_install(f"0.55.{index}") for index in range(4)]
        late, others = generations[0], generations[1:-1]
        assert others, "precondition: at least one non-pointer candidate besides the late one"
        root = home / ".local-operator"
        session_dir(root, "kept1").mkdir(parents=True)
        referenced = update_mod.referenced_install_roots()
        registry.publish(
            BootRecord(
                pid=4243,
                session_id="kept1",
                install_root=str(late / "tools" / "local-operator"),
            ),
            root,
            HOST_RUN_DIRNAME,
        )
        attested_for: list[Path] = []
        removal_attempts: list[Path] = []
        withdrawn: list[tuple[Any, str]] = []
        staged = [("record", root)]

        def _note(tree: Path, **_kwargs: Any) -> list[tuple[Any, Path]]:
            attested_for.append(tree)
            return staged

        def _remove(tree: Path) -> bool:
            removal_attempts.append(tree)
            return False

        monkeypatch.setattr(update_mod, "note_doomed_runtimes", _note)
        monkeypatch.setattr(update_mod, "_remove_tree", _remove)
        monkeypatch.setattr(
            update_mod,
            "withdraw_involuntary_stops",
            lambda attested, *, mechanism: withdrawn.append((attested, mechanism)),
        )

        plan = update_mod.prune_generations(
            keep=0, referenced=referenced, actor=update_mod.ACTOR_PRUNE
        )

        # The veto: the late reference's tree was never attested and never touched.
        assert late not in attested_for and late not in removal_attempts, plan.decisions
        assert late.is_dir()
        assert registry.read_stop_marker(session_dir(root, "kept1")) is None
        assert any(
            decision.path == late and not decision.removed and "names it" in decision.reason
            for decision in plan.decisions
        ), plan.decisions
        # The preserved branch: every failed removal withdrew exactly what it staged.
        assert set(others) <= set(removal_attempts), "the unreferenced candidates were attempted"
        assert len(withdrawn) == len(removal_attempts)
        assert all(
            attested is staged and mechanism == update_mod.MECHANISM_GENERATION_PRUNE
            for attested, mechanism in withdrawn
        )
        assert plan.removed == ()

    def test_prune_reports_what_it_kept_and_why(self, home: Path) -> None:
        """D3: the one command whose whole job is a retention decision must explain it."""
        _install("0.52.0")
        _install("0.52.1")
        plan = update_mod.prune_generations()
        lines = update_mod.prune_lines(plan)
        text = "\n".join(lines)
        assert plan.kept, "the keeps are part of the answer"
        assert "current:" in text, text
        assert "unreferenced, but within --keep 2" in text, text
        assert all(decision.reason for decision in plan.decisions), lines

    def test_an_interrupted_flips_staging_link_is_swept(self, home: Path) -> None:
        """R-6: a ``kill -9`` between ``os.symlink`` and ``os.rename``.

        ``flip_pointer`` unlinks its own staging name in a ``finally``, which
        covers failures inside the call but not a death mid-call, and nothing
        else reclaims one — the stable root is meant to hold a closed set
        (``current``, ``bin/``, ``generations/``). Aged like every other in-flight
        artefact, so a CONCURRENT flip between its two steps is never deleted
        underneath.
        """
        generation = _install("0.52.0")
        pointer = update_mod.pointer_path()
        stale = pointer.with_name(f"{pointer.name}.tmp-999999")
        fresh = pointer.with_name(f"{pointer.name}.tmp-999998")
        # The per-write name ``flip_pointer`` stages today
        # (``atomic_files.unique_temp(..., marker="tmp")``) must keep the
        # ``current.tmp-*`` shape this sweep finds, or a killed flip leaks forever.
        stale_unique = atomic_files.unique_temp(pointer, marker="tmp")
        for link in (stale, fresh, stale_unique):
            os.symlink(generation, link)
        old = time.time() - update_mod._PARTIAL_TTL_S - 60
        for link in (stale, stale_unique):
            os.utime(link, (old, old), follow_symlinks=False)

        update_mod.prune_generations(now=time.time())
        assert not stale.exists(), "an interrupted flip left litter in the stable root"
        assert not stale_unique.is_symlink(), "a per-write staging link was not swept"
        assert fresh.is_symlink(), "a concurrent flip's staging link must survive"

    def test_a_failed_removal_is_not_summarised_as_nothing_to_remove(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Q2: the header claimed the benign arm while the rows said otherwise.

        An empty machine and a machine where every removal attempt FAILED both
        arrive at ``plan.removed == ()``, and the summary said ``nothing to
        remove`` for both — directly above rows reading ``could not be removed; it
        is still there``. On the one command whose entire job is to report a
        retention decision, that is the contradiction an operator acts on wrongly:
        "nothing to remove" reads as "this machine is already trimmed" while the
        disk is untouched. With no removals every candidate WAS attempted, so the
        two arms are exact rather than an estimate.
        """
        _skip_as_root()
        first = _install("0.52.0")
        second = _install("0.52.1")
        _install("0.52.2")  # the pointer's target: never a removal candidate
        stubborn = {_real(first), _real(second)}
        real_remove = update_mod._remove_tree

        def _refuse(path: Path) -> bool:
            # The shape a real failure has: a path the process may not delete, which
            # the write-bit retry inside ``_remove_tree`` cannot rescue either.
            return False if _real(path) in stubborn else real_remove(path)

        monkeypatch.setattr(update_mod, "_remove_tree", _refuse)
        plan = update_mod.prune_generations(keep=0)
        assert plan.removed == ()
        text = "\n".join(update_mod.prune_lines(plan))
        assert "could not be removed; it is still there" in text, text
        assert "nothing to remove" not in text, text
        assert "none could be removed" in text, text
        assert first.is_dir() and second.is_dir()

    def test_nothing_to_remove_still_says_so_when_no_removal_was_attempted(
        self, home: Path
    ) -> None:
        """The benign arm keeps its words: only a FAILED attempt changes the header."""
        _install("0.52.0")
        plan = update_mod.prune_generations()
        text = "\n".join(update_mod.prune_lines(plan))
        assert plan.removed == ()
        assert "nothing to remove" in text, text
        assert "none could be removed" not in text, text

    def test_pruning_a_machine_with_no_layout_is_a_no_op(self, home: Path) -> None:
        assert update_mod.prune_generations().removed == ()


# -- migration -----------------------------------------------------------------


class TestMigration:
    def test_the_migrated_launcher_runs_the_generation_not_the_source(
        self, home: Path, tmp_path: Path
    ) -> None:
        """R-1: a verbatim copy keeps the SOURCE tree's absolute shebang.

        Executed, not inspected — the console scripts in the fixture print the
        ``sys.prefix`` they ended up on, so this asserts WHICH INTERPRETER
        answered. Before the fix the launcher chain
        (``~/.local/bin/lop`` → ``current/bin/lop`` → ``<gen>/bin/lop``) ended at
        a script whose ``#!`` named the legacy venv, and the prefix printed here
        was the SOURCE tree — the one the host rewrites in place, which is the
        whole hazard. This test fails against that tree, which the previous
        version could not: it asserted a resolved path was a file and never ran
        anything, so a launcher pointing at a foreign interpreter passed it
        (review round 1, R-1/R-5).
        """
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        generation = update_mod.clone_into_generation(legacy)
        launcher = Path.home() / ".local" / "bin" / "lop"

        ran = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(launcher)], capture_output=True, text=True, timeout=60
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr
        reported = Path(ran.stdout.split()[-1])
        assert reported.resolve() == (generation / "tools" / "local-operator").resolve()
        assert reported.resolve() != legacy.resolve(), "the copy still ran the source tree"

    def test_the_migration_plants_the_daemon_shim(
        self, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R-2: the migrating process IS the legacy tree, so the this-process
        gate answered ``None`` and no shim was ever written — QA measured
        ``<stable>/bin/python3`` missing right after a real ``lop install
        migrate``, and every plist rendered afterwards kept naming a path inside
        the legacy venv.

        ``install_kind`` is monkeypatched because the process running this test
        is a source checkout, which deliberately never names a machine-level
        artefact (``_may_name_the_shim``, the ``_repair_refusal`` rule). A real
        migration runs from a uv-tool or pipx tree, and that is the read half
        this asserts works afterwards.
        """
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        update_mod.clone_into_generation(legacy)
        shim = update_mod.daemon_image_path()
        assert shim.is_file(), "the migration must leave the shim a plist would name"
        assert os.access(shim, os.X_OK)
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: update_mod.InstallKind.UV_TOOL)
        assert update_mod.daemon_image() == shim

    def test_the_legacy_tree_is_copied_not_moved(self, home: Path, tmp_path: Path) -> None:
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        (legacy / ".lop-source").write_text("f" * 40 + " main\n", encoding="utf-8")
        generation = update_mod.clone_into_generation(legacy)
        assert legacy.is_dir(), "the migration must not consume the install it came from"
        copied = generation / "tools" / "local-operator"
        assert (copied / ".lop-source").read_text(encoding="utf-8") == f"{'f' * 40} main\n"
        assert (copied / "pyvenv.cfg").is_file()
        assert update_mod.current_generation() == generation.resolve()
        stamp = update_mod.disk_build(copied)
        assert stamp is not None and stamp.source_ref == "f" * 40

    def test_a_migrated_generation_can_be_launched_through_the_pointer(
        self, home: Path, tmp_path: Path
    ) -> None:
        """The bug the live walkthrough found: a clone left ``<gen>/bin`` missing.

        No installer runs during a migration, so nothing creates that directory —
        and the stable launchers point THROUGH it
        (``~/.local/bin/lop -> <stable>/current/bin/lop``). Without it, migrating
        replaced a working ``lop`` with a dangling symlink while printing nothing
        but success: the unit tests passed, the copy printed, and
        ``lop --version`` said "No such file or directory".

        THIS TEST IS ABOUT THE CHAIN'S SHAPE, not about what the chain executes: it
        asserts the launcher resolves through the pointer to the generation's own
        script and that the script is a real file. The executing half — that the
        script then runs from the copy — is
        :meth:`test_the_migrated_launcher_runs_the_generation_not_the_source`, which
        reads the prefix the script reports (review round 2, R2-6).
        """
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        generation = update_mod.clone_into_generation(legacy)
        assert (generation / "bin" / "lop").is_symlink()
        assert (generation / "bin" / "local-operator").is_symlink()
        launcher = Path.home() / ".local" / "bin" / "lop"
        assert launcher.resolve() == (generation / "bin" / "lop").resolve()
        assert launcher.resolve().is_file(), "the chain must end at a real script"

    def test_a_launcher_is_never_pointed_at_a_missing_script(
        self, home: Path, tmp_path: Path
    ) -> None:
        """A dangling launcher is worse than a stale one, so the link is skipped.

        This is the guard that turns the migration bug above from silent into
        visible: the launcher that already worked is left alone rather than
        replaced with a symlink to nothing.
        """
        generation = _install("0.52.0")
        launcher = Path.home() / ".local" / "bin" / "lop"
        before = os.readlink(launcher)
        (generation / "bin" / "lop").unlink()
        written = update_mod.write_stable_launchers(generation)
        assert launcher not in written
        assert os.readlink(launcher) == before

    def test_a_tree_without_a_marker_gets_one(self, home: Path, tmp_path: Path) -> None:
        """Every finished generation carries a marker: pruning reads it."""
        legacy = tmp_path / "legacy-venv"
        _build_tree(legacy, tmp_path / "legacy-bin", "0.51.9")
        generation = update_mod.clone_into_generation(legacy)
        marker = generation / "tools" / "local-operator" / ".lop-source"
        assert marker.is_file()
        assert (
            marker.read_text(encoding="utf-8").strip()
            == f"{update_mod.SNAPSHOT_SOURCE_TOKEN} 0.51.9"
        )

    def test_a_directory_outside_the_layout_is_not_a_generation(self, home: Path) -> None:
        assert update_mod._is_generation_install(Path("/tmp/elsewhere/.venv")) is False

    def test_migrate_refuses_a_source_checkout(
        self, home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The migration copies ``sys.prefix`` and flips the machine's pointer.

        Run from a worktree venv it would aim the whole machine at a copy of a
        developer's checkout — the accident ``_repair_refusal`` already guards
        for the supervised daemons. Nothing is copied and nothing is flipped.
        """
        monkeypatch.setattr(
            update_mod, "install_kind", lambda **_k: update_mod.InstallKind.EDITABLE
        )
        assert update_mod.install_migrate_command() == 1
        # STDERR, with every sibling refusal on this surface (design review round 2,
        # D12): a refusal on stdout is filed as output by `lop install migrate | tee`.
        captured = capsys.readouterr()
        assert "refusing to migrate" in captured.err
        assert captured.out == ""
        assert not update_mod.generations_dir().exists()
        assert not update_mod.pointer_path().exists()

    def test_the_idempotent_branch_reports_rather_than_copying(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        generation = _install("0.52.0")
        monkeypatch.setattr(
            update_mod, "process_install_root", lambda: str(generation / "tools" / "local-operator")
        )
        assert update_mod._is_generation_install() is True
        assert update_mod.install_migrate_command() == 0
        assert len(list(update_mod.generations_dir().iterdir())) == 1

    def _migrating(
        self,
        home: Path,
        monkeypatch: pytest.MonkeyPatch,
        kind: "update_mod.InstallKind",
        *,
        uv: str | None,
    ) -> Path:
        """Run the real clone against a legacy tree standing in for ``sys.prefix``.

        ``install_kind`` is a double with the real keyword-only signature; the
        clone is the real one, aimed at a small ``_build_tree`` venv instead of
        the test process's own (136 MB) interpreter tree.
        """
        legacy = home / "legacy-venv"
        _build_tree(legacy, home / "legacy-bin", "0.51.9")
        real_clone = update_mod.clone_into_generation

        def kind_double(*, prefix: Any = None, executable: Any = None) -> Any:
            return kind

        monkeypatch.setattr(update_mod, "install_kind", kind_double)
        monkeypatch.setattr(update_mod, "clone_into_generation", lambda: real_clone(legacy))
        monkeypatch.setattr(update_mod.shutil, "which", lambda name, *a, **k: uv)
        return legacy

    @pytest.mark.parametrize(
        ("kind", "installer"),
        [("PIPX", "`pipx upgrade`"), ("PIP", "`pip install -U`")],
    )
    def test_migrating_pipx_or_pip_names_the_next_steps(
        self,
        home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        kind: str,
        installer: str,
    ) -> None:
        """The old installer stops moving the ``lop`` on PATH, and the daemons still
        sit on the old build: the success block says what to run, in order."""
        self._migrating(home, monkeypatch, getattr(update_mod.InstallKind, kind), uv="/bin/uv")
        assert update_mod.install_migrate_command() == 0
        out = capsys.readouterr().out
        assert f"{installer} no longer changes the `lop` on PATH" in out
        assert "`lop update`" in out
        assert out.index("`lop services restart`") < out.index("`lop refresh --all`")

    def test_migrating_pipx_without_uv_refuses_before_copying(
        self,
        home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Every later generation is built by uv; a copy that ``lop update`` cannot
        extend is worse than none, so the refusal precedes the 136 MB copy."""
        self._migrating(home, monkeypatch, update_mod.InstallKind.PIPX, uv=None)
        assert update_mod.install_migrate_command() == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "`uv` was not found" in captured.err
        assert not update_mod.generations_dir().exists()
        assert not update_mod.pointer_path().exists()

    def test_migrating_a_uv_tool_prints_no_pipx_sentence(
        self,
        home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Negative control: the advice is about pipx and pip habits, so a uv tool
        — and a uv tool without ``uv`` on PATH, which is not a refusal here —
        gets the old three lines and nothing else."""
        self._migrating(home, monkeypatch, update_mod.InstallKind.UV_TOOL, uv=None)
        assert update_mod.install_migrate_command() == 0
        out = capsys.readouterr().out
        assert "pipx" not in out
        assert "pip install" not in out
        assert "lop services restart" not in out

    def test_a_pipx_migrated_generation_may_repair_the_daemon_plists(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The refresh child asks ``_repair_refusal`` from inside the generation.

        The clone of a pipx venv has no uv receipt, so it was classified ``pip`` and
        refused because the plists still record the pipx prefix. The layout
        names the installer now, so the same call answers ``None``.
        """
        from local_operator import launchd

        pipx_home = home / "pipx-home"
        legacy = pipx_home / "venvs" / "local-operator"
        _build_tree(legacy, home / "legacy-bin", "0.51.9")
        monkeypatch.setenv("PIPX_HOME", str(pipx_home))
        generation = update_mod.clone_into_generation(legacy)
        root = generation / "tools" / "local-operator"
        plists = [Path("/Users/x/Library/LaunchAgents/com.local-operator.mobile.plist")]
        monkeypatch.setattr(update_mod, "_installed_daemon_plists", lambda: plists)
        monkeypatch.setattr(
            launchd, "load", lambda _path: {"Program": f"{legacy}/bin/Local Operator"}
        )
        monkeypatch.setattr(update_mod, "_is_editable_direct_url", lambda: False)
        monkeypatch.setattr(update_mod, "distribution", lambda _name: object())
        monkeypatch.setattr(update_mod.sys, "prefix", str(root))
        assert update_mod.install_kind() is update_mod.InstallKind.UV_TOOL
        assert update_mod._repair_refusal() is None

    def test_a_pip_venv_outside_the_layout_is_still_refused(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Negative control: only the layout earns the exemption. A hand-made venv
        whose prefix differs from the plists' must not repoint them at itself."""
        from local_operator import launchd

        venv = home / "some-venv"
        _build_tree(venv, home / "some-bin", "0.51.9")
        plists = [Path("/Users/x/Library/LaunchAgents/com.local-operator.mobile.plist")]
        monkeypatch.setattr(update_mod, "_installed_daemon_plists", lambda: plists)
        monkeypatch.setattr(
            launchd, "load", lambda _path: {"Program": "/opt/other-venv/bin/Local Operator"}
        )
        monkeypatch.setattr(update_mod, "_is_editable_direct_url", lambda: False)
        monkeypatch.setattr(update_mod, "distribution", lambda _name: object())
        monkeypatch.setattr(update_mod.sys, "prefix", str(venv))
        assert update_mod.install_kind() is update_mod.InstallKind.PIP
        assert "another installation" in (update_mod._repair_refusal() or "")


# -- status ----------------------------------------------------------------------


class TestInstallStatus:
    """The pointer states, the load label and the held line (R7-5).

    Three review rounds churned this text with no test behind it — D7 (the empty
    state explaining itself), D16 (``a new lop would load:`` shortened to ``next lop
    would load:`` so the value fits the column), D17 (a held generation named by its
    id rather than by the absolute path its record carries) — and text defended only
    by the rounds that produced it is text the next edit can silently rewrite.

    Expected lines are built with ``_field`` rather than spelled out, because the
    block's column is that helper's job: a test that re-counts the padding fails on
    a change no reader would see, and passes on the change this class exists for.
    """

    def test_an_adopted_machine_names_the_generation_it_would_load(
        self, home: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        generation = _install("0.52.0")
        assert update_mod.install_status_command() == 0
        text = capsys.readouterr().out
        current = update_mod.current_generation()
        assert current is not None
        assert current.name == generation.name
        assert (
            update_mod._field("pointer:", f"{update_mod.pointer_path()} -> {current}") in text
        ), text
        assert f"  {current.name}  <- current" in text, text

    def test_a_pointer_that_resolves_to_nothing_is_unresolved_not_absent(
        self, home: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """R6-2: a dangling pointer and a machine with no layout are two states.

        They printed identically, including while the very next line listed the
        generations that DO exist.
        """
        generation = _install("0.52.0")
        shutil.rmtree(generation)
        assert update_mod.install_status_command() == 0
        text = capsys.readouterr().out
        assert (
            update_mod._field("pointer:", f"{update_mod.pointer_path()} -> (unresolved)") in text
        ), text
        assert "no generation layout on this machine" not in text, text

    def test_a_missing_pointer_with_generations_standing_says_absent(
        self, home: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The layout question is answered by the LAYOUT, not by the pointer (R6-2)."""
        generation = _install("0.52.0")
        update_mod.pointer_path().unlink()
        assert update_mod.install_status_command() == 0
        text = capsys.readouterr().out
        assert (
            update_mod._field("pointer:", f"{update_mod.pointer_path()} -> (absent)") in text
        ), text
        assert "<- current" not in text, "no generation can be current with no pointer"
        assert f"  {generation.name}" in text, "the generations standing are still listed"

    def test_the_load_label_is_the_short_one_and_names_the_stamp(
        self, home: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """D16: the shortened label, and the single space that shortening bought."""
        generation = _install("0.52.0")
        stamp = update_mod.disk_build(generation / "tools" / "local-operator")
        assert stamp is not None, "a generation installed through the layout carries a stamp"
        assert update_mod.install_status_command() == 0
        text = capsys.readouterr().out
        assert f"next lop would load: {stamp.label()}" in text, text
        assert "a new lop would load:" not in text, text

    def test_a_held_generation_is_named_by_its_id(
        self, home: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """D17: a record names the VENV, so the record's own path would be the one
        line in this block not written in the vocabulary of the lines above it."""
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SessionRecord

        generation = _install("0.52.0")
        install_root = generation / "tools" / "local-operator"
        record = SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id="status",
            conversation_name="n",
            cwd="/",
            model_label="m",
            control_port=0,
            control_key="k",
            install_root=str(install_root),
        )
        root = Path.home() / ".local-operator"
        registry.publish(record, root=root)
        try:
            assert update_mod.install_status_command() == 0
        finally:
            registry.unpublish(record.pid, root)
        text = capsys.readouterr().out
        assert f"  held by a live session: {generation.name}" in text, text
        assert str(install_root) not in text, text

    def test_an_unknown_load_line_does_not_contradict_the_current_row(
        self, home: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """D18: a post-flip-damaged generation is reachable, and this line used to
        lie about it.

        With the pointer resolving to a generation that holds no install in it, the
        load line printed "(unknown — nothing resolves behind the pointer)" directly
        above the row marking that same generation ``<- current``. The designer
        recorded the reachability honestly and accepted the rejection because the
        clean writers cannot produce it — but the state is one ``rm -r`` away from
        anything that can, and the fix is the sentence, so the sentence is fixed.
        """
        damaged = update_mod.generations_dir() / "20260101T000000Z-damaged"
        (damaged / "tools").mkdir(parents=True)
        update_mod.flip_pointer(damaged)
        assert update_mod.install_status_command() == 0
        text = capsys.readouterr().out
        assert f"  {damaged.name}  <- current" in text, text
        assert (
            update_mod._field(
                "next lop would load:", f"(unknown — no install root under {damaged.name})"
            )
            in text
        ), text
        assert "nothing resolves behind the pointer" not in text, text


# -- snapshots -----------------------------------------------------------------


class TestSnapshotSource:
    def test_a_directory_is_used_as_it_stands(self, tmp_path: Path) -> None:
        tree = tmp_path / "tree"
        tree.mkdir()
        (tree / "pyproject.toml").write_text('[project]\nversion = "0.52.0"\n', encoding="utf-8")
        (tree / ".git").mkdir()
        snapshot = update_mod.resolve_snapshot(str(tree))
        assert snapshot.path == tree.resolve()
        assert snapshot.version == "0.52.0"
        assert snapshot.temporary is False
        assert snapshot.label == str(tree.resolve())

    def test_a_ref_is_archived_out_of_the_repository(self, tmp_path: Path) -> None:
        """The ref half of the marker is why: two builds of one version differ."""
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pyproject.toml").write_text('[project]\nversion = "0.52.0"\n', encoding="utf-8")
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@e",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@e",
        }

        def _git(*args: str) -> None:
            subprocess.run(
                ["git", "-C", str(repo), *args], check=True, env=env, capture_output=True
            )

        _git("init", "-q")
        _git("add", ".")
        _git("commit", "-qm", "one")
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        cwd = os.getcwd()
        os.chdir(repo)
        try:
            snapshot = update_mod.resolve_snapshot("HEAD")
        finally:
            os.chdir(cwd)
        assert snapshot.commit == head
        assert snapshot.ref == "HEAD"
        assert snapshot.temporary is True
        assert (snapshot.path / "pyproject.toml").is_file()
        assert snapshot.path != repo

    def test_a_value_that_is_neither_is_a_refusal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(UpdateError, match="neither a directory nor a git ref"):
            update_mod.resolve_snapshot("no-such-ref")


# -- the record's install root -------------------------------------------------


def test_the_record_names_its_install_root() -> None:
    """Additive: no PROTOCOL_VERSION bump, and an older record still loads."""
    from local_operator.session.runtime.types import PROTOCOL_VERSION, SessionRecord

    record = SessionRecord(
        pid=1,
        kind="tui",
        session_id="s",
        conversation_name="n",
        cwd="/",
        model_label="m",
        control_port=0,
        control_key="k",
        install_root="/x/tools/local-operator",
    )
    assert record.install_root == "/x/tools/local-operator"
    assert record.to_json()["install_root"] == "/x/tools/local-operator"
    without = {key: value for key, value in record.to_json().items() if key != "install_root"}
    assert SessionRecord.from_json(without).install_root == ""
    assert PROTOCOL_VERSION == 5, "an additive field must not move the wire version"


def test_referenced_roots_reads_session_and_serve_records(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pruning and the processes that publish records must agree."""
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    record = SessionRecord(
        pid=os.getpid(),
        kind="tui",
        session_id="s",
        conversation_name="n",
        cwd="/",
        model_label="m",
        control_port=0,
        control_key="k",
        install_root=str(
            home / ".local" / "share" / "lop" / "generations" / "g1" / "tools" / "local-operator"
        ),
    )
    registry.publish(record)
    try:
        roots = update_mod.referenced_install_roots()
    finally:
        registry.unpublish(record.pid)
    assert any("generations/g1" in str(path) for path in roots)


def test_referenced_roots_read_the_default_config_root_too(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-7: the ambient config root is not the machine's only one.

    ``registry.scan()`` reads ``config_dir()``, so a prune run under an isolated
    root — a QA pass, a second profile — could not see the sessions the DEFAULT
    root publishes, and their generations fell back to the count margin. Both
    roots are read now, and this is the test that would fail if the ambient one
    were read alone.
    """
    from local_operator.paths import config_dir
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    ambient = tmp_path / "ambient-config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ambient))
    assert config_dir() == ambient

    generation = _install("0.52.0")
    default_root = Path.home() / ".local-operator"
    record = SessionRecord(
        pid=os.getpid(),
        kind="tui",
        session_id="r7",
        conversation_name="n",
        cwd="/",
        model_label="m",
        control_port=0,
        control_key="k",
        install_root=str(generation / "tools" / "local-operator"),
    )
    registry.publish(record, root=default_root)
    try:
        roots = update_mod.referenced_install_roots()
    finally:
        registry.unpublish(record.pid, default_root)

    assert any(
        Path(root).resolve() == (generation / "tools" / "local-operator").resolve()
        for root in roots
    ), roots


# -- the platform gate ---------------------------------------------------------


class TestThePlatformGateOffPosix:
    """What a platform that cannot make the layout's symlinks gets instead.

    The layout is a SYMLINK CHAIN: ``current`` names a generation and each
    ``~/.local/bin/<entry>`` resolves through it, so a command on PATH follows
    whichever build is current at exec. Off POSIX a symlink needs Developer Mode
    or elevation, which is a property of the MACHINE rather than of the platform
    this test runs on — so these tests drive the gate itself
    (``generation_layout_supported`` is monkeypatched, exactly as a Windows host
    answers it) and pin the three things the refusal has to preserve: it comes
    BEFORE any work is done, it is a sentence rather than an OSError out of
    ``os.symlink``, and nothing is half-adopted.
    """

    def _refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: False)

    def test_the_install_refuses_before_the_installer_runs(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The refusal is EARLY, and that is the whole point of the gate.

        Measured shape before this: ``flip_pointer`` raised
        ``[WinError 1314] A required privilege is not held by the client`` AFTER
        a whole venv had been built and then deleted — an upgrade's expensive
        half, spent on a layout that could never finish. FakeUv is the observer
        here: it records every argv it was handed, so "uv never ran" is asserted
        rather than assumed.
        """
        self._refused(monkeypatch)
        uv = FakeUv()
        with pytest.raises(UpdateError) as refusal:
            update_mod.install_into_generation(runner=uv, version="0.52.0")
        message = str(refusal.value)
        assert "symlink" in message
        assert sys.platform in message, "the refusal must name the OS"
        assert "lop update" in message, "and the alternative"
        assert uv.calls == [], "no installer may run for a layout this platform cannot finish"
        assert not update_mod.generations_dir().exists() or not any(
            update_mod.generations_dir().iterdir()
        ), "no generation is reserved either"

    def test_the_migration_refuses_before_copying_a_tree(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The copy is 136 MB and ~4.8k files, so it is the step the gate must
        precede. ``sys.prefix`` is a real directory here (it is the test venv),
        so nothing but the gate can refuse this call."""
        self._refused(monkeypatch)
        with pytest.raises(UpdateError, match="symlink"):
            update_mod.clone_into_generation(sys.prefix)

    def test_the_migration_command_refuses_on_stderr(
        self,
        home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``lop install migrate`` speaks the same way its siblings do: the
        refusal goes to STDERR and the exit is non-zero, so `... | tee log` does
        not file a refusal as output (design review round 2, D12)."""
        self._refused(monkeypatch)
        assert update_mod.install_migrate_command() == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "symlink" in captured.err
        assert update_mod.current_generation() is None

    def test_the_upgrade_falls_through_to_the_in_place_installer(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``lop update`` must still WORK here, loudly.

        A refusal on this path would leave the update command unusable on a
        machine where ``uv tool install --force`` works today, so the uv-tool
        branch is skipped and the in-place installer runs instead — with a
        warning naming the reason. That is the documented degradation; the
        alternative (a launcher that needs no symlink) is a design decision, not
        something this gate can improvise.
        """
        self._refused(monkeypatch)
        ran: list[list[str]] = []

        def fake_installer(argv: list[str], *, executable: str | None = None) -> int:
            ran.append(argv)
            return 0

        monkeypatch.setattr(update_mod, "_run_installer", fake_installer)
        records = caplogged(monkeypatch)
        result = update_mod.perform_upgrade(
            target="0.52.0",
            kind=update_mod.InstallKind.UV_TOOL,
            prefix=str(Path.home() / "tool"),
            executable=sys.executable,
        )
        assert result == "0.52.0"
        assert ran, "the in-place installer is what runs instead"
        assert "uv" in ran[0][0] or ran[0][0].endswith("uv")
        assert not any(update_mod.generations_dir().glob("0.52*")), "no generation was built"
        assert any(
            record.levelno == logging.DEBUG and "generation layout" in record.getMessage()
            for record in records
        ), [record.getMessage() for record in records]

    def test_the_daemon_shim_is_never_planted_without_a_supervisor(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shim is ``#!/bin/sh``, and nothing off POSIX can execute that.

        The generation was ALREADY built here (a real one, through the normal
        path) so the only thing refusing is the platform: an explicitly passed
        ``generation`` must not get a file written for it either, which is the
        arm that used to bypass the gate.
        """
        generation = _install("0.52.0")
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: False)
        shim = update_mod.daemon_image_path()
        shim.unlink(missing_ok=True)
        assert update_mod.daemon_image() is None
        assert update_mod.ensure_daemon_image(generation) is None
        assert not shim.exists()


def caplogged(monkeypatch: pytest.MonkeyPatch) -> list[logging.LogRecord]:
    """Capture this module's log records without pytest's ``caplog`` fixture.

    ``caplog`` sets the level on the root logger, and ``update``'s logger is a
    child of it — but the assertions here are about the level ``perform_upgrade``
    logs a degraded path at, so it is worth capturing the records themselves and
    reading their level rather than relying on the global setting. DEBUG is kept
    because a platform without the generation layout records the fall-through
    there (the update is about to run).
    """
    records: list[logging.LogRecord] = []

    class _Grab(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Grab()
    logger = logging.getLogger("local_operator.update")
    logger.addHandler(handler)
    monkeypatch.setattr(logger, "level", logging.DEBUG)
    monkeypatch.setattr(logger, "propagate", False)
    return records


class TestThePointerLinkType:
    def test_the_pointer_is_created_as_a_directory_link(self, home: Path) -> None:
        """``target_is_directory`` decides the link's TYPE on Windows, and the
        target here is a generation ROOT.

        It is accepted and ignored on POSIX, so macOS/Linux behaviour is
        unchanged — but the evidence for that claim is the flip below still
        producing a resolver-visible link, not the absence of a signature change.
        The kwarg is asserted directly because the flag's ABSENCE is invisible on
        this host: a file link to a directory would pass every test here and fail
        every read on Windows.
        """
        generation = update_mod.generations_dir() / "g1"
        generation.mkdir(parents=True)
        calls: list[dict[str, object]] = []
        real_symlink = os.symlink

        def recording_symlink(src: object, dst: object, **kwargs: object) -> None:
            calls.append({"src": src, "dst": dst, **kwargs})
            real_symlink(src, dst, **kwargs)  # type: ignore[arg-type]

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(update_mod.os, "symlink", recording_symlink)
            update_mod.flip_pointer(generation)

        assert calls and calls[0]["target_is_directory"] is True
        # POSIX behaviour itself is unchanged: the pointer still resolves.
        assert update_mod.current_generation() == generation.resolve()


class TestTheGenerationBinDirectory:
    def test_uv_is_aimed_at_the_platforms_script_directory(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``UV_TOOL_BIN_DIR`` is where uv writes the console scripts.

        Its hardcoded ``bin`` was the only spelling in the module that disagreed
        with the three helpers beside it, so a Windows generation would have had
        its ``Scripts/<name>.exe`` launchers — and every reader of the layout
        would have looked in ``Scripts`` and found nothing.
        """
        generation = update_mod.generations_dir() / "g1"
        monkeypatch.setattr(update_mod, "_interpreter_dir", lambda: "Scripts")
        env = update_mod._generation_env(generation)
        assert env["UV_TOOL_BIN_DIR"] == str(generation / "Scripts")
        assert env["UV_TOOL_DIR"] == str(generation / "tools")

    def test_the_posix_spelling_is_unchanged(self, home: Path) -> None:
        """The macOS/Linux half of the same change, pinned: this is the value
        every existing generation on the operator's machine was built with."""
        generation = update_mod.generations_dir() / "g1"
        assert update_mod._generation_env(generation)["UV_TOOL_BIN_DIR"] == str(generation / "bin")
