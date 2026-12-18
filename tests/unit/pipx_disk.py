"""A pipx-shaped install on disk, for the tests that read "the build a fresh ``lop`` would load".

pipx and pip upgrade IN PLACE: there is no generation pointer, and the tree a running
process imports from is the tree the next ``lop`` loads. The shape worth faking is
therefore small — a venv whose ``site-packages`` carries one ``local-operator``
dist-info — and the readers (``update.disk_build``, ``update.build_marker_age_s``)
are left REAL, so a regression in how they find that tree fails these tests instead
of passing against a stub.
"""

from __future__ import annotations

import os
import sys
import time
from importlib.metadata import Distribution, PackageNotFoundError
from pathlib import Path

import pytest

from local_operator import update as update_mod


def make_pipx_tree(root: Path, version: str, *, age_s: float = 3600.0) -> Path:
    """A venv at ``root`` whose dist-info says ``version`` and was written ``age_s`` ago.

    The dist-info DIRECTORY's mtime is the one ``build_marker_age_s`` reads, so it is
    the one aged: an installer that rewrote site-packages seconds ago is the settle
    window's whole subject.
    """
    site = root / "lib" / "python3.12" / "site-packages"
    dist = site / f"local_operator-{version}.dist-info"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
        encoding="utf-8",
    )
    stamp = time.time() - age_s
    os.utime(dist, (stamp, stamp))
    return root


def rewrite_pipx_tree(root: Path, version: str, *, age_s: float = 3600.0) -> None:
    """``pip install -U``: the old dist-info goes, a new one is written in its place."""
    for old in root.glob("lib/python*/site-packages/local_operator-*.dist-info"):
        for child in old.iterdir():
            child.unlink()
        old.rmdir()
    make_pipx_tree(root, version, age_s=age_s)


def run_as_pipx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tree: Path) -> None:
    """Make this process look like the interpreter of ``tree``, with no pointer.

    ``HOME`` is redirected so ``stable_root()`` names an empty directory (no ``current``
    symlink), ``sys.prefix`` names the tree, and the running interpreter's own
    metadata (what ``build_marker_age_s`` reads through ``distribution``) is the tree's
    too — which is what a real pipx process sees, since its ``sys.path`` is that tree.
    """
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOP_INSTALL_ROOT", raising=False)
    monkeypatch.delenv("LOP_BUILD_PREFIX", raising=False)
    monkeypatch.setattr(sys, "prefix", str(tree))
    monkeypatch.setattr(
        update_mod,
        "install_kind",
        lambda **_k: update_mod.InstallKind.PIPX,
    )

    def _running_distribution(name: str) -> Distribution:
        found = update_mod._distribution_at(tree)
        if found is None:
            raise PackageNotFoundError(name)
        return found

    monkeypatch.setattr(update_mod, "distribution", _running_distribution)
