"""An import that fails because the install is gone, against one that is a real bug.

The e2e cell (``tests/e2e/test_runtime_refresh_e2e.py``) proves the whole move on a
real install. What it cannot show is the other half: with the install in place, a
missing module must still be reported by its own name.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

from local_operator import loaded_tree

MOVING = "This session is moving."


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An importable throwaway package, and a watch on its install."""
    root = tmp_path / "gone_probe"
    root.mkdir()
    (root / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    importlib.import_module("gone_probe")
    watch = loaded_tree.watch(
        (root / "__init__.py",), can_move=lambda: True, moving=MOVING, missing="Reinstall."
    )
    yield root, watch
    for name in [name for name in sys.modules if name.startswith("gone_probe")]:
        del sys.modules[name]


@pytest.mark.parametrize("module", ["gone_probe.absent", "local_operator.no_such_module"])
def test_a_module_missing_from_a_present_install_keeps_its_own_name(package, module) -> None:
    """THE NEGATIVE CONTROL: a packaging mistake is never reported as a move."""
    _root, watch = package
    with pytest.raises(ModuleNotFoundError) as raised:
        importlib.import_module(module)
    assert type(raised.value) is ModuleNotFoundError
    assert str(raised.value) == f"No module named {module!r}"
    assert not watch.needed and not loaded_tree.import_failed()


@pytest.mark.parametrize("statement", ["import gone_probe.absent", "from gone_probe import absent"])
def test_both_import_forms_say_the_session_is_moving(package, statement) -> None:
    """The second form is the one Python would rewrite to "cannot import name"."""
    root, watch = package
    shutil.rmtree(root)
    with pytest.raises(loaded_tree.LoadedTreeGone) as raised:
        exec(statement, {})  # noqa: S102 — the statement form is what is under test
    assert str(raised.value) == MOVING
    assert watch.needed == "gone_probe.absent" and loaded_tree.import_failed()


def test_an_optional_top_level_package_still_reads_as_not_installed(package) -> None:
    root, watch = package
    shutil.rmtree(root)
    assert importlib.util.find_spec("no_such_top_level_package") is None
    assert not watch.needed


def test_a_submodule_probe_on_a_gone_tree_raises_too(package) -> None:
    """F5 (review round 1): ``find_spec`` is not only called by real imports.

    Capability probes (``mobile.library``'s ``is_available``) call it expecting
    ``None``; on a gone tree the finder raises for the submodule probe, so those
    callers must read the exception as absent.
    """
    root, watch = package
    shutil.rmtree(root)
    with pytest.raises(loaded_tree.LoadedTreeGone):
        importlib.util.find_spec("gone_probe.absent")
