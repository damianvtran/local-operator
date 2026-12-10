"""``scripts/affected_tests.py``: the TREE-SCAN guards ride along with product changes.

A unit test that scans a product root (``(ROOT / "local_operator").rglob("*.py")``)
and asserts a shape over every file breaks when ANY file under that root changes,
yet imports and names none of them, so the import/name/text rules never selected
it. Two merge gates went red on exactly that after a green ``make test-affected``:
``tests/unit/test_notification_isolation.py`` on #5024 (a ``scripts/`` change) and
``tests/unit/network/test_reason_surfaces.py`` on #5026 (a ``tools/builtin.py``
change). These cases pin the detection that now selects them, its narrowing, its
fail-closed default, and a ratchet over the real tree.

The regression cases copy the REAL scanner files into a synthetic tree, so a
rewrite of how either spells its scan is still exercised here. The real
``test_reason_surfaces.py`` now NAMES ``local_operator/tools/builtin.py`` in its
ledger (so the data-as-text rule reaches it for that one file); its escape class
is a module the ledger does not name yet, which only the scan reaches, so the
real-file case changes such a module and a replica of its scan pins builtin.py.
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import pytest

from scripts import affected_tests

REPO_ROOT = Path(__file__).resolve().parents[3]

REASON_SURFACES = "tests/unit/network/test_reason_surfaces.py"
NOTIFICATION_ISOLATION = "tests/unit/test_notification_isolation.py"

#: The product and non-product files every synthetic tree carries.
_BASE_FILES = {
    "local_operator/__init__.py": "",
    "local_operator/other.py": "X = 1\n",
    "local_operator/tools/__init__.py": "",
    "local_operator/tools/builtin.py": "def tool(): pass\n",
    "local_operator/tools/fresh_surface.py": "def read(x): return x.reason\n",
    "local_operator/tools/notes.md": "# notes\n",
    "scripts/__init__.py": "",
    "scripts/affected_tests.py": "pass\n",
    "docs/guide.md": "# docs\n",
    "tests/unit/other/test_other.py": "def test_o(): pass\n",
}


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, body in {**_BASE_FILES, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return root


@pytest.fixture(autouse=True)
def _no_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real guard list names files these trees lack; the tree-scan rule
    is independent of it, and `tree_scans` excludes guard entries anyway."""
    monkeypatch.setattr(affected_tests, "GUARD_TESTS", ())


@pytest.fixture
def real_scanners(tmp_path: Path) -> Path:
    return _tree(
        tmp_path,
        {
            rel: (REPO_ROOT / rel).read_text(encoding="utf-8")
            for rel in (REASON_SURFACES, NOTIFICATION_ISOLATION)
        },
    )


#: `test_reason_surfaces.py`'s scan, as it spells it (`_ROOT` at module level,
#: the walk inside a test), WITHOUT the ledger rows that name builtin.py.
_REASON_SURFACES_SCAN = """
import local_operator
from pathlib import Path

_ROOT = Path(local_operator.__file__).parent


def test_every_reason_read_is_declared():
    for path in sorted(_ROOT.rglob("*.py")):
        assert ".reason" not in path.read_text() or True
"""


def test_a_builtin_change_selects_the_scanner_that_5026_missed(tmp_path: Path) -> None:
    root = _tree(tmp_path, {REASON_SURFACES: _REASON_SURFACES_SCAN})
    sel = affected_tests.select(root, ["local_operator/tools/builtin.py"])
    assert REASON_SURFACES in sel.targets
    assert sel.reasons[REASON_SURFACES] == "tree-scan guard (scans local_operator/)"
    assert sel.tree_scans == (REASON_SURFACES,)


def test_a_new_product_module_selects_the_real_reason_surfaces_scanner(real_scanners: Path) -> None:
    # The real file names builtin.py, but not a module that starts reading
    # `.reason` today: only its scan reaches that change.
    sel = affected_tests.select(real_scanners, ["local_operator/tools/fresh_surface.py"])
    assert REASON_SURFACES in sel.targets
    assert sel.reasons[REASON_SURFACES] == "tree-scan guard (scans local_operator/)"
    assert REASON_SURFACES in sel.tree_scans


def test_a_scripts_change_selects_the_scanner_that_5024_missed(real_scanners: Path) -> None:
    sel = affected_tests.select(real_scanners, ["scripts/affected_tests.py"])
    assert NOTIFICATION_ISOLATION in sel.targets
    # It also scans local_operator/ and tests/e2e; the reason names the place
    # the changed path is actually under.
    assert sel.reasons[NOTIFICATION_ISOLATION] == "tree-scan guard (scans scripts/)"
    # Narrow: test_reason_surfaces scans local_operator/ only.
    assert REASON_SURFACES not in sel.targets
    assert sel.tree_scans == (NOTIFICATION_ISOLATION,)


@pytest.mark.parametrize(
    "paths",
    [
        pytest.param(["docs/guide.md"], id="docs-only"),
        pytest.param(["tests/unit/other/test_other.py"], id="test-only"),
        pytest.param(["local_operator/tools/notes.md"], id="non-python-product-file"),
    ],
)
def test_docs_and_test_only_changes_select_no_scanner(
    real_scanners: Path, paths: list[str]
) -> None:
    sel = affected_tests.select(real_scanners, paths)
    assert sel.tree_scans == ()
    # (A `.md` under tools/ may still select a test that names `tools/` in a
    # path literal: that is the data-as-text rule, not this one.)
    assert not [r for r in sel.reasons.values() if r.startswith("tree-scan")]
    if paths != ["local_operator/tools/notes.md"]:
        assert REASON_SURFACES not in sel.targets
        assert NOTIFICATION_ISOLATION not in sel.targets


def test_a_root_conftest_change_selects_every_product_scanner(real_scanners: Path) -> None:
    sel = affected_tests.select(real_scanners, ["tests/conftest.py"])
    assert sel.tree_scans == (REASON_SURFACES, NOTIFICATION_ISOLATION)


def test_a_changed_scanner_keeps_its_changed_test_reason(real_scanners: Path) -> None:
    sel = affected_tests.select(real_scanners, [REASON_SURFACES, "local_operator/other.py"])
    assert sel.reasons[REASON_SURFACES] == "changed test file"
    assert REASON_SURFACES in sel.tree_scans, "still counted: the rule reached it too"


# A NEW scanner is picked up with no list edit. Each shape is a spelling found
# on the tree (or the trap the shared `ci_scope` evaluator falls into); `hit` is
# a path that must select it and `miss` one that must not.
_SCANNERS = {
    "literal-root": (
        """
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[3]
        def test_scan():
            for path in (ROOT / "local_operator").rglob("*.py"):
                path.read_text()
        """,
        "local_operator/other.py",
        "scripts/affected_tests.py",
        "local_operator/",
    ),
    "module-file-subpackage": (
        """
        from pathlib import Path
        import local_operator.tools
        def test_scan():
            for path in Path(local_operator.tools.__file__).parent.glob("*.py"):
                path.read_text()
        """,
        "local_operator/tools/builtin.py",
        "local_operator/other.py",
        "local_operator/tools/",
    ),
    "os-walk-filtering-py": (
        """
        import os
        from pathlib import Path
        SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts")
        def test_scan():
            for top, _dirs, names in os.walk(SCRIPTS):
                assert all(n for n in names if n.endswith(".py"))
        """,
        "scripts/affected_tests.py",
        "local_operator/other.py",
        "scripts/",
    ),
    "loop-over-roots": (
        """
        from pathlib import Path
        REPO = Path(__file__).resolve().parents[3]
        STAGES = (REPO / "tests" / "e2e", REPO / "scripts")
        def _population(stages=None):
            for stage in STAGES if stages is None else stages:
                yield from stage.rglob("*.py")
        def test_scan():
            assert list(_population()) is not None
        """,
        "scripts/affected_tests.py",
        "local_operator/other.py",
        "scripts/",
    ),
    "per-function-binding": (
        # `ci_scope`'s evaluator maps `root` to its FIRST binding in the file
        # (tests/), which would place the second scan outside the product.
        """
        from pathlib import Path
        REPO = Path(__file__).resolve().parents[3]
        def test_tests_tree():
            root = REPO / "tests"
            assert list(root.rglob("*.py"))
        def test_product_tree():
            root = REPO / "local_operator"
            assert list(root.rglob("*.py"))
        """,
        "local_operator/other.py",
        "docs/guide.md",
        "local_operator/",
    ),
    "unresolved-fixture-fails-closed": (
        """
        def test_scan(product_root):
            assert list(product_root.rglob("*.py"))
        """,
        "scripts/affected_tests.py",
        "local_operator/tools/notes.md",
        "an unresolved *.py root, read as local_operator/ and scripts/",
    ),
}


@pytest.mark.parametrize("shape", sorted(_SCANNERS))
def test_a_new_scanner_is_detected_without_a_list_edit(tmp_path: Path, shape: str) -> None:
    body, hit, miss, place = _SCANNERS[shape]
    new = "tests/unit/fresh/test_new_scanner.py"
    root = _tree(tmp_path, {new: textwrap.dedent(body)})
    sel = affected_tests.select(root, [hit])
    assert sel.reasons.get(new) == f"tree-scan guard (scans {place})"
    assert sel.tree_scans == (new,)
    assert new not in affected_tests.select(root, [miss]).targets


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "def test_t(tmp_path):\n    assert not list(tmp_path.rglob('*.py'))\n", id="tmp_path"
        ),
        pytest.param(
            "from pathlib import Path\n"
            "def test_t():\n"
            "    assert list((Path(__file__).parent).rglob('*.py'))\n",
            id="its-own-test-dir",
        ),
        pytest.param(
            "def test_t(somewhere):\n    assert list(somewhere.iterdir())\n",
            id="unresolved-any-file-walk",
        ),
        pytest.param(
            "import ast\ndef test_t():\n    assert list(ast.walk(ast.parse('x = 1')))\n",
            id="ast-walk",
        ),
    ],
)
def test_scans_outside_the_product_are_not_tree_scan_guards(tmp_path: Path, body: str) -> None:
    root = _tree(tmp_path, {"tests/unit/fresh/test_t.py": body})
    sel = affected_tests.select(root, ["local_operator/other.py", "scripts/affected_tests.py"])
    assert sel.tree_scans == ()


def test_the_evidence_and_listing_name_the_tree_scan_count(
    real_scanners: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sel = affected_tests.select(real_scanners, ["local_operator/tools/fresh_surface.py"])
    md = affected_tests.evidence_markdown(
        base="a" * 40,
        head="b" * 40,
        selection=sel,
        command=["pytest"],
        rc=0,
        counts={"passed": 1},
        wall=1.0,
    )
    assert "(guards included: 0/0; tree-scan guards: 2)" in md
    rc = affected_tests.main(
        [
            "--root",
            str(real_scanners),
            "--python",
            sys.executable,
            "local_operator/tools/fresh_surface.py",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "(tree-scan guards: 2)" in out
    assert f"{REASON_SURFACES}  # tree-scan guard (scans local_operator/)" in out


# --- the ratchet over the real tree -------------------------------------------

#: A crude, independent net: the spelling the interim workaround grepped for
#: (`rglob("*.py")`, `glob("**/*.py")`), plus the one-level `glob("*.py")`.
_PY_SCAN_TEXT = re.compile(r"""\.r?glob\(\s*(['"])(?:\*\*/)?\*\.py\1""")

#: Unit tests the net flags whose scans the detector places OUTSIDE the
#: product, each reviewed. A new entry needs the same review: a scanner the
#: detector misplaces would otherwise never be selected by a product change.
_REVIEWED_NON_PRODUCT = {
    "tests/unit/evaluation/adapters/osworld/test_dependencies.py": "benchmarks/osworld_v2_adapter/",
    "tests/unit/scripts/test_affected_tests_tree_scan.py": "source text inside fixture strings",
    "tests/unit/test_ci_scope_scoping.py": "the scan is source text inside a fixture string",
    "tests/unit/tools/test_ask_tool.py": "tests/",
    # `Path(__file__).parent.parent.parent` is tests/, so this scans
    # tests/local_operator/tui, which does not exist (the guard is vacuous;
    # reported, out of scope here).
    "tests/unit/tui/test_liveness_reader.py": "tests/local_operator/tui (missing)",
}


def test_every_python_tree_scan_in_tests_unit_is_placed_or_reviewed() -> None:
    root = REPO_ROOT.resolve()
    unplaced: list[str] = []
    for rel in affected_tests._unit_test_files(root):
        text = (root / rel).read_text(encoding="utf-8")
        if not _PY_SCAN_TEXT.search(text):
            continue
        _imports, _literals, scans = affected_tests._index(rel, text, root)
        if not scans:
            unplaced.append(rel)
    # Equality, so a reviewed entry that starts being placed (or is deleted)
    # is removed here rather than silently exempting its replacement.
    assert sorted(unplaced) == sorted(_REVIEWED_NON_PRODUCT)


@pytest.mark.parametrize(
    ("rel", "changed", "place"),
    [
        (REASON_SURFACES, "local_operator/tools/builtin.py", "local_operator/"),
        (NOTIFICATION_ISOLATION, "scripts/affected_tests.py", "scripts/"),
    ],
)
def test_the_two_missed_gates_are_detected_on_the_real_tree(
    rel: str, changed: str, place: str
) -> None:
    root = REPO_ROOT.resolve()
    scans = affected_tests._index(rel, (root / rel).read_text(encoding="utf-8"), root)[2]
    hit = affected_tests._tree_scan_hit(scans, [changed])
    assert hit is not None and affected_tests._describe_place(hit) == place
