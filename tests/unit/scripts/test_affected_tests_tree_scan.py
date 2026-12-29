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

import ast
import sys
import textwrap
import time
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
        pytest.param(["local_operator/tools/notes.md"], id="non-python-product-file"),
    ],
)
def test_changes_no_scan_reads_select_no_scanner(real_scanners: Path, paths: list[str]) -> None:
    sel = affected_tests.select(real_scanners, paths)
    assert sel.tree_scans == ()
    # (A `.md` under tools/ may still select a test that names `tools/` in a
    # path literal: that is the data-as-text rule, not this one.)
    assert not [r for r in sel.reasons.values() if r.startswith("tree-scan")]
    if paths != ["local_operator/tools/notes.md"]:
        assert REASON_SURFACES not in sel.targets
        assert NOTIFICATION_ISOLATION not in sel.targets


def test_a_test_change_selects_the_scanners_of_the_test_tree(real_scanners: Path) -> None:
    sel = affected_tests.select(real_scanners, ["tests/unit/other/test_other.py"])
    assert sel.reasons[NOTIFICATION_ISOLATION] == "tree-scan guard (scans tests/)"
    assert sel.tree_scans == (NOTIFICATION_ISOLATION,)  # not the product-only scanner


_HELPER = """
def list_tests(root, sub="unit"):
    return [p for p in (root / "tests" / sub).rglob("*.py")]
"""


@pytest.mark.parametrize(
    ("body", "selected"),
    [
        ("from scripts import lister\n\ndef test_c():\n    assert lister.list_tests(ROOT)\n", True),
        (
            "from scripts.lister import (  # noqa\n    list_tests as ls,\n)\n\n"
            "def test_c():\n    assert ls(root=ROOT)\n",
            True,
        ),
        # Another directory, and the test's own scratch tree.
        ("from scripts.lister import list_tests\n\nX = list_tests(ROOT, 'e2e')\n", False),
        (
            "from scripts.lister import list_tests\n\n"
            "def test_c(tmp_path):\n    list_tests(tmp_path)\n",
            False,
        ),
        (
            "from scripts.lister import list_tests\n\ndef test_c(some):\n    list_tests(some)\n",
            False,
        ),
    ],
    ids=["module", "alias-keyword", "other-directory", "tmp", "unresolved"],
)
def test_a_scan_inside_an_imported_helper_is_read_with_the_callers_arguments(
    tmp_path: Path, body: str, selected: bool
) -> None:
    # The shape #5680's gate missed: the counting test spells no scan of tests/.
    counter = "tests/unit/scripts/test_counter.py"
    head = "from pathlib import Path\n\nROOT = Path(__file__).resolve().parents[3]\n"
    root = _tree(tmp_path, {"scripts/lister.py": _HELPER, counter: head + body})
    changed = ["tests/unit/other/test_other.py"]
    assert affected_tests.tree_scan_tests(root, changed) == ([counter] if selected else [])
    assert (counter in affected_tests.select(root, changed).tree_scans) is selected


def test_an_unparseable_scanner_is_selected_for_every_root(tmp_path: Path) -> None:
    broken = "tests/unit/test_broken.py"
    root = _tree(tmp_path, {broken: "for p in ROOT.rglob('*.py'):\n"})
    for changed in ("local_operator/other.py", "tests/unit/other/test_other.py"):
        assert affected_tests.tree_scan_tests(root, [changed]) == [broken]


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
        "an unresolved *.py root, read as any of local_operator/, scripts/, tests/",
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


# --- review round 1 on #5042: Python scans that do not spell `*.py` ---------
#
# Each shape reads product Python without a `*.py` pattern. At a2026b271 all
# four were dropped by the detector AND passed by the text ratchet. `hits` must
# select it, `miss` must not; `place` is the reason's place.
_ANY = "an unresolved *.py root, read as any of local_operator/, scripts/, tests/"
_PY_SCANS_WITHOUT_A_PY_PATTERN = {
    "any-file-walk-filtering-py-suffix": (
        """
        def test_scan(product_root):
            for p in product_root.rglob("*"):
                if p.suffix == ".py":
                    p.read_text()
        """,
        ["local_operator/tools/builtin.py", "scripts/tool.py"],
        "local_operator/tools/notes.md",
        _ANY,
    ),
    "helper-root-glob-endswith-py": (
        """
        from tests.unit.helpers import PRODUCT
        def test_scan():
            for p in PRODUCT.glob("**/*"):
                if str(p).endswith(".py"):
                    p.read_text()
        """,
        ["local_operator/tools/builtin.py", "scripts/tool.py"],
        "local_operator/tools/notes.md",
        _ANY,
    ),
    "bare-walk-from-os": (
        """
        from os import walk
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[3]
        def test_scan():
            for top, _dirs, names in walk(ROOT / "local_operator"):
                assert all(n.endswith(".py") for n in names) or True
        """,
        ["local_operator/tools/builtin.py"],
        "scripts/tool.py",
        "local_operator/",
    ),
    "pkgutil-walk-packages-importing-each": (
        """
        import importlib
        import pkgutil
        import local_operator
        def test_scan():
            for info in pkgutil.walk_packages(local_operator.__path__, "local_operator."):
                importlib.import_module(info.name)
        """,
        ["local_operator/tools/builtin.py"],
        "scripts/tool.py",
        "local_operator/",
    ),
}


@pytest.mark.parametrize("shape", sorted(_PY_SCANS_WITHOUT_A_PY_PATTERN))
def test_a_python_scan_without_a_py_pattern_is_selected(tmp_path: Path, shape: str) -> None:
    body, hits, miss, place = _PY_SCANS_WITHOUT_A_PY_PATTERN[shape]
    new = "tests/unit/fresh/test_new_scanner.py"
    root = _tree(tmp_path, {new: textwrap.dedent(body)})
    for hit in hits:
        sel = affected_tests.select(root, [hit])
        assert sel.reasons.get(new) == f"tree-scan guard (scans {place})", hit
        assert sel.tree_scans == (new,)
    assert new not in affected_tests.select(root, [miss]).targets
    # Placed, so the ratchet has nothing to report.
    assert affected_tests.tree_scan_audit(new, textwrap.dedent(body), root) == []


@pytest.mark.parametrize("shape", sorted(_PY_SCANS_WITHOUT_A_PY_PATTERN))
def test_the_ratchet_flags_each_python_scan_the_detector_misplaces(
    tmp_path: Path, shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ratchet audits the detector's own scan list, so a scan it fails to
    place (simulated: every directory evaluates to benchmarks/) is REPORTED, never
    passed because its spelling is not `rglob("*.py")`."""
    body = textwrap.dedent(_PY_SCANS_WITHOUT_A_PY_PATTERN[shape][0])
    new = "tests/unit/fresh/test_new_scanner.py"
    root = _tree(tmp_path, {new: body})
    elsewhere = {"benchmarks"}
    monkeypatch.setattr(affected_tests._TreeScans, "places", lambda self, expr, hops=8: elsewhere)
    assert affected_tests.select(root, ["local_operator/tools/builtin.py"]).tree_scans == ()
    flagged = affected_tests.tree_scan_audit(new, body, root)
    assert [place for _line, _api, place in flagged] == ["benchmarks"]


def test_a_local_walk_helper_and_ast_walk_are_not_scans(tmp_path: Path) -> None:
    body = textwrap.dedent("""
        from ast import walk as ast_walk
        from ast import walk
        import ast
        def walk_tree(x):
            return x
        def test_t():
            tree = ast.parse("import os")
            assert list(walk(tree)) and list(ast_walk(tree))
            assert walk_tree(".py")
        """)
    new = "tests/unit/fresh/test_t.py"
    root = _tree(tmp_path, {new: body})
    assert affected_tests.select(root, ["local_operator/tools/builtin.py"]).tree_scans == ()
    assert affected_tests.tree_scan_audit(new, body, root) == []


GUIDES = "tests/unit/guides/test_guides.py"


def test_a_skill_markdown_change_selects_the_guides_scan_of_md_beside_py(tmp_path: Path) -> None:
    """m1: one loop scans `*.py` AND `*.md` from an unresolved root; the
    detector failed it closed for `.py` but dropped `.md`, so a SKILL.md edit
    with a dangling `guide://` reference never selected test_guides.py."""
    root = _tree(tmp_path, {GUIDES: (REPO_ROOT / GUIDES).read_text(encoding="utf-8")})
    skill = "local_operator/skills/builtin/browser-qa/SKILL.md"
    sel = affected_tests.select(root, [skill])
    assert sel.reasons.get(GUIDES) == f"tree-scan guard (scans {_ANY})"
    assert GUIDES in sel.tree_scans
    # Narrow still: a docs/ markdown change is not under a product root.
    assert GUIDES not in affected_tests.select(root, ["docs/guide.md"]).targets


def test_an_unresolved_scan_of_only_non_python_files_is_still_dropped(tmp_path: Path) -> None:
    body = textwrap.dedent("""
        def test_t(somewhere):
            assert not list(somewhere.glob("*.json"))
            assert "x.py"
        """)
    root = _tree(tmp_path, {"tests/unit/fresh/test_t.py": body})
    sel = affected_tests.select(root, ["local_operator/tools/builtin.py", "local_operator/a.json"])
    assert sel.tree_scans == ()


def test_the_ratchet_checks_each_scan_call_not_each_file(tmp_path: Path) -> None:
    """m2: one placed scan used to exempt the whole file."""
    body = textwrap.dedent("""
        from pathlib import Path
        REPO = Path(__file__).resolve().parents[3]
        def test_product():
            assert list((REPO / "local_operator").rglob("*.py"))
        def test_elsewhere():
            assert list((REPO / "benchmarks" / "e2e").rglob("*.py"))
        """)
    new = "tests/unit/fresh/test_t.py"
    root = _tree(tmp_path, {new: body})
    assert affected_tests.select(root, ["local_operator/other.py"]).tree_scans == (new,)
    assert affected_tests.tree_scan_audit(new, body, root) == [(7, "rglob", "benchmarks/e2e")]


@pytest.mark.parametrize(
    ("root_expr", "scanner"),
    [
        pytest.param("Path(pwd.getpwuid(os.getuid()).pw_dir) / 'w'", False, id="pw_dir"),
        pytest.param("Path.home() / 'w'", False, id="home"),
        pytest.param("Path(os.environ['OSWORLD_INPUTS_ROOT'])", False, id="environ-item"),
        pytest.param(
            "Path(os.environ.get('OSWORLD_INPUTS_ROOT', Path.home() / 'w'))",
            False,
            id="environ-get-home-default",
        ),
        pytest.param("Path(os.getenv('X') or '/srv/w')", False, id="getenv-absolute"),
        pytest.param(
            "Path(os.environ.get('ROOT', REPO / 'scripts'))", True, id="environ-get-product-default"
        ),
    ],
)
def test_machine_roots_are_outside_the_product(
    tmp_path: Path, root_expr: str, scanner: bool
) -> None:
    """m3: the osworld tests read a checkout under the user's home (or an env
    override), never the repository; an env override whose DEFAULT is a
    product root is still a product scanner."""
    body = (
        "import os\nimport pwd\nfrom pathlib import Path\n"
        "REPO = Path(__file__).resolve().parents[3]\n"
        f"def test_t():\n    root = {root_expr}\n    assert list(root.rglob('*.py'))\n"
    )
    new = "tests/unit/fresh/test_t.py"
    root = _tree(tmp_path, {new: body})
    sel = affected_tests.select(root, ["scripts/affected_tests.py"])
    assert sel.tree_scans == ((new,) if scanner else ())
    assert affected_tests.tree_scan_audit(new, body, root) == []


# --- N3 (review round 2 on #5042): filters the detector could not see --------
#
# Each walk's root is unresolved (an imported helper constant) and its `.py`
# filter is spelled where f1e7b3544 did not look: a module constant, or a
# same-file caller of the function that walks. Each was dropped (`None, []`).
# A filter in an imported predicate or another file's caller is still unseen:
# `test_the_unseen_walks_in_tests_unit_are_pinned` counts those walks.
_PY_CONSTANT = 'from tests.unit.helpers import PRODUCT\nPY = ".py"\n'
_CLASSIFIED_PY_FILTERS = {
    "constant-suffix-eq": _PY_CONSTANT + textwrap.dedent("""
        def test_scan():
            for p in PRODUCT.rglob("*"):
                if p.suffix == PY:
                    p.read_text()
        """),
    "constant-endswith": _PY_CONSTANT + textwrap.dedent("""
        def test_scan():
            assert [p for p in PRODUCT.glob("**/*") if str(p).endswith(PY)]
        """),
    "constant-fstring-pattern": _PY_CONSTANT + textwrap.dedent("""
        def test_scan():
            assert list(PRODUCT.rglob(f"*{PY}"))
        """),
    "constant-concat-pattern": _PY_CONSTANT + textwrap.dedent("""
        def test_scan():
            assert list(PRODUCT.rglob("*" + PY))
        """),
    "filter-in-the-caller": textwrap.dedent("""
        from tests.unit.helpers import PRODUCT
        def _files(root):
            return list(root.rglob("*"))
        def test_scan():
            for p in _files(PRODUCT):
                if p.suffix == ".py":
                    p.read_text()
        """),
}


@pytest.mark.parametrize("shape", sorted(_CLASSIFIED_PY_FILTERS))
def test_a_py_filter_through_a_constant_or_a_caller_is_a_python_scan(
    tmp_path: Path, shape: str
) -> None:
    body = _CLASSIFIED_PY_FILTERS[shape]
    new = "tests/unit/fresh/test_new_scanner.py"
    root = _tree(tmp_path, {new: body})
    for hit in ("local_operator/tools/builtin.py", "scripts/tool.py"):
        sel = affected_tests.select(root, [hit])
        assert sel.reasons.get(new) == f"tree-scan guard (scans {_ANY})", hit
        assert sel.tree_scans == (new,)
    # Classified as `*.py`, not merely failed closed as any file: a product
    # markdown change is not one it reads.
    assert new not in affected_tests.select(root, ["local_operator/tools/notes.md"]).targets
    assert affected_tests.tree_scan_audit(new, body, root) == []


# --- what the `+` fold must not read (N3 delta check on 8e738746b) -----------
#
# A `+` of lists or tuples is no string: 8e738746b folded `("*.py",) +
# ("*.md",)` into the one pattern "*.py*.md", which matches no file, so these
# scans of local_operator/ (selected at f1e7b3544, the pattern unread as `*`)
# stopped being selected.
_SEQUENCE_JOINS = {
    "tuple-join-constant": """
        import local_operator
        from pathlib import Path
        PKG = Path(local_operator.__file__).parent
        PATTERNS = ("*.py",) + ("*.md",)
        def test_scan():
            for pattern in PATTERNS:
                for p in PKG.rglob(pattern):
                    p.read_text()
        """,
    "list-join-loop": """
        import local_operator
        from pathlib import Path
        PKG = Path(local_operator.__file__).parent
        def test_scan():
            for pattern in ["*.py"] + ["*.md"]:
                for p in PKG.rglob(pattern):
                    p.read_text()
        """,
}


@pytest.mark.parametrize("shape", sorted(_SEQUENCE_JOINS))
def test_a_list_or_tuple_join_is_not_folded_into_one_pattern(tmp_path: Path, shape: str) -> None:
    new = "tests/unit/fresh/test_new_scanner.py"
    root = _tree(tmp_path, {new: textwrap.dedent(_SEQUENCE_JOINS[shape])})
    sel = affected_tests.select(root, ["local_operator/tools/builtin.py"])
    assert sel.reasons.get(new) == "tree-scan guard (scans local_operator/)"
    assert sel.tree_scans == (new,)


def test_a_string_loop_variable_still_folds(tmp_path: Path) -> None:
    """The loop target is an ELEMENT of `(PY, ".md")`, a string: the guard
    above must not read it as the tuple itself."""
    body = _PY_CONSTANT + textwrap.dedent("""
        def test_scan():
            for ext in (PY, ".md"):
                assert list(PRODUCT.rglob("*" + ext))
        """)
    rel = "tests/unit/fresh/test_new_scanner.py"
    (scan,) = affected_tests._TreeScans(rel, ast.parse(body), tmp_path).scans()
    assert sorted(glob for _places, glob in scan.entries) == ["*.md", "*.py"]


def test_a_fold_past_its_limit_falls_back_fast(tmp_path: Path) -> None:
    """8 values doubled three times is 8**8 strings (past 1 GiB at
    8e738746b): past `_FOLD_LIMIT` the pattern is unread, so it keeps `*`."""
    bindings = "".join(f'A = "{i}"\n' for i in range(8))
    body = (
        "from tests.unit.helpers import ROOT\n"
        + bindings
        + "B = A + A\nC = B + B\nD = C + C\n"
        + "def test_scan():\n    assert list(ROOT.rglob(D))\n"
    )
    rel = "tests/unit/fresh/test_new_scanner.py"
    started = time.monotonic()
    scans = affected_tests._TreeScans(rel, ast.parse(body), tmp_path).scans()
    assert time.monotonic() - started < 1.0
    assert [scan.entries for scan in scans] == [((frozenset({affected_tests._UNRESOLVED}), "*"),)]
    # At the limit (8 x 8 = 64) the fold is still read.
    tree = ast.parse(bindings + "B = A + A\n")
    last = tree.body[-1]
    assert isinstance(last, ast.Assign)
    folded = affected_tests._TreeScans(rel, tree, tmp_path)._strings(last.value)
    assert folded is not None and len(folded) == affected_tests._FOLD_LIMIT


# --- the ratchet over the real tree -------------------------------------------

#: Python scans (`tree_scan_audit`: per CALL, on the detector's own scan list)
#: the detector places outside the product, as `(file, place)`, each reviewed.
#: A new entry needs the same review: a scanner the detector misplaces would
#: otherwise never be selected by a product change.
_REVIEWED_NON_PRODUCT = {
    (
        "tests/unit/evaluation/adapters/osworld/test_dependencies.py",
        "benchmarks/osworld_v2_adapter/src/evaluation_examples",
    ): "the vendored OSWorld task corpus",
    (
        "tests/unit/tui/test_host_speed_settings_rendered.py",
        "test-artifacts/tui-proof",
    ): "its own rendered SVG/JSON proof artifacts",
}


def test_every_python_tree_scan_in_tests_unit_is_placed_or_reviewed() -> None:
    root = REPO_ROOT.resolve()
    unplaced: set[tuple[str, str]] = set()
    for rel in affected_tests._unit_test_files(root):
        text = (root / rel).read_text(encoding="utf-8")
        for _line, _api, place in affected_tests.tree_scan_audit(rel, text, root):
            unplaced.add((rel, place))
    # Equality, so a reviewed entry that starts being placed (or is deleted)
    # is removed here rather than silently exempting its replacement.
    assert sorted(unplaced) == sorted(_REVIEWED_NON_PRODUCT)


#: Walks (scan calls) the detector drops unseen: an unresolved root, no `.py`
#: filter it can see, an open name pattern (`*`). A `.py` filter in an imported
#: predicate or another file's caller would make one a product scanner (see
#: the section comment in scripts/affected_tests.py). Counted 2026-12-10.
#: 415 -> 416 after main's #5035: tests/unit/network/test_mesh_send_queue.py
#: `self.root.rglob("audit.jsonl*")` reads the test's own isolated config root
#: (a tmp dir), not product code -- checked, so re-pinned rather than selected.
#: 416 -> 417 after #5091 (e55b77911b70):
#: tests/unit/server/test_desktop_vault_onboarding.py's `return scandir(path)`
#: is the monkeypatch fallback in `test_unreadable_vault_directory_is_not_absent`.
#: The endpoint only calls the patch for `tmp_path / "vault"`, which raises
#: `PermissionError` before the fallback; it never scans product files.
#: 417 -> 418 after #5103 (4f6823c3cb54):
#: tests/unit/harness/test_guard_artifact_handoff.py:220's `folder.iterdir()`
#: asserts that only `results.txt` remains in the synthetic child's scratchpad
#: receipts directory under `tmp_path`; it does not scan product files.
#: 418 -> 424 after #5108: six `iterdir()` calls in
#: tests/unit/harness_import/test_antigravity.py use `isolated` from conftest.py.
#: Lines 84, 168, 497 and 587 walk `tmp_path/config` or its `sessions` directory;
#: lines 136 and 549 walk synthetic journal directories under `tmp_path/home`.
#: The seventh call, in tests/unit/tools/test_harness_import_tool.py, resolves
#: through its same-file `import_home` fixture and is already placed outside the repo.
#: 424 -> 431 after #5106: tests/unit/harness_import/test_api.py:143,147
#: glob `tmp_path/config/sessions` before and after preview. In the same test
#: package, test_chatgpt.py:68,129 iterate the staged archive inbox under
#: `tmp_path/config/imports/inbox/chatgpt` to check source immutability;
#: lines 361, 393 and 458 iterate `tmp_path/config/sessions` to check target
#: creation. All seven calls use the isolated config, not product sources.
#: 431 -> 435 after #5107: tests/unit/harness_import/test_opencode.py:508,799,
#: 916,1017 iterate `config / "sessions"` to check imported targets. In each
#: case `config` comes from `staged(isolated)` and is `tmp_path / "config"`.
#: 435 -> 437 after #5109: tests/unit/tools/test_harness_import_tool.py:1115,1180
#: walk `root.rglob("*")` before and after import to check input immutability.
#: `root` is the synthetic `.claude` under `import_home`'s tmp_path, not product code.
#: 437 -> 438 after converging with main's #5116 (6d8f419c0579):
#: tests/unit/test_disk_pressure.py:1903 uses `shape.rglob("*")` to count entries
#: left after injected removal faults. `shape` is a synthetic `target/` under
#: `fx.root` (`tmp_path`), not product code.
#: 438 -> 439 after #5120 (85f7aebcf48d):
#: tests/unit/vault_agent/test_guided_enrollment.py:335 uses
#: `guided.hwm.parent.glob(f".{trust.HWM_NAME}.*.tmp")` to check temp-file cleanup.
#: `guided.hwm.parent` is `tmp_path / "config" / "vault"` via the `config_dir`
#: fixture, not product code.
#: 439 -> 441 after #5179 (280c579e8b95): tests/unit/session/test_memory_privacy.py
#: checks the transcript under `tmp_path/sessions/feedback-session` (433) and
#: `.local-operator/memory` under `isolate_environment`'s temporary HOME (565).
#: 441 -> 442 after #5183 (fba71cba4864): tests/unit/harness_import/test_discovery.py:244
#: calls `os.listdir` in `_denied` to verify directory permissions only on mock
#: stores under `tmp_path/home` or import inboxes under `tmp_path/config`.
#: 442 -> 446 after #5185 (4b70c228963e): tests/unit/harness_import/test_grokbot.py
#: reads imported session files (320,381) or checks for no targets (398,674).
#: All four walks stay under the `isolated` fixture's `tmp_path/config/sessions`.
#: 446 -> 448 after #5194 (d7b3289344e8, 2026-12-13):
#: tests/unit/guardrails/test_delete_review_context.py's
#: `test_exported_paths_and_pipeline_flags_keep_one_fixed_program` (347) and
#: `test_second_output_cannot_restore_generic_approval` (518) use `iterdir()`
#: to check that the scratchpad is empty. The `ctx` fixture sets
#: `LOCAL_OPERATOR_SCRATCHPAD` to a synthetic directory under `tmp_path/home`,
#: so neither call scans product files.
#: 448 -> 449 after #5213 (3f53a397f92b, 2026-12-13):
#: tests/unit/harness_import/test_pagination.py:337 calls `os.listdir` in
#: `_denied` to verify directory permissions only on mock harness directories
#: under `tmp_path/home` (lines 899, 984, 1006), never scanning product code.
#: 449 -> 452 after #5295 (546f714a1105, 2026-12-14):
#: tests/unit/harness_import/test_antigravity_titles.py (lines 74, 79) and
#: tests/unit/harness_import/test_sidebar_titles.py (line 152) call `iterdir()`
#: only on synthetic `tmp_path` fixture/config directories, never scanning
#: product code.
#: 452 -> 453 after #5322 (dcc7297810, 2026-12-15):
#: tests/unit/session/test_deep_search.py (line 67) calls `iterdir()` only on
#: a synthetic `tmp_path` directory (`path.parent`), never scanning product code.
#: 453 -> 454 after #5158 (2026-12-16):
#: tests/unit/scripts/test_affected_isolated.py (line 665) calls
#: `os.listdir(rig.iso)` to assert the isolation root holds only `home` and `tmp`.
#: `rig.iso` is `Rig.iso = str(tmp_path / "iso")`, a synthetic directory the
#: detector cannot place through the attribute; it never scans product code.
#: The file's other three walks (846, 968, 1011) are already placed outside the repo.
#: 454 -> 459 after #5410 (98145ea918, 2026-12-17):
#: tests/unit/network/test_windows_file_pull.py:107,125,138,152 call `iterdir()`
#: on `link.part.parent`, the synthetic `tmp_path/viewer/network/staging/files`
#: from `_Loopback(tmp_path)`. Line 304 checks the held guard in `path.parent`:
#: the rename callback receives `target` under `tmp_path/cache/store`. None of
#: these five walks scans product code.
#: 459 -> 460 after #5423 (bc04dc9a66, 2026-12-17):
#: tests/unit/secrets/test_transfer_inbox.py:257 calls
#: `store.path.parent.glob(store.path.name + "*")` to check for secret spills
#: in the SQLite database and its sidecars. The `store` fixture in conftest.py
#: puts `store.db` under `tmp_path/config/secrets`, never in product code.
#: 460 -> 470 after #5417 (2026-12-17):
#: tests/unit/session/test_delegated_retention.py:4279,4342,4393,4411,4449,
#: 4788,4824,4865,4871,4872 call `rglob("*")` or `iterdir()` on synthetic
#: scratchpad directories (`pad`, `dirty_pad`, `pad35`, `pad_dirty`, `pad26`,
#: `pad8`) created under `tmp_path` to backdate mtimes or assert emptiness.
#: None of these ten walks scans product code.
#: 470 -> 471 after #5424 (2026-12-17):
#: tests/unit/secrets/test_audit.py:495 calls
#: `secrets_dir.glob("audit-archive-*.jsonl.*")` on `tmp_path/secrets` to
#: verify rotated audit archive naming, never scanning product code.
#: 471 -> 472 after #5446 (6ff0695d92d, 2026-12-18):
#: tests/unit/session/test_delegated_retention.py removed 4 `iterdir()`
#: assertions and added 5 `rglob("*")` mtime-backdating walks (net +1,
#: 28 -> 29, including `_settled_late_signal_pad:4990` and `_age_pad:5082`)
#: on synthetic `tmp_path` scratchpad directories, never scanning product code.
#: 472 -> 471 after #5464 (d298f160d4a, 2026-12-19):
#: tests/unit/guardrails/test_delete_review_context.py removed 1 `iterdir()`
#: check on `Path(ctx.env["LOCAL_OPERATOR_SCRATCHPAD"])` when dropping
#: `test_second_output_cannot_restore_generic_approval` (net -1, 2 -> 1).
#: 471 -> 478 after #5510 (35873ec4642, 2026-12-19):
#: tests/unit/network/test_mesh_file_put.py:78,83,176,374 and
#: tests/unit/network/test_mesh_file_put_guards.py:243,310,311 call `iterdir()`
#: on the receiver's `files.staging_root(...)` and the sender's
#: `network/staging/files-out` clone directory (78, 83, 310, 311), or on the
#: session pad's `received/` directory (176, 374, 243). Every root hangs off
#: `Path(server.root)`, which the `devices` fixture builds under the test's own
#: `tmp_path` (`tmp_path/a` or `tmp_path/b`; `serve_shaped_relay` asserts
#: `server.root == root`), never scanning product code. No other PR since #5464
#: changed the count: the remaining walk-line moves are pure shifts of counted walks.
#: 478 -> 479 after #5478 (2026-12-19):
#: tests/unit/test_update.py:7164 calls `iterdir()` on the dist-info that
#: `tests.unit.pipx_disk.make_pipx_tree` builds under `tmp_path / "venv"`, to
#: empty it before `rmdir()` (a missing dist-info is no answer), never scanning
#: product code.
#: 479 -> 480 after #5544 (04a4b2c5800, 2026-12-20):
#: tests/unit/test_install_health_and_rescue.py:623 calls `iterdir()` on
#: `update_mod.generations_dir()` to check that only the good generation remains.
#: `isolated_home` sets HOME to `tmp_path`, so `stable_root()` expands `~` there,
#: never scanning product code.
#: 480 -> 490 for #5543 (2026-12-20):
#: tests/unit/network/test_mesh_file_agent_tool.py:133 calls `iterdir()` to
#: check staging cleanup in `tmp_path/{a,b}/network/staging/files` (`devices`
#: roots both relays under `tmp_path`). Line 267 checks for leftover files in
#: `tmp_path/b/sessions/req000000001/scratchpad/pulled/device-a` after a repull.
#: tests/unit/tools/test_sessions_file_ops.py:259,269,354,424,436 check that
#: refusals leave the `pull_files` pad empty with `iterdir()` on
#: `tmp_path/config/sessions/000000000001/scratchpad`. Line 301 checks the
#: sibling `tmp_path/config/sessions/000000000002` is untouched; 321 and 339
#: check for stray files in `pad/pulled/laptop-1` and `pad/pulled/laptop`,
#: respectively, after name collisions. None of these walks scans product code.
#: 490 -> 492 after #5557 and #5558 (2026-12-21):
#: tests/unit/network/test_exact_id_past_catalog_cap.py:84 uses `rglob("*")`
#: in `_age` to date files in a seeded `sessions/<id>` under the temporary
#: owner's root. tests/unit/tools/test_project_tool.py:1454 wraps `scandir`
#: on `tmp_path / "projects"` to inject a stat denial for one duplicate name
#: candidate during resolution. Neither walk scans product code.
#: 492 -> 493 after #5564 (816839777c, 2026-12-21):
#: tests/unit/harness_import/test_linked_children.py:395 uses `iterdir()` in
#: `_assert_drift_rejected` to check that only accepted imports wrote sessions.
#: Both callers use the `isolated` fixture, so the walk covers only
#: `tmp_path/config/sessions`, never product code.
#: 493 -> 494 after #5619 (623bd29a136, 2026-12-22):
#: tests/unit/guardrails/test_windows_guard_review.py:144 calls `hostpath.glob` on a
#: synthetic UNC path (`\\server.example\share\x\*`) to check that a missing share
#: returns nothing. The walk never touches product code.
#: 494 -> 502 after #5620 (407f05d155e, 2026-12-22):
#: tests/unit/test_windows_install.py lines 210, 215, 250, 428, 479, 542 and 592 walk the fake
#: install trees built by Machine(tmp_path) (self.root/stable/bin under tmp_path), and
#: tests/unit/hub_sync/test_skill_windows_junctions.py:64 walks `inside` under the test's
#: tmp_path/profile. None of these scans product code.
#: 502 -> 503 after #5653 (32698a13a84, 2026-12-22):
#: tests/unit/vault_agent/test_v21_enroll_and_cli.py:380 walks `config_dir.rglob("*")`
#: under the test's `tmp_path` to confirm the client secret is never written to disk;
#: it never scans product code.
#: 503 -> 504 with #5654 (2026-12-22): tests/unit/tools/test_heavy_line_and_lane.py:592
#: lists `lease_env / "queue"` to check that the line is empty after a queued command
#: ran. The `lease_env` fixture puts it under `tmp_path/cfg`, never product code.
#: 504 -> 507 with #5692 (2026-12-23), all under the test's `tmp_path`, to confirm that a
#: shared credential is never written to disk: tests/unit/vault_agent/test_auto.py:743
#: lists `ready / "vault"`; tests/unit/vault_agent/test_clickfree_homes.py:104 walks the
#: two made-up homes and :107 lists one home's `vault`. None scans product code.
#: 507 -> 509 with #5710 (2026-12-23): tests/unit/server/test_desktop_vault_onboarding.py:903
#: and tests/unit/vault_agent/test_auto.py:1136 list one made-up home's `vault` folder, under
#: `tmp_path`, to check what a failed setup leaves there. Neither scans product code.
#: 509 -> 513 with PR #5721: the forge git tests walk fixture folders under tmp_path /
#: the test rig's home (test_forge_git.py rglob/glob, test_forge_git_http.py rglob and
#: test_forge_node_env.py iterdir); none scans product code.
#: 513 -> 514 with PR #5724: test_forge_requests_real_link.py walks its two-relay fixture
#: folders under tmp_path; it never scans product code.
#: 514 -> 516 for the GitHub forge tests: test_forge_github_git.py and
#: test_forge_two_forges.py walk fixture folders under tmp_path.
#: 516 -> 519 with the disk-bounds tests: two rglob("*") walks over the temporary
#: quarantine/jobs fixture folders in test_forge_git.py and one over jobs.jobs_dir in
#: test_forge_jobs.py. None scans product code.
#: 519 -> 525 with #5715 (2026-12-23): six test-only walks under the tests' own `tmp_path`
#: roots: test_tree_move_destination.py, test_tree_move_e2e.py and
#: test_tree_move_guarantees.py list `network/staging`; two sites in
#: test_tree_move_source.py list one session folder; test_tree_move_nested.py lists a
#: subagent folder to set its times. None scans product code.
#: 525 -> 528 with #5714 (2026-12-23): three test-only walks in
#: tests/unit/network/test_workset_move_e2e.py — the session folder under the test
#: relay's tmp root (:587, :603, both ``source.iterdir()``) and the staging folder
#: under tmp_path (:781, ``root.rglob("*")``), to compare what a refused move left
#: behind. None scans product code.
#: 528 -> 536 with #5785 (2026-12-24): eight test-only walks in the Windows rollback
#: tests of tests/unit/test_windows_install.py — five ``(stable / "swap").iterdir()``
#: calls to find the accepted attempt and three ``install.bin.iterdir()`` calls
#: listing the test's own launchers (:938, :948, :982, :1017, :1035, :1056, :1081,
#: :1091). Every path is under that test's tmp_path PlainInstall tree; none scans
#: product code.
#: 536 -> 539 with PR #5907 (2026-12-26, operator key-agent carry-over): all
#: three walks are in tests/unit/test_update_keyagent_carryover.py — :171
#: rglob("*") snapshots a synthetic helper bundle built under tmp_path, and
#: :343/:345 list generations_dir() / rglob(ATTEMPT_NAME) under an isolated
#: tmp_path LOCAL_OPERATOR_CONFIG_DIR. None scans product code.
#: 539 -> 541 with PR #6056 (2026-12-29): two test-only walks in
#: tests/unit/tools/test_bash_heavy_queue_spill.py (:108, :343) list
#: `lease_env / "queue"` under tmp_path/cfg to confirm the queue is empty after a
#: queued command; neither scans product code.
_UNSEEN_WALKS = 541


def test_the_unseen_walks_in_tests_unit_are_pinned() -> None:
    root, unseen = REPO_ROOT.resolve(), 0
    for rel in affected_tests._unit_test_files(root):
        source = (root / rel).read_text(encoding="utf-8")
        if affected_tests._TREE_SCAN_HINT.search(source):
            for scan in affected_tests._TreeScans(rel, ast.parse(source), root).scans():
                unseen += not scan.python and any(
                    affected_tests._UNRESOLVED in places and glob.endswith("*")
                    for places, glob in scan.entries
                )
    assert unseen == _UNSEEN_WALKS, (
        f"{unseen} unresolved-root walks with no visible .py filter, pinned at "
        f"{_UNSEEN_WALKS}: a new such walk needs someone to check whether it scans "
        "product code (then select it or re-pin); a removed one just re-pins"
    )


@pytest.mark.parametrize(
    ("rel", "changed", "place"),
    [
        (REASON_SURFACES, "local_operator/tools/builtin.py", "local_operator/"),
        (NOTIFICATION_ISOLATION, "scripts/affected_tests.py", "scripts/"),
        # This file: `_UNSEEN_WALKS` counts the test tree (#5680).
        (
            "tests/unit/scripts/test_affected_tests_tree_scan.py",
            "tests/unit/session/runtime/test_registry.py",
            "tests/unit/",
        ),
    ],
)
def test_the_missed_gates_are_detected_on_the_real_tree(rel: str, changed: str, place: str) -> None:
    root = REPO_ROOT.resolve()
    scans = affected_tests._index(rel, (root / rel).read_text(encoding="utf-8"), root)[2]
    hit = affected_tests._tree_scan_hit(scans, [changed])
    assert hit is not None and affected_tests._describe_place(hit) == place
