"""Test helpers must CLOSE the sqlite connections they open.

Why: ``with sqlite3.connect(path) as conn:`` reads like a scoped open but is
not one -- the connection's context manager only commits or rolls back; it
never closes. And CPython's ``sqlite3.Connection`` sits in a reference cycle
with its own statement cache, so an unclosed one keeps the database file and
its WAL sidecars open until a generation-2 garbage collection. Across an xdist
worker those descriptors pile up (the ``[fd-leak]`` reporter in the root
conftest named ``team_bridge/test_body_turn_e2e.py`` +346 and
``team_bridge/test_screening_status.py`` +290 in full-suite run 45360774846),
which is the headroom ``select.select`` loses at fd 1024.

The spelling used instead is ``with closing(sqlite3.connect(path)) as conn,
conn:`` -- ``closing`` closes, the inner ``conn`` keeps the commit-on-success
semantics the bare form had.

Scope: the files this rule has been applied to. Other test files still use the
bare form; add a file here when converting it, so it cannot regress.
"""

from __future__ import annotations

import ast
import gc
import sqlite3
import sys
import warnings
from pathlib import Path

from tests.fd_probe import open_fds_on

REPO = Path(__file__).resolve().parents[2]

CONVERTED = (
    "tests/unit/analytics/test_session_daily_rollup.py",
    "tests/unit/analytics/test_session_report_equivalence.py",
    "tests/unit/analytics/test_stream_recording.py",
    "tests/unit/secrets/test_roundtrip.py",
    "tests/unit/secrets/test_tamper.py",
    "tests/unit/team_bridge/test_attachments.py",
    "tests/unit/team_bridge/test_batch_screening.py",
    "tests/unit/team_bridge/test_body_turn_e2e.py",
    "tests/unit/team_bridge/test_card_body.py",
    "tests/unit/team_bridge/test_card_handoff_idempotency.py",
    "tests/unit/team_bridge/test_conversation_delivery.py",
    "tests/unit/team_bridge/test_conversation_ref_migration.py",
    "tests/unit/team_bridge/test_every_hold_discardable.py",
    "tests/unit/team_bridge/test_hold_release.py",
    "tests/unit/team_bridge/test_holds_triage_release_path.py",
    "tests/unit/team_bridge/test_multi_frame_turn.py",
    "tests/unit/team_bridge/test_privacy_pass.py",
    "tests/unit/team_bridge/test_read_context.py",
    "tests/unit/team_bridge/test_routed_delivery.py",
    "tests/unit/team_bridge/test_screening.py",
    "tests/unit/team_bridge/test_screening_chain.py",
    "tests/unit/team_bridge/test_screening_status.py",
    "tests/unit/team_bridge/test_wake_every_message.py",
)


def _bare_with_lines(source: str) -> list[int]:
    """Return 1-based line numbers of bare ``sqlite3.connect(...)`` ``with`` items.

    AST-based so multiline parenthesized ``with (...)``, multi-item ``with a, b:``,
    ``import sqlite3 as <alias>``, and ``from sqlite3 import connect [as <alias>]``
    are all caught without false positives on ``closing(sqlite3.connect(...))``.
    """
    tree = ast.parse(source)
    mod_aliases: set[str] = {"sqlite3"}
    fn_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sqlite3":
                    mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
            for alias in node.names:
                if alias.name == "connect":
                    fn_aliases.add(alias.asname or alias.name)

    def _is_sqlite_connect(expr: ast.expr) -> bool:
        if not isinstance(expr, ast.Call):
            return False
        func = expr.func
        if isinstance(func, ast.Attribute) and func.attr == "connect":
            return isinstance(func.value, ast.Name) and func.value.id in mod_aliases
        return isinstance(func, ast.Name) and func.id in fn_aliases

    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if _is_sqlite_connect(item.context_expr):
                    lines.append(item.context_expr.lineno)
    return sorted(lines)


def test_converted_files_never_use_the_non_closing_with_form() -> None:
    offenders = [
        f"{relative}:{number}"
        for relative in CONVERTED
        for number in _bare_with_lines((REPO / relative).read_text(encoding="utf-8"))
    ]
    assert offenders == [], (
        "`with sqlite3.connect(...) as conn` commits but never closes; use "
        "`with closing(sqlite3.connect(...)) as conn, conn:` instead: " + ", ".join(offenders)
    )


def test_ast_guard_catches_multiline_multi_item_and_aliased_forms() -> None:
    sample = (
        "import sqlite3 as sq\n"
        "from contextlib import closing\n"
        "from sqlite3 import connect as open_db\n"
        "with closing(sq.connect(':memory:')) as ok, ok:\n"
        "    pass\n"
        "with (\n"
        "    sq.connect(':memory:') as a,\n"
        "):\n"
        "    pass\n"
        "with closing(sq.connect(':memory:')) as b, open_db(':memory:') as c:\n"
        "    pass\n"
    )
    assert _bare_with_lines(sample) == [7, 10]


def test_the_bare_with_form_really_leaves_the_descriptor_open(tmp_path: Path) -> None:
    """Negative control: the rule above guards a real leak, not a style."""
    database = tmp_path / "probe.sqlite3"
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        # Descriptors on THIS database only: a process-wide count moves with
        # other threads' fds and failed CI as ``assert 19 == 18`` (run
        # 45381339350; see tests/fd_probe.py).
        assert open_fds_on([database]) == 0
        # Why record warnings here: since CPython 3.13 an unclosed
        # ``sqlite3.Connection`` emits ``ResourceWarning`` with
        # ``source=<the connection>`` when it is finalized. pytest records
        # warnings per test, and that recorded WarningMessage keeps the
        # connection -- and its descriptor -- alive after ``gc.collect()``,
        # so the final count read 1 on Python 3.13 (full-suite run
        # 45394265593, ``test (3.13, 4)``). 3.12 emits no such warning, which
        # is why it never reproduced locally. Recording locally lets us drop
        # that reference ourselves before the final count.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            with sqlite3.connect(database) as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS t (x)")
            del conn
            assert open_fds_on([database]) == 1
            gc.collect()
            if sys.version_info >= (3, 13):
                # Extra proof the bare form leaks: the interpreter itself
                # reports the connection was never closed.
                assert any(
                    issubclass(w.category, ResourceWarning)
                    and isinstance(w.source, sqlite3.Connection)
                    for w in caught
                ), [str(w.message) for w in caught]
            caught.clear()
        gc.collect()
        assert open_fds_on([database]) == 0
    finally:
        if was_enabled:
            gc.enable()
