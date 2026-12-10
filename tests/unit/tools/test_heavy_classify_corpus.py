"""The heavy classifier against main's recorded verdicts (PR #5057, release owner).

``data/heavy_classify_corpus.json`` holds every command string the heavy-lease
test files classify (recorded through ``is_heavy`` while they ran, minus
inputs over 8 KiB and ``tmp_path``-bound ones, which their own tests cover),
every Wave 1/2/3/4 review repro (``w2r-``, ``w2sec-``, ``w3r-``, ``w4r-``), the
light shapes pinned in each round (``w2l-``, ``w3l-``), the round 4 here-string
checks (``w4h-``) and the node2 sightings. Rows
added later are appended with main's verdict computed the same way; existing
values are never re-recorded. Each entry carries
the verdict of main ``eb9e399a8`` ("heavy"/"light" and its reason), frozen
once with ``cwd`` an empty directory. This test never imports main's code: it
compares the live classifier with those recorded values, so a later change
that turns a heavy command light shows up here as an unexplained diff.

Regenerate main's values (the command list stays as committed) with::

    D=$(mktemp -d) && git archive eb9e399a8 local_operator | tar -x -C "$D" && \\
      .venv/bin/python tests/unit/tools/test_heavy_classify_corpus.py --main-root "$D"
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from local_operator import heavy_lease

CORPUS = Path(__file__).parent / "data" / "heavy_classify_corpus.json"

#: Heavy on main, light here, each with the allowlisted shape that makes it so.
#: Anything else that turns light fails the test. Round 3 (release owner's
#: minimal rule): only a line that is ONE allowlisted command with its
#: heredoc and nothing else, or ONE `make` dry run, is light. Back to main's
#: heavy verdict, for a follow-up: an inert neighbour (`cat >/dev/null <<EOF…;
#: echo DATA_OK`, `echo start; make -n test && echo done`), a second data or
#: git stage (`git add -A && git commit -F -`, `cat | gh`, `cat | head | tail`,
#: `base64 | wc`), a substitution (`git commit -m "$(cat <<EOF…)"`), a write
#: (`cat > notes.md`) and an env prefix (`LC_ALL=C grep`).
EXPECTED_HEAVY_TO_LIGHT = {
    # One `make` dry run, alone (_lone_make_dry_run).
    "w2l-make-n": "make dry run alone",
    "t-520a49ca25": "make dry run alone",
    "t-533bffce06": "make dry run alone",
    "t-73f1b5096f": "make dry run alone",
    "t-aa1fbbc7d9": "make dry run alone",
    "t-b77209c4f3": "make dry run alone",
    "t-c2ba5f06cb": "make dry run alone",
    "t-c77782167a": "make dry run alone",
    "t-d51b75275f": "make dry run alone",
    # One allowlisted command with its heredoc (_scan_line, _lone_role): the
    # three node2 sightings first.
    "w2l-sighting-gh-comment": "lone gh pr comment --body-file -",
    "w2l-sighting-python-data": "lone python3 - (no spawn token)",
    "w2l-sighting-git-commit-F": "lone git commit -F -",
    "t-3bc11545d9": "lone git tag -F -",
    "w2l-gh-api": "lone gh api --input -",
    "w2l-grep-c": "lone grep",
    "t-80909bb721": "lone grep",
    # Round 3 shapes: output to /dev/null and fd duplications, a double-quoted
    # plain variable in a gh word. Not here any more (round 4): plain
    # `$NAME`/`${NAME}` in an UNQUOTED body (w3l-git-unquoted-plain-vars), back
    # to main's heavy verdict: only a quoted static delimiter strips a body.
    "w3l-gh-null-dup": "lone gh, >/dev/null 2>&1",
    "w3l-gh-quoted-var": 'lone gh, "$PR"',
    "w3l-make-n-null-dup": "make dry run alone, >/dev/null 2>&1",
    "w3l-make-n-stderr-null": "make dry run alone, 2>/dev/null",
}

#: Light on main, heavy here, by design. Not here any more: `cat <<EOF |
#: python3 -` with a spawning body (t-c71f22f749) is a pipeline, so its body
#: is kept and read as shell lines, main's light verdict; the spawn scan
#: covers a lone interpreter only.
EXPECTED_LIGHT_TO_HEAVY = {
    # An interpreter reading a heredoc that spawns processes (release owner).
    "t-3376d37644": "python heredoc spawning a process",
    "t-90ddaa213f": "python heredoc spawning a process",
    "t-e2c9ab19bb": "python heredoc spawning a process",
    "t-7b7e607d7d": "python heredoc spawning a process",
    "t-3437b8e8bc": "perl heredoc spawning a process",
    "t-bc2cd38b56": "node heredoc spawning a process",
    "t-82af64eba1": "node heredoc spawning a process",
    "t-a9a7543dff": "node heredoc spawning a process",
    "t-d5a5c39b68": "node heredoc spawning a process",
    "w2r-S12-node-eval": "node heredoc spawning a process",
    "w2r-S12-node-fork": "node heredoc spawning a process",
    "w2r-S12-node-function": "node heredoc spawning a process",
    # Executed text main did not read: a here-string into bash, `eval`.
    "t-498ce45d27": "pytest <directory>",
    "t-64435ae2ec": "pnpm build",
    "w2r-R2-eval-write-run": "pytest <directory>",
    # A double-quoted here-string whose `$\`+newline+`(` bash joins into a
    # substitution; main read `$\` as text (round 4 here-string check).
    "w4h-herestring-dq-bs-subst": "pytest <directory>",
}


def _corpus() -> list[dict[str, str | None]]:
    return json.loads(CORPUS.read_text(encoding="utf-8"))


def test_corpus_diverges_from_main_only_in_pinned_shapes(tmp_path: Path) -> None:
    entries = _corpus()
    assert len({entry["id"] for entry in entries}) == len(entries) == 837
    heavy_to_light: set[str] = set()
    light_to_heavy: dict[str, str] = {}
    for entry in entries:
        command = entry["command"]
        assert isinstance(command, str)
        verdict = heavy_lease.is_heavy(command, cwd=str(tmp_path))
        ident = str(entry["id"])
        if entry["main"] == "heavy" and verdict is None:
            heavy_to_light.add(ident)
        elif entry["main"] == "light" and verdict is not None:
            light_to_heavy[ident] = verdict.reason
    assert len(heavy_to_light) == 20
    assert len(light_to_heavy) == 16
    assert heavy_to_light == set(EXPECTED_HEAVY_TO_LIGHT)
    assert light_to_heavy == EXPECTED_LIGHT_TO_HEAVY


def test_every_review_repro_in_the_corpus_is_heavy(tmp_path: Path) -> None:
    """``w2r-`` rows are the Wave 2 code and security repros (B1, B2 and their
    extensions, S-8, S-9, S-12, and the rows found while checking the fix);
    ``w2sec-`` rows are the security hold list and the release owner's
    container list. ``w3r-`` rows are the Wave 3 code and security repros
    (B3a-c, S-16 to S-19) and the shapes of the same classes found while
    checking the round 3 fix (brace, glob, ``${!x}``/``${v@P}``, ``$[…]``,
    comment, ``&``, ``<file``, fd 3); each was light on 50d36d874 but one.
    Every one must be heavy (each was heavy on main except the four pinned in
    :data:`EXPECTED_LIGHT_TO_HEAVY`)."""
    rows = [e for e in _corpus() if str(e["id"]).startswith(("w2r-", "w2sec-", "w3r-"))]
    assert len(rows) == 133
    assert len([e for e in rows if str(e["id"]).startswith("w3r-")]) == 34
    light = [
        e["id"] for e in rows if heavy_lease.is_heavy(str(e["command"]), cwd=str(tmp_path)) is None
    ]
    assert light == []
    assert [e["id"] for e in rows if e["main"] == "light"] == sorted(
        ident for ident in EXPECTED_LIGHT_TO_HEAVY if ident.startswith("w2r-")
    )


def test_round4_heredoc_repros_are_heavy_and_quoted_sightings_light(tmp_path: Path) -> None:
    """``w4r-`` rows are the round 4 repros (W4-1 x7, S-21 C1/C1git/D7, S-22
    C2/C2gh/D3 and the ``<<-`` tab form, S-23 C3/C3b, S-25): an UNQUOTED or
    ``$'…'``/``$"…"`` delimiter, where bash joins backslash-newlines or strips
    quoting the tokenizer keeps, or a ``\\r`` in a word. Each was heavy on
    main, light on c36339878 and ran for real; each must be heavy. ``w4h-``
    rows check that here-strings kept round 3's rules: heavy wherever main is
    heavy. The node2 sightings use ``<<'EOF'`` and stay light, as does a lone
    ``make -n test``."""
    entries = {str(e["id"]): e for e in _corpus()}
    w4r = [e for ident, e in entries.items() if ident.startswith("w4r-")]
    assert len(w4r) == 17
    assert all(e["main"] == "heavy" for e in w4r)
    assert [
        e["id"] for e in w4r if heavy_lease.is_heavy(str(e["command"]), cwd=str(tmp_path)) is None
    ] == []
    w4h = [e for ident, e in entries.items() if ident.startswith("w4h-")]
    assert len(w4h) == 4
    for entry in w4h:
        verdict = heavy_lease.is_heavy(str(entry["command"]), cwd=str(tmp_path))
        if entry["main"] == "heavy":
            assert verdict is not None, entry["id"]
    for ident in (
        "w2l-sighting-gh-comment",
        "w2l-sighting-python-data",
        "w2l-sighting-git-commit-F",
        "w2l-make-n",
    ):
        assert heavy_lease.is_heavy(str(entries[ident]["command"]), cwd=str(tmp_path)) is None


@pytest.mark.parametrize(
    ("delimiter", "terminator", "stripped"),
    [
        ("'EOF'", "EOF", True),
        ('"EOF"', "EOF", True),
        ("\\EOF", "EOF", True),
        ("'E.O-F_1'", "E.O-F_1", True),
        ("EOF", "EOF", False),
        ("$'EOF'", "EOF", False),
        ('$"EOF"', "EOF", False),
        ('E"OF"', "EOF", False),
        ("'E'OF", "EOF", False),
        ("'E OF'", "E OF", False),
        ("'$EOF'", "$EOF", False),
    ],
)
def test_only_a_fully_quoted_static_delimiter_strips_a_body(
    tmp_path: Path, delimiter: str, terminator: str, stripped: bool
) -> None:
    """The round 4 narrowing: a body is data only under ``'WORD'``, ``"WORD"``
    or ``\\WORD`` with WORD in ``[A-Za-z0-9_.-]+``; any other delimiter keeps
    the body and classifies it as command lines, main's verdict."""
    command = f"git commit -F - <<{delimiter}\npytest tests/\n{terminator}"
    verdict = heavy_lease.is_heavy(command, cwd=str(tmp_path))
    assert (verdict is None) is stripped, verdict


def test_a_carriage_return_anywhere_keeps_the_body(tmp_path: Path) -> None:
    """S-25: ``_tokenize_shell`` reads a ``\\r`` as blank where bash keeps it
    in the word, so any line holding one keeps its bodies."""
    assert (
        heavy_lease.is_heavy("git commit -F - <<'EOF'\npytest tests/\nEOF", cwd=str(tmp_path))
        is None
    )
    for command in (
        "git \rcommit -F - <<'EOF'\npytest tests/\nEOF",
        "git commit -F - <<'EOF'\r\npytest tests/\r\nEOF\r\n",
        "git commit -F - <<'EOF'\npytest tests/\r\nEOF",
    ):
        assert heavy_lease.is_heavy(command, cwd=str(tmp_path)) is not None, repr(command)


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            "cd ~/proj && git status --short && rg -n 'def classify' local_operator/ | head -20"
            ' && ls -la tests/unit/tools && echo "done: $(date +%s)" && python3 -m json.tool'
            " data.json > /dev/null && wc -l local_operator/heavy_lease.py",
            id="ordinary-line",
        ),
        pytest.param(
            "gh pr comment 1 --body-file - <<'EOF'\n"
            + "".join(f"line {n}: pytest tests/unit/dir{n} and make test\n" for n in range(400))
            + "EOF",
            id="400-line-data-heredoc",
        ),
    ],
)
def test_classifying_stays_cheap_per_call(tmp_path: Path, command: str) -> None:
    """Release owner: cost per call. Measured on the PR host (thread CPU
    time, 200 calls, best/worst): the ordinary line 0.21/0.26 ms here and
    0.20/0.26 ms on main; the 400-line lone data heredoc 0.27/0.31 ms here
    against 16.3/36.4 ms on main. The ceiling, 50 ms for the WORST of 200
    calls, sits about 160x above the worst ordinary call, while a quadratic
    regression still trips it. ``thread_time``: ``process_time`` also counts
    threads earlier tests left running (agent review round 3, T1)."""
    heavy_lease.is_heavy(command, cwd=str(tmp_path))  # warm the lazy imports
    worst = 0.0
    for _ in range(200):
        started = time.thread_time()
        heavy_lease.is_heavy(command, cwd=str(tmp_path))
        worst = max(worst, time.thread_time() - started)
    assert worst < 0.050, f"worst {worst * 1000:.1f} ms"


def _regenerate(main_root: str) -> None:
    """Re-record main's verdicts from a ``git archive`` of eb9e399a8 at
    ``main_root`` (see the module docstring). Never run by the test."""
    import tempfile

    sys.path.insert(0, main_root)
    for name in [name for name in sys.modules if name.startswith("local_operator")]:
        del sys.modules[name]
    from local_operator import heavy_lease as main_lease

    assert main_lease.__file__ is not None and main_lease.__file__.startswith(main_root)
    entries = _corpus()
    with tempfile.TemporaryDirectory() as cwd:
        for entry in entries:
            verdict = main_lease.is_heavy(str(entry["command"]), cwd=cwd)
            entry["main"] = "light" if verdict is None else "heavy"
            entry["main_reason"] = None if verdict is None else verdict.reason
    text = json.dumps(entries, indent=1, ensure_ascii=False)
    CORPUS.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--main-root"] or len(sys.argv) != 3:
        sys.exit(__doc__)
    _regenerate(sys.argv[2])
