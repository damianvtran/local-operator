"""The heavy classifier against main's recorded verdicts (PR #5057, release owner).

``data/heavy_classify_corpus.json`` holds every command string the heavy-lease
test files classify (recorded through ``is_heavy`` while they ran, minus
inputs over 8 KiB and ``tmp_path``-bound ones, which their own tests cover),
every Wave 1/Wave 2 review repro and the node2 sightings. Each entry carries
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
#: Anything else that turns light fails the test.
EXPECTED_HEAVY_TO_LIGHT = {
    # A lone `make` dry run, plus bare inert commands (_lone_make_dry_run).
    "w2l-make-n": "make dry run alone",
    "w2l-make-n-echo": "make dry run alone",
    "t-1eca67dcad": "make dry run alone",
    "t-520a49ca25": "make dry run alone",
    "t-533bffce06": "make dry run alone",
    "t-73f1b5096f": "make dry run alone",
    "t-aa1fbbc7d9": "make dry run alone",
    "t-b77209c4f3": "make dry run alone",
    "t-c2ba5f06cb": "make dry run alone",
    "t-c77782167a": "make dry run alone",
    "t-d51b75275f": "make dry run alone",
    # A line that is data end to end (_data_line): the sightings first.
    "w2l-sighting-gh-comment": "data line: gh",
    "w2l-sighting-cat-null-echo": "data line: cat >/dev/null + echo",
    "w2l-sighting-python-data": "data line: python3 - (no spawn token)",
    "w2l-sighting-git-commit-F": "data line: git commit -F -",
    "w2l-git-commit-m-cat": "data line: git commit -m $(cat <<EOF)",
    "w2l-git-add-commit-F": "data line: git add + git commit -F -",
    "t-38192eff68": "data line: git add + git commit -F -",
    "t-3bc11545d9": "data line: git tag -F -",
    "w2l-gh-api": "data line: gh api --input -",
    "t-c31a1138b9": "data line: cat | gh",
    "w2l-cat-notes": "data line: cat > file",
    "w2l-grep-c": "data line: grep",
    "t-80909bb721": "data line: grep",
    "t-8d3af77ad9": "data line: grep (env assignment)",
    "w2l-head-tail": "data line: cat | head | tail",
    "t-9efcd45224": "data line: base64 | wc",
}

#: Light on main, heavy here, by design.
EXPECTED_LIGHT_TO_HEAVY = {
    # An interpreter reading a heredoc that spawns processes (release owner).
    "t-3376d37644": "python heredoc spawning a process",
    "t-90ddaa213f": "python heredoc spawning a process",
    "t-c71f22f749": "python heredoc spawning a process",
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
}


def _corpus() -> list[dict[str, str | None]]:
    return json.loads(CORPUS.read_text(encoding="utf-8"))


def test_corpus_diverges_from_main_only_in_pinned_shapes(tmp_path: Path) -> None:
    entries = _corpus()
    assert len({entry["id"] for entry in entries}) == len(entries) == 777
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
    assert len(heavy_to_light) == 27
    assert heavy_to_light == set(EXPECTED_HEAVY_TO_LIGHT)
    assert light_to_heavy == EXPECTED_LIGHT_TO_HEAVY


def test_every_review_repro_in_the_corpus_is_heavy(tmp_path: Path) -> None:
    """``w2r-`` rows are the Wave 2 code and security repros (B1, B2 and their
    extensions, S-8, S-9, S-12, and the rows found while checking the fix);
    ``w2sec-`` rows are the security hold list and the release owner's
    container list. Every one must be heavy (each was heavy on main except
    the four pinned in :data:`EXPECTED_LIGHT_TO_HEAVY`)."""
    rows = [e for e in _corpus() if str(e["id"]).startswith(("w2r-", "w2sec-"))]
    assert len(rows) == 99
    light = [
        e["id"] for e in rows if heavy_lease.is_heavy(str(e["command"]), cwd=str(tmp_path)) is None
    ]
    assert light == []
    assert [e["id"] for e in rows if e["main"] == "light"] == sorted(
        ident for ident in EXPECTED_LIGHT_TO_HEAVY if ident.startswith("w2r-")
    )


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
            "cat > notes.md <<'EOF'\n"
            + "".join(f"line {n}: pytest tests/unit/dir{n} and make test\n" for n in range(400))
            + "EOF",
            id="400-line-data-heredoc",
        ),
    ],
)
def test_classifying_stays_cheap_per_call(tmp_path: Path, command: str) -> None:
    """Release owner: cost per call. Measured on the PR host (best of 50):
    the ordinary line 0.25 ms here and on main, the 400-line data heredoc
    0.26 ms here against 26.7 ms on main. The ceiling, 50 ms for the WORST of
    200 calls in CPU time, sits about 200x above the ordinary line so a busy
    machine cannot flake it, while a quadratic regression still trips it."""
    heavy_lease.is_heavy(command, cwd=str(tmp_path))  # warm the lazy imports
    worst = 0.0
    for _ in range(200):
        started = time.process_time()
        heavy_lease.is_heavy(command, cwd=str(tmp_path))
        worst = max(worst, time.process_time() - started)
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
