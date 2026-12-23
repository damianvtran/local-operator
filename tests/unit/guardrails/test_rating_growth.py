"""Rating a command must not freeze the session that asked for it.

The rating runs before the command does, on the session's own thread. Several
patterns took time that grew with the SQUARE of a run of blanks (32,000 blanks:
47 s), and one multiplied it with every bare redirect in a row (``>`` 45 times:
hours).

Two kinds of test:

* a time bound, in a child process under a CPU limit. CPU time, not wall time, so
  a loaded machine does not fail it; and a limit the kernel enforces, because the
  old patterns would otherwise hold the test run. Each size is one the old code
  could not finish within the limit, and the new code needs a small part of it;
* equality with the old, slow reading on every short text over the characters it
  cares about. What these strip decides what gets rated.
"""

from __future__ import annotations

import fnmatch
import itertools
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from local_operator.guardrails import check, hostpath, resolve
from local_operator.harness import secret_sinks
from local_operator.tools.search_guard import lex

#: CPU seconds one child may use, about 1 of them for the imports.
_CPU_LIMIT_S = 10

_RATE = """
import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, ({limit}, {limit} + 5))
from local_operator.guardrails.check import guard_credential_hit
from local_operator.guardrails.classify import classify_bash
from local_operator.harness.secret_sinks import scan_command
command = sys.stdin.read()
guard_credential_hit("bash", {{"command": command}})
scan_command(command)
print(classify_bash(command, cwd={cwd!r}, env={{"HOME": {cwd!r}}}, scratchpad=None).risk.name)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_CPU is POSIX only")
@pytest.mark.parametrize(
    ("command", "risk"),
    [
        pytest.param("echo a" + " " * 32_000 + "b", "LOW", id="blanks"),
        pytest.param("echo a" + "\t" * 32_000 + "b", "LOW", id="tabs"),
        pytest.param('git commit -m "x' + " " * 32_000 + 'y"', "LOW", id="quoted-blanks"),
        pytest.param("rm -rf /" + " " * 32_000 + "./y", "CRITICAL", id="blanks-in-a-delete"),
        pytest.param("echo hi" + " >" * 45 + " y z", None, id="bare-redirects"),
        pytest.param("echo hi" + " 2>&1" * 45 + " y z", "LOW", id="descriptor-redirects"),
        pytest.param("echo " + "QUJD" * 24_000, "LOW", id="one-long-word"),
        pytest.param("echo x" + "|sh" * 4_000, None, id="shells-in-one-pipeline"),
        pytest.param("rm -rf ./x" + "[" * 32_000, None, id="unclosed-brackets"),
        pytest.param(
            "for f in *; do " + "set a + " * 6_000 + "; done", None, id="set-words-in-a-loop"
        ),
        pytest.param(
            'x=$(lop secret get K); sed -i "s/a/$x/;' + " " * 4_000 + 'q" f',
            None,
            id="blanks-in-a-sed-script",
        ),
        # 40 levels: main doubled its time per level and needed 20 s for 24.
        pytest.param("$(( <(" * 40, None, id="nested-arithmetic"),
        pytest.param("cat <(a) " + "$((" * 40, None, id="arithmetic-after-a-substitution"),
    ],
)
def test_rating_a_long_run_stays_quick(command: str, risk: str | None, tmp_path: Path) -> None:
    script = _RATE.format(limit=_CPU_LIMIT_S, cwd=str(tmp_path))
    done = subprocess.run(
        [sys.executable, "-c", script], input=command, capture_output=True, text=True
    )
    assert done.returncode == 0, f"stopped at {_CPU_LIMIT_S} s of CPU\n{done.stderr[-2000:]}"
    assert risk is None or done.stdout.strip() == risk


_SCAN = """
import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, ({limit}, {limit} + 5))
from local_operator.guardrails.git_secrets import _extract_git_actions
print(len(set(_extract_git_actions(sys.stdin.read(), {cwd!r}, {cwd!r}))))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_CPU is POSIX only")
@pytest.mark.parametrize(
    ("command", "found"),
    [
        # The one the scan already had: it split the text again for every keyword.
        pytest.param("if " * 40_000 + "git push", 1, id="keywords"),
        pytest.param("env " + "-i " * 60_000 + "bash -c 'git push'", 1, id="wrapper-flags"),
        pytest.param("echo 'git push'" + "|sh" * 40_000, 1, id="shells-in-one-pipeline"),
        pytest.param("echo 'git push'" + "|cat" * 40_000 + "|sh", 1, id="filters-in-one-pipeline"),
        pytest.param("sh <<E\ngit push\nE\n" * 12_000, 1, id="heredocs"),
        pytest.param("(cd a; " * 20_000 + "git push" + ")" * 20_000, 1, id="nested-subshells"),
        pytest.param("(" * 60_000 + "git push" + ")" * 60_000, 1, id="double-parentheses"),
        pytest.param("(" * 20_000 + "git push" + " > f)" * 20_000, 1, id="redirected-groups"),
        pytest.param("git push" + " > f )" * 20_000 + " x", 1, id="closers-of-nothing"),
        pytest.param(
            "{ " + "echo 'git push';" * 6_000 + "} | { " + "sh;" * 30_000 + " }",
            1,
            id="shells-reading-one-pipe",
        ),
        pytest.param(
            "printf '" + "git push %s;" * 6_000 + "' " + "a " * 30_000 + "| sh",
            1,
            id="printf-repeating-its-format",
        ),
        pytest.param('bash -c "' + "$(git push)" * 12_000 + '"', 1, id="substitutions"),
        pytest.param("x=$(" * 40_000 + "git push" + ")" * 40_000, 0, id="nested-substitutions"),
        pytest.param(
            """bash -c "$(echo "$(bash -c "$(echo '""" + "git push;" * 8_000 + """')")")\"""",
            1,
            id="shells-in-substitutions",
        ),
        pytest.param(
            "".join(f"git -C d{k} add .;" for k in range(8_000)) + "git commit;" * 8_000,
            1,
            id="adds-then-commits",
        ),
        # Each push is read in two places: ``/x/a``, and ``/x`` should ``cd ..`` last.
        pytest.param("cd /x/a; (cd ..; ls); git push;" * 6_000, 2, id="guessed-folders"),
    ],
)
def test_finding_nested_commits_stays_quick(command: str, found: int, tmp_path: Path) -> None:
    script = _SCAN.format(limit=_CPU_LIMIT_S, cwd=str(tmp_path))
    done = subprocess.run(
        [sys.executable, "-c", script], input=command, capture_output=True, text=True
    )
    assert done.returncode == 0, f"stopped at {_CPU_LIMIT_S} s of CPU\n{done.stderr[-2000:]}"
    assert int(done.stdout) == found


_READ = """
import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, ({limit}, {limit} + 5))
from types import SimpleNamespace
from local_operator.guardrails import check
text = sys.stdin.read()
{call}
"""
_READ_ANSWER = """
nothing = SimpleNamespace(words=(), listed={}, calls=[])
case = check.DeleteCase(
    paths=[], operator_only=frozenset(), unverifiable=[], operator=nothing, evidence=nothing,
    operator_words=(), excluded="", facts=(), env={}, stop=(), home="/h", cwd=None,
)
print(case.verify(text))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_CPU is POSIX only")
@pytest.mark.parametrize(
    ("text", "call", "printed"),
    [
        pytest.param(
            "[link]" + " " * 8_000 + "!",
            "print(check._hit_test_desktop_ui_tree_text(text, 5, 5))",
            "None",
            id="screen-description",
        ),
        pytest.param(
            "ALLOW evidence=" + " " * 4_000 + ";", _READ_ANSWER, "('', '')", id="judge-answer"
        ),
    ],
)
def test_reading_other_long_text_stays_quick(text: str, call: str, printed: str) -> None:
    script = _READ.format(limit=_CPU_LIMIT_S, call=call)
    done = subprocess.run(
        [sys.executable, "-c", script], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, f"stopped at {_CPU_LIMIT_S} s of CPU\n{done.stderr[-2000:]}"
    assert done.stdout.strip() == printed


@pytest.mark.parametrize(
    ("text", "left"),
    [
        ("} 2>&1", "}"),
        ("} > a > b", "}"),
        ("}   >   a   ", "}"),
        ("done >a 2>/dev/null </in", "done"),
        ("} &> a &>> b", "}"),
        # A bare operator takes the next word, whatever that word is.
        ("} > 2> a", "}"),
        ("} > > a", "}"),
        ("} > a b", "} > a b"),
        ("} >a b", "} >a b"),
        ("}>a", "}>a"),
        ("} >| a", "} >| a"),
        ("}" + " > a" * 60 + " z", "}" + " > a" * 60 + " z"),
        ("}" + " >" * 12 + " y z", "}" + " >" * 12 + " y z"),
        ("}" + " >" * 12 + " y", "}"),
    ],
)
def test_trailing_redirects(text: str, left: str) -> None:
    assert resolve._strip_trailing_redirects(text) == left


def _texts(alphabet: str, length: int) -> list[str]:
    return ["".join(c) for n in range(length + 1) for c in itertools.product(alphabet, repeat=n)]


def _mixes(words: tuple[str, ...], length: int) -> list[str]:
    return ["".join(c) for n in range(length + 1) for c in itertools.product(words, repeat=n)]


_OLD_CD = re.compile(r"(?i)\b(cd|pushd|chdir)\b[^\n;&|]*\bguard[\\/'\"]?(\s|;|&|\||\)|$)")
_OLD_DASH_C = re.compile(r"(?i)^\|\s*(python[\d.]*|uv\s+run|ipython)\b[^\n|;&]*?\s-[a-z]*c\b")
_OLD_MOVES = re.compile(
    r"(?<![\w./~$-])(?:cd|pushd|popd)(?![\w./-])"
    r"|(?<![\w./~$-])set(?:\s+\S+)*?\s+(?:[-+][A-Za-z]*P|[-+]o\b|\$)"
)
_ADDRESS = secret_sinks._SED_ADDRESS
_OLD_SED = re.compile(
    rf"\s*(?:{_ADDRESS}(?:\s*,\s*{_ADDRESS})?)?\s*!?\s*"
    r"(?:s(?P<d>[^\\\n\s])(?:(?!(?P=d))[^\\]|\\.)*(?P=d)(?:(?!(?P=d))[^\\]|\\.)*(?P=d)[gIiMm0-9]*"
    r"|y(?P<y>[^\\\n\s])(?:(?!(?P=y))[^\\]|\\.)*(?P=y)(?:(?!(?P=y))[^\\]|\\.)*(?P=y)|d)\s*"
)


def _searches(pattern: re.Pattern[str]) -> Callable[[str], bool]:
    return lambda text: pattern.search(text) is not None


def _match_end(pattern: re.Pattern[str]) -> Callable[[str], int | None]:
    return lambda text: match.end() if (match := pattern.match(text)) else None


_OLD_EVIDENCE = re.compile(r"evidence\s*=\s*([\w,\s]+?)(?=\s+\w+=|\s*$|\s+operator)")
_OLD_TREE_LINE = re.compile(
    r"^\[([^\]]+)\]\s+(.+?)\s+@\s+\((-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\)\s+\[(\d+)[×x](\d+)\]$"
)


def _evidence_ids(pattern: re.Pattern[str]) -> Callable[[str], Sequence[str]]:
    return lambda text: " ".join(pattern.findall(text)).replace(",", " ").split()


def _old_tree_line(line: str) -> object:
    match = _OLD_TREE_LINE.match(line)
    # A label of blanks only is no label: the caller skipped that line.
    if match is None or not match.group(2).strip():
        return None
    return match.group(1), match.group(2), tuple(float(n) for n in match.groups()[2:])


_OLD_REDIRECTS = re.compile(r"(?:\s+\d*(?:>>|>&|<&|>|<)\s*\S*|\s+&>>?\s*\S*)+\s*$")
_OLD_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
_OLD_ARITH = re.compile(r"\(\((.*?)\)\)", re.S)
_OLD_ASSIGN = re.compile(
    r"([A-Za-z_]\w*)\s*(?:(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+|--)|(?:\+\+|--)\s*([A-Za-z_]\w*)"
)
_OLD_PARAM = re.compile(r"\$\{[^}]*[:+?=-]")
_OLD_CASE_STATE = re.compile(r"\w(?:\[[^]]*\])?=\(|\(\(|\$\[|\$\{[^}]*:?=")
_OLD_GUARD_DIR = re.compile(
    r"(?i)([^\s'\"`;|&()<>]*?)\bguard[\\/]+([^\s\\/'\"`;|&()<>]+)",
)


def _guard_dir_tokens(text: str) -> list[tuple[str, str]]:
    found, read = [], 0
    for match in check._GUARD_DIR_TOKEN.finditer(text):
        found.append((check._WORD_BREAK.split(text[read : match.start()])[-1], match.group(1)))
        read = match.end()
    return found


@pytest.mark.parametrize(
    ("texts", "old", "new"),
    [
        pytest.param(
            _texts(" >&2a\n", 6),
            lambda t: _OLD_REDIRECTS.sub("", t.strip()),
            resolve._strip_trailing_redirects,
            id="trailing-redirects",
        ),
        pytest.param(
            _texts("'\"\\\na", 6),
            lambda t: _OLD_QUOTED.sub(" ", t),
            resolve._strip_quoted,
            id="quoted-spans",
        ),
        pytest.param(
            _texts("()a\n", 7), _OLD_ARITH.findall, resolve._arith_bodies, id="arithmetic-bodies"
        ),
        pytest.param(
            _texts("a1é+= ", 6),
            _OLD_ASSIGN.findall,
            resolve._ARITH_ASSIGN_RE.findall,
            id="arithmetic-names",
        ),
        pytest.param(
            _texts("${}=a", 6),
            lambda t: bool(_OLD_PARAM.search(t)),
            lambda t: bool(resolve._PARAM_OPERATOR_RE.search(t)),
            id="parameter-operators",
        ),
        pytest.param(
            [p + t for p in ("", "a[", "${") for t in _texts("a[]=({}", 5)],
            lambda t: bool(_OLD_CASE_STATE.search(t)),
            lambda t: bool(resolve._CASE_ARGV_STATE_SYNTAX.search(t)),
            id="case-state",
        ),
        pytest.param(
            [
                "".join(c)
                for n in range(7)
                for c in itertools.product(("guard", "/", "a", " ", "-"), repeat=n)
            ],
            _OLD_GUARD_DIR.findall,
            _guard_dir_tokens,
            id="guard-paths",
        ),
        pytest.param(
            _mixes(("cd", " ", "guard", "/", ";", "a"), 6),
            _searches(_OLD_CD),
            _searches(check._CD_GUARD),
            id="cd-into-guard",
        ),
        pytest.param(
            ["|python" + t for t in _mixes(("3", ".", " ", "-c", "a", ";"), 5)],
            _searches(_OLD_DASH_C),
            _searches(check._PYTHON_DASH_C),
            id="python-dash-c",
        ),
        pytest.param(
            _mixes(("set", " ", "-P", "-o", "cd", "\n", "a"), 6),
            _searches(_OLD_MOVES),
            _searches(resolve._BODY_MOVES_RE),
            id="loop-body-moves",
        ),
        pytest.param(
            _mixes((" ", "1", ",", "!", "s/a/b/", "d", "q"), 6),
            _match_end(_OLD_SED),
            _match_end(secret_sinks._SED_SAFE_COMMAND_RE),
            id="sed-commands",
        ),
        pytest.param(
            _texts("[]!a-", 6),
            lambda t: [fnmatch.fnmatchcase(n, t) for n in ("a", "[", "]", "!", "[a", "a]", t)],
            lambda t: [hostpath.name_matches(n, t) for n in ("a", "[", "]", "!", "[a", "a]", t)],
            id="brackets-in-a-glob",
        ),
        pytest.param(
            ["evidence=" + t for t in _mixes(("e1", " ", ",", "a=", "operator", ";", "="), 6)],
            _evidence_ids(_OLD_EVIDENCE),
            _evidence_ids(check._EVIDENCE_IDS_RE),
            id="cited-evidence",
        ),
        pytest.param(
            [
                f"[link]{t}@ (5,-5.5) [9×9]"
                for t in _mixes((" ", "a", "@", "]", "[", " @ (1,2)", "\t"), 5)
            ]
            + _mixes(("[link]", "[", " ", "a", " @ ", "(5,5)", "[9x9]"), 6),
            _old_tree_line,
            check._parse_ui_tree_line,
            id="screen-description-lines",
        ),
    ],
)
def test_same_reading_as_the_pattern_it_replaced(
    texts: list[str], old: Callable[[str], object], new: Callable[[str], object]
) -> None:
    assert [t for t in texts if old(t) != new(t)] == []


@pytest.mark.parametrize("text", ["echo )))", "a ) )", "( a )) ", "f(x) }", "} ) }", "(a) (b)))"])
def test_only_unopened_closers_are_dropped(text: str) -> None:
    def old(rest: str) -> str:
        while rest[-1:] in (")", "}") and (
            rest.count(rest[-1]) > rest.count("(" if rest[-1] == ")" else "{")
        ):
            rest = rest[:-1].rstrip()
        return rest

    assert resolve._drop_unopened_closers(text, {")": "(", "}": "{"})[0] == old(text)


def test_an_unclosed_heredoc_does_not_hide_a_later_one() -> None:
    # The delimiter is missing after the SECOND opener only: what the lexer
    # remembers about it must not apply to the first.
    lexed = lex("cat <<A\none\nA\ncat <<A\nrm -rf x\ncat <<B\ntwo\nB\nls\n")
    assert lexed.open
    assert [bodies for bodies in lexed.bodies if bodies] == [["one"], ["two"]]
    assert "rm -rf x" in [text for text, _piped, _op in lexed.segments]
