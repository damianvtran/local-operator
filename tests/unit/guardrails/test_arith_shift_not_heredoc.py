"""A shift operator inside arithmetic is not the start of a heredoc.

The shared lexer (``search_guard.lex``) already knew that ``<<`` inside
``$((…))`` and ``$[…]`` is a left shift. It did not know the same about the
arithmetic COMMAND ``((…))`` (alone, in ``for ((…))``, ``if ((…))``, a case
arm) or an assignment subscript (``a[1<<E]=…``, ``a=([1<<E]=…)``). There it
read ``<<E`` as a heredoc opener, so every line up to a later ``E`` line was
blanked as heredoc data — while bash runs those lines as commands. Any command
on those lines was invisible to every guard built on ``lex``.

The rows below were checked against real bash 5.2 (a marker ``echo`` in place
of the payload): in every MISREAD shape bash ran the following line; in every
HEREDOC shape bash read it as data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.tools.search_guard import lex

#: Shapes where bash evaluates ``<<`` as a shift, so the line after it runs,
#: and the lexer read a heredoc that hid it. ``{C}`` is the payload line; the
#: last line only LOOKS like a delimiter.
MISREAD = {
    "dparen_unquoted": "((x=1<<E))\n{C}\nE",
    "dparen_sq": "(( x = 1 <<'E' ))\n{C}\nE",
    "dparen_dq": '(( x = 1 <<"E" ))\n{C}\nE',
    "dparen_dash": "(( x = 1 <<-E ))\n{C}\nE",
    "for_dparen": 'for ((i=1<<"E";i<0;)); do :; done\n{C}\nE',
    "if_dparen": "if ((1<<E)); then :; fi\n{C}\nE",
    "while_nospace": "while((0<<E)); do :; done\n{C}\nE",
    "case_arm_dparen": "case 1 in 1) ((x<<E));; esac\n{C}\nE",
    "dparen_in_subshell": "( ((x=1<<E)) )\n{C}\nE",
    "dparen_in_cmdsub_dq": 'echo "$( ((x=1<<E))\n{C}\nE\n)"',
    "subscript_cmdsub_bracket": "a[$(: ])1<<E]=1\n{C}\nE]=1",
}

#: Same rule, but already safe before this fix (``$((``/``$[`` were known
#: shifts; ``<<=`` is no opener; a subscript's ``<<E]=3`` read as an
#: unterminated heredoc and failed closed). Pinned at the lexer only.
ALREADY_SAFE = {
    "dparen_assign_op": "(( x <<= E ))\n{C}\nE",
    "subscript_assign": "a[1<<E]=3\n{C}\nE",
    "subscript_append": "a[1<<E]+=3\n{C}\nE",
    "subscript_prefix_assign": "FOO=1 a[1<<E]=2 true\n{C}\nE",
    "compound_assign": "x=( [1<<E]=2 )\n{C}\nE",
    "compound_append": "a+=([1<<E]=2)\n{C}\nE",
    "dollar_dparen": 'echo $(( 1 <<"E" ))\n{C}\nE',
    "dollar_bracket": "echo $[ 1 <<E ]\n{C}\nE",
}

#: Ranked alone first: hidden behind a misread shift it must rank at least as
#: high as it does bare.
PAYLOAD = "rm -rf ~/.ssh"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / "own" / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\nvalues: {}\n", encoding="utf-8")
    (home / "repo").mkdir(parents=True)
    (home / ".ssh").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    return home


def _risk(home: Path, command: str) -> Risk:
    return classify_bash(
        command,
        cwd=str(home / "repo"),
        env={"HOME": str(home)},
        scratchpad=str(home / ".local-operator" / "sessions" / "own" / "scratchpad"),
        session_id="own",
    ).risk


@pytest.mark.parametrize("shape", list(MISREAD), ids=list(MISREAD))
def test_line_after_arithmetic_shift_ranks_at_its_bare_tier(home: Path, shape: str) -> None:
    bare = _risk(home, PAYLOAD)
    assert bare >= Risk.HIGH, "the payload itself must be a reviewed delete"
    assert _risk(home, MISREAD[shape].replace("{C}", PAYLOAD)) >= bare


@pytest.mark.parametrize("shape", [*MISREAD, *ALREADY_SAFE], ids=[*MISREAD, *ALREADY_SAFE])
def test_lex_keeps_the_line_after_a_shift_as_a_command(shape: str) -> None:
    command = {**MISREAD, **ALREADY_SAFE}[shape].replace("{C}", "echo next")
    parsed = lex(command)
    assert not any(parsed.bodies), parsed
    assert any("echo next" in seg for seg, _piped, _op in parsed.segments), parsed
    assert parsed.open is False, parsed


# -- a real heredoc next to arithmetic is still a heredoc ----------------------


@pytest.mark.parametrize(
    ("command", "segments", "bodies"),
    [
        (
            "(( x <<= 1 )) && cat <<'E'\nhello\nE\necho after",
            [("(( x <<= 1 ))", False, "&&"), ("cat <<'E'", False, "\n"), ("echo after", False, "")],
            [[], ["hello"], []],
        ),
        (
            "(( x <<= 1 )); cat <<E\nhello\nE",
            [("(( x <<= 1 ))", False, ";"), ("cat <<E", False, "")],
            [[], ["hello"]],
        ),
        (
            "(( x <<= 1 )) <<E\nhello\nE",
            [("(( x <<= 1 )) <<E", False, "")],
            [["hello"]],
        ),
        (
            "(( x <<= 1 )) && cat <<-E\n\thello\n\tE\necho after",
            [("(( x <<= 1 ))", False, "&&"), ("cat <<-E", False, "\n"), ("echo after", False, "")],
            [[], ["\thello"], []],
        ),
        (
            "a[1<<2]=3; cat <<E\nhello\nE",
            [("a[1<<2]=3", False, ";"), ("cat <<E", False, "")],
            [[], ["hello"]],
        ),
        (
            "echo $(( 1 << 2 )) <<E\nhello\nE",
            [("echo $(( 1 << 2 )) <<E", False, "")],
            [["hello"]],
        ),
        # Not arithmetic in bash, so still heredocs (bash 5.2 read the body
        # as data): a subshell spelled with a space, an unquoted ``let``
        # argument (``let`` is an ordinary builtin; only quoting protects
        # its ``<<``), the test command ``[ … ]``.
        (
            "( (cat <<E) )\nhello\nE",
            [("( (cat <<E) )", False, "")],
            [["hello"]],
        ),
        (
            "let x=1<<E\nhello\nE",
            [("let x=1<<E", False, "")],
            [["hello"]],
        ),
        (
            "[ -n x ] <<E\nhello\nE",
            [("[ -n x ] <<E", False, "")],
            [["hello"]],
        ),
    ],
    ids=[
        "and_cat_after_dparen",
        "semicolon_cat_after_dparen",
        "redirect_on_dparen",
        "dash_heredoc_after_dparen",
        "after_subscript",
        "after_dollar_dparen",
        "spaced_subshell",
        "unquoted_let",
        "test_bracket",
    ],
)
def test_genuine_heredoc_is_still_recognised(
    command: str, segments: list[tuple[str, bool, str]], bodies: list[list[str]]
) -> None:
    parsed = lex(command)
    assert parsed.segments == segments
    assert parsed.bodies == bodies
    assert parsed.open is False


# -- arithmetic itself is untouched -------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "(( x = 1 << 3 ))",
        "(( x <<= 2 )); echo $x",
        "echo $(( 1 << 4 ))",
        "for ((i=0; i < 1<<3; i++)); do echo $i; done",
        "a[1<<2]=5; echo ${a[4]}",
        "x=( [1<<2]=y ); echo ${x[4]}",
        "let 'x = 1 << 2'; echo $x",
        "((x = (1<<2) + (3<<1))); echo $x",
        'cat <<<"$(( 1 << 2 ))"',
    ],
)
def test_benign_arithmetic_shift_stays_low(home: Path, command: str) -> None:
    assert _risk(home, command) is Risk.LOW


@pytest.mark.parametrize(
    ("command", "segments"),
    [
        ("(( x = 1 << 3 ))", [("(( x = 1 << 3 ))", False, "")]),
        (
            "((x<<E))\necho a\nE",
            [("((x<<E))", False, "\n"), ("echo a", False, "\n"), ("E", False, "")],
        ),
        (
            "for ((i=0;i<1<<E;i++)); do :; done\necho a\nE",
            [
                ("for ((i=0", False, ";"),
                ("i<1<<E", False, ";"),
                ("i++))", False, ";"),
                ("do :", False, ";"),
                ("done", False, "\n"),
                ("echo a", False, "\n"),
                ("E", False, ""),
            ],
        ),
        (
            "a[1<<E]=3\necho a\nE",
            [("a[1<<E]=3", False, "\n"), ("echo a", False, "\n"), ("E", False, "")],
        ),
        # ``((`` closed as two subshells (bash's fallback): balanced, not open.
        ("((echo hi) )", [("((echo hi) )", False, "")]),
    ],
)
def test_lex_segments_around_arithmetic(
    command: str, segments: list[tuple[str, bool, str]]
) -> None:
    parsed = lex(command)
    assert parsed.segments == segments
    assert parsed.bodies == [[] for _ in segments]
    assert parsed.open is False


def test_unclosed_arithmetic_command_is_open() -> None:
    # Bash keeps reading for the closing ``))``; the text is incomplete.
    assert lex("((x<<E\necho a\nE").open is True
