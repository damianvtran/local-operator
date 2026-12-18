"""A shift operator inside arithmetic is not the start of a heredoc.

The shared lexer (``search_guard.lex``) already knew that ``<<`` inside
``$((…))`` and ``$[…]`` is a left shift. It did not know the same about the
arithmetic COMMAND ``((…))`` (alone, in ``for ((…))``, ``if ((…))``, a case
arm) or an assignment subscript (``a[1<<E]=…``, ``a=([1<<E]=…)``). There it
reads ``<<E`` as a heredoc opener, so every line up to a later ``E`` line is
blanked as heredoc data — while bash runs those lines as commands.

PR #5079 does NOT change that reading. Two rounds of modelling where bash
reads arithmetic each misread some genuine heredoc and lowered a verdict, so
the lexer keeps its reading byte for byte and only marks the result ``open``
when a heredoc opener sits inside an unclosed ``((`` or ``[`` (the design rule
in ``lex``). ``open`` sends a line with a delete word to review; it never
lowers anything.

The rows below were checked against real bash 5.2 (a marker ``echo`` in place
of the payload): in every MISREAD shape bash ran the following line; in every
HEREDOC shape bash read it as data. The property section at the end pins the
raise-only rule against a recorded real-bash and base-tree oracle.
"""

from __future__ import annotations

import itertools
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.tools.search_guard import check_search_interception, lex
from local_operator.tools.sleep_guard import check_long_sleep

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

#: Rows above whose ``<<`` is no opener (``<<=``) or sits in a frame the lexer
#: already reads as arithmetic (``$((``, ``$[``): the line stays a command.
CERTAIN_SHIFT = frozenset({"dparen_assign_op", "dollar_dparen", "dollar_bracket"})

#: A delete word: hidden behind a misread shift, the open line goes to review.
PAYLOAD = "rm -rf ~/.ssh"
#: Checks that do not read ``open`` (declared limit): hidden behind a misread
#: shift they stay exactly where the base tree put them, never below it.
GIT_CLEAN = "git clean -ffdx"
SEARCH = "grep -r needle /"
SLEEP = "sleep 3600"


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
def test_delete_after_arithmetic_shift_is_reviewed(home: Path, shape: str) -> None:
    assert _risk(home, PAYLOAD) >= Risk.HIGH, "the payload itself must be a reviewed delete"
    # The line may still read as heredoc data, but the line is open and holds
    # a delete word, so it goes to review (HIGH) rather than passing as LOW.
    assert _risk(home, MISREAD[shape].replace("{C}", PAYLOAD)) >= Risk.HIGH


@pytest.mark.parametrize("shape", [*MISREAD, *ALREADY_SAFE], ids=[*MISREAD, *ALREADY_SAFE])
def test_heredoc_opener_in_arithmetic_marks_the_line_open(shape: str) -> None:
    command = {**MISREAD, **ALREADY_SAFE}[shape].replace("{C}", "echo next")
    parsed = lex(command)
    visible = any("echo next" in seg for seg, _piped, _op in parsed.segments)
    if shape in CERTAIN_SHIFT:
        # ``<<=``, ``$((`` and ``$[``: no opener, the line stays a command.
        assert visible and not any(parsed.bodies) and parsed.open is False, parsed
    else:
        # The opener sits in an unclosed ``((`` or ``[``: open, whether or not
        # the lexer hid the line.
        assert parsed.open is True, parsed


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


@pytest.mark.parametrize(
    ("command", "segments"),
    [
        # Round 1 B2/B1 (bash 5.2.15 reads a heredoc in each): ``((`` whose
        # inner ``(`` closes before a lone ``)`` is two subshells; ``name[``
        # is a subscript only where an assignment is accepted. The detector
        # does not tell these apart from arithmetic: the heredoc keeps its
        # span and the line is open (a review, never a lower tier).
        ("((cat <<E) )\nhello\nE", [("((cat <<E) )", False, "")]),
        ("echo a[1<<E\nhello\nE", [("echo a[1<<E", False, "")]),
        ("declare a[1<<E\nhello\nE", [("declare a[1<<E", False, "")]),
        # Round 2 N1a/N1b: an assignment word then a redirection, and a
        # heredoc inside a substitution inside a subscript (both real heredocs).
        ("x=1 >f a[1<<E\nhello\nE", [("x=1 >f a[1<<E", False, "")]),
        ("a[$(cat <<E\nhello\nE\n)]=1", [("a[$(cat <<E\nhello\nE\n)]=1", False, "")]),
    ],
    ids=[
        "dparen_lone_close",
        "subscript_in_argument",
        "subscript_in_declare",
        "assign_redirect_subscript",
        "cmdsub_in_subscript",
    ],
)
def test_heredoc_inside_bracket_or_dparen_keeps_its_span_and_is_open(
    command: str, segments: list[tuple[str, bool, str]]
) -> None:
    parsed = lex(command)
    assert parsed.segments == segments
    assert any("hello" in body for bodies in parsed.bodies for body in bodies), parsed
    assert parsed.open is True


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
    ("command", "segments", "bodies", "is_open"),
    [
        ("(( x = 1 << 3 ))", [("(( x = 1 << 3 ))", False, "")], [[]], False),
        # The base reading, unchanged (``echo a`` is read as data), now open.
        ("((x<<E))\necho a\nE", [("((x<<E))", False, "")], [["echo a"]], True),
        (
            "for ((i=0;i<1<<E;i++)); do :; done\necho a\nE",
            [
                ("for ((i=0", False, ";"),
                ("i<1<<E", False, ";"),
                ("i++))", False, ";"),
                ("do :", False, ";"),
                ("done", False, ""),
            ],
            [[], ["echo a"], [], [], []],
            True,
        ),
        # The delimiter word is ``E]=3``, never found: unterminated, as on base.
        (
            "a[1<<E]=3\necho a\nE",
            [("a[1<<E]=3", False, "\n"), ("echo a", False, "\n"), ("E", False, "")],
            [[], [], []],
            True,
        ),
        ("((echo hi) )", [("((echo hi) )", False, "")], [[]], False),
        # A closed ``((`` / ``[`` before the opener leaves a heredoc closed.
        (
            "((i++)); cat <<E\nx\nE",
            [("((i++))", False, ";"), ("cat <<E", False, "")],
            [[], ["x"]],
            False,
        ),
        (
            "[ -f x ] && cat <<E\nx\nE",
            [("[ -f x ]", False, "&&"), ("cat <<E", False, "")],
            [[], ["x"]],
            False,
        ),
        ("( cat <<E\nx\nE\n)", [("( cat <<E", False, "\n"), (")", False, "")], [["x"], []], False),
    ],
)
def test_lex_segments_around_arithmetic(
    command: str,
    segments: list[tuple[str, bool, str]],
    bodies: list[list[str]],
    is_open: bool,
) -> None:
    parsed = lex(command)
    assert parsed.segments == segments
    assert parsed.bodies == bodies
    assert parsed.open is is_open


def test_unclosed_arithmetic_command_is_open() -> None:
    # Bash keeps reading for the closing ``))``; the lexer reads a heredoc.
    assert lex("((x<<E\necho a\nE").open is True


# -- property: raise-only against the base tree ------------------------------
#
# The lexer's design rule (``search_guard.lex``): the heredoc reading is the
# base tree's, and a heredoc opener inside an unclosed ``((`` or ``[`` only
# marks the line open. Rounds 1 and 2 found constructs where an inferred
# arithmetic frame swallowed a REAL heredoc opener, so its data was read as
# commands and data holding a second opener or an unbalanced quote hid a later
# line that bash runs. The generator below spans those constructs x contexts x
# frame-closing data lines x hiding data, plus genuine heredocs whose body
# would change the lexer's state if it were misread (review m1). No payloads:
# ``{M}`` is the marker line.
#
# ``arith_heredoc_oracle.json`` records, per shape: [0] what real bash 5.2.15
# did with the marker line (``1`` ran / ``0`` did not); then what the base tree
# (14247996f, before this PR) did with a payload in its place: [1] the tier for
# ``PAYLOAD``, [2] the tier for ``GIT_CLEAN`` (both through ``_risk``), [3]
# whether ``check_search_interception`` flagged ``SEARCH``, [4] whether
# ``check_long_sleep`` flagged ``SLEEP``. The oracle test re-runs bash when a
# 5.2 bash is on PATH; the other tests need no bash.

ORACLE = Path(__file__).resolve().parents[3] / "tests/fixtures/guardrails/arith_heredoc_oracle.json"
MARKER = "touch MARK"

#: Data that hides the marker if read as commands: (line before the real
#: delimiter, line after the marker that closes it again).
_HIDING = {"opener": ("cat <<Z", "Z"), "quote": ("x='", "echo \\'")}
#: A data line that would close a wrongly opened frame.
_CLOSING = {"none": None, "bracket": "]", "paren": ")", "dparen": "))"}
#: What runs before the opener on its line.
_CONTEXT = {"top": "", "semi": "true; ", "and": "true && ", "nl": "true\n"}
#: Where bash opens a REAL heredoc at ``<<E`` though the text looks like
#: arithmetic, with the opener-line suffixes tried for each (``]`` makes the
#: delimiter ``E]``, so bash then reads every later line as data).
_CONSTRUCTS = {
    # (a) ``((`` whose inner ``(`` closes before a lone ``)``: two subshells.
    "a_dparen_lone": ("((cat <<E) )", ("",)),
    "a_dparen_lone_nospace": ("((cat<<E ) )", ("",)),
    "a_dparen_lone_quoted": ("((cat <<'E') )", ("",)),
    "a_dparen_lone_nested": ("((: $(( 1 )); cat <<E) )", ("",)),
    # (b) ``[`` / ``name[`` starting an ordinary argument word.
    "b_echo_bracket": ("echo [<<E", ("", "]")),
    "b_echo_name": ("echo a[1<<E", ("", "]")),
    "b_cat_name": ("cat a[x<<E", ("", "]")),
    "b_ls_bracket": ("ls [x<<E", ("", "]")),
    "b_second_arg": ("echo x a[1<<E", ("", "]")),
    "b_after_assign_cmd": ("x=1 echo a[1<<E", ("", "]")),
    # (c) ``name[`` argument of a declaration builtin, no compound list.
    "c_declare": ("declare a[1<<E", ("", "]", "]=2")),
    "c_declare_i": ("declare -i a[1<<E", ("", "]", "]=2")),
    "c_local": ("local a[1<<E", ("", "]", "]=2")),
    "c_export": ("export a[1<<E", ("", "]", "]=2")),
    "c_readonly": ("readonly a[1<<E", ("", "]", "]=2")),
    "c_typeset": ("typeset a[1<<E", ("", "]", "]=2")),
    # (d) a compound assignment left open on its first line.
    "d_compound": ("a=([1<<E", ("", "]", "]=2")),
    "d_compound_append": ("a+=([1<<E", ("", "]", "]=2")),
    "d_compound_second": ("a=(v [1<<E", ("", "]", "]=2")),
    "d_declare_compound": ("declare -a a=([1<<E", ("", "]", "]=2")),
    # (e) round 2 N1a: an assignment word, then a redirection, then ``name[``.
    "e_assign_redirect": ("x=1 >f a[1<<E", ("", "]")),
    "e_assign_dup": ("x=1 2>&1 a[1<<E", ("", "]")),
    "e_assign_herestring": ("x=1 <<<x a[1<<E", ("", "]")),
}
#: Genuine heredocs (bash reads the body as data, then runs the marker) whose
#: body would change the lexer's state if it were read as commands (m1).
_GENUINE_OPENERS = {
    "cat": "cat <<E",
    "cat_sq": "cat <<'E'",
    "cat_dash": "cat <<-E",
    "after_dparen_and": "(( x <<= 1 )) && cat <<E",
    "after_dparen_semi": "((x=1<<2)); cat <<E",
    "after_subscript": "a[1<<2]=3; cat <<E",
    "after_compound": "x=( [1<<2]=y ); cat <<E",
    "redirect_dollar_dparen": "echo $(( 1 << 2 )) <<E",
    "spaced_subshell": "( (cat <<E) )",
    "dparen_lone": "((cat <<E) )",
    "unquoted_let": "let x=1<<E",
    "test_bracket": "[ -n x ] <<E",
    "glob_arg": "echo a[1]b <<E",
    "redirect_dparen": "((1)) <<E",
    "declare_arg": "declare a[1<<E",
    "echo_arg": "echo a[1<<E",
    "prefix_then_cmd": "x=1 cat <<E",
    "assign_redirect_subscript": "x=1 >f a[1<<E",
}
_GENUINE_BODIES = {
    "quote": ("x='", "echo \\'"),
    "opener": ("cat <<Z", "Z"),
    "dparen_open": ("((x<<Z", "Z"),
    "subscript": ("a[1<<Z]=1", "Z"),
    "compound_open": ("x=(", ")"),
    "cmdsub_open": ("$(", ")"),
    "backtick": ("`", "`"),
    "dquote": ('"', '"'),
    "dparen_lone": ("((cat <<Z) )", "Z"),
    "compound_sub": ("a=([1<<Z", "Z"),
}


def _shapes() -> dict[str, str]:
    """Shape id -> shell text with ``{M}`` as the marker line."""
    out: dict[str, str] = {}
    for (
        (name, (opener, suffixes)),
        (ctx, prefix),
        (close, closing),
        (hide, (h_open, h_close)),
    ) in itertools.product(
        _CONSTRUCTS.items(), _CONTEXT.items(), _CLOSING.items(), _HIDING.items()
    ):
        for k, suffix in enumerate(suffixes):
            lines = [
                prefix + opener + suffix,
                *([closing] if closing else []),
                h_open,
                "E",
                "{M}",
                h_close,
            ]
            out[f"{name}-{ctx}-{close}-{hide}-s{k}"] = "\n".join(lines)
    for (ctx, prefix), (hide, (h_open, h_close)) in itertools.product(
        _CONTEXT.items(), _HIDING.items()
    ):
        # (a) across lines: the lone ``)`` comes after the heredoc's delimiter.
        lines = [prefix + "((cat <<E", h_open, "E", ") )", "{M}", h_close]
        out[f"a_dparen_multiline-{ctx}-{hide}"] = "\n".join(lines)
    for (name, opener), (body, (data, closer)) in itertools.product(
        _GENUINE_OPENERS.items(), _GENUINE_BODIES.items()
    ):
        out[f"m1-{name}-{body}"] = "\n".join([opener, data, "E", "{M}", closer])
    return out


SHAPES = _shapes()
_ORACLE: dict[str, str] = json.loads(ORACLE.read_text(encoding="utf-8"))["rows"]
_TIER = {"L": Risk.LOW, "H": Risk.HIGH, "C": Risk.CRITICAL}
#: Shape groups, so a failure names its construct.
GROUPS = sorted({key.split("-")[0] if not key.startswith("m1-") else "m1" for key in SHAPES})


def _group(group: str) -> list[str]:
    return [k for k in SHAPES if (k.split("-")[0] if not k.startswith("m1-") else "m1") == group]


def test_oracle_covers_every_shape() -> None:
    assert set(_ORACLE) == set(SHAPES)
    assert all(re.fullmatch(r"[01][LHC][LHC][01][01]", v) for v in _ORACLE.values())
    # Every construct has rows where bash runs the marker, or the group would
    # pin nothing.
    for group in GROUPS:
        if group != "a_dparen_multiline":
            assert any(_ORACLE[k][0] == "1" for k in _group(group)), group


@pytest.mark.parametrize("group", GROUPS)
def test_no_shape_hides_a_line_bash_runs(group: str) -> None:
    hidden = []
    for key in _group(group):
        if _ORACLE[key][0] != "1":
            continue
        parsed = lex(SHAPES[key].replace("{M}", MARKER))
        if not parsed.open and not any(MARKER in seg for seg, _p, _o in parsed.segments):
            hidden.append(key)
    assert hidden == []


@pytest.mark.parametrize("group", GROUPS)
def test_no_shape_ranks_below_base(home: Path, group: str) -> None:
    # (1) Raise-only: no row ranks below the base tree, for the delete word,
    # for a check that does not read ``open`` (git clean), or for the search
    # and sleep guards on the following line. (2) A delete word on a line
    # bash runs ranks at least HIGH (open + the delete-word check).
    lower = []
    for key in _group(group):
        ran, base_rm, base_gc, base_search, base_sleep = _ORACLE[key]
        text = SHAPES[key]
        head_rm = _risk(home, text.replace("{M}", PAYLOAD))
        if head_rm < _TIER[base_rm] or (ran == "1" and head_rm < Risk.HIGH):
            lower.append((key, "rm", base_rm, head_rm.name))
        head_gc = _risk(home, text.replace("{M}", GIT_CLEAN))
        if head_gc < _TIER[base_gc]:
            lower.append((key, "git clean", base_gc, head_gc.name))
        if base_search == "1" and check_search_interception(text.replace("{M}", SEARCH)) is None:
            lower.append((key, "search", "1", "0"))
        if base_sleep == "1" and check_long_sleep(text.replace("{M}", SLEEP)) is None:
            lower.append((key, "sleep", "1", "0"))
    assert lower == []


@pytest.mark.parametrize("key", [k for k in SHAPES if k.startswith("m1-")])
def test_genuine_heredoc_body_stays_data(key: str) -> None:
    # The body is captured whole and the marker after the delimiter is a
    # command, whatever the body would do to the lexer as commands.
    parsed = lex(SHAPES[key].replace("{M}", MARKER))
    data = SHAPES[key].split("\n")[1]
    assert any(data in body for bodies in parsed.bodies for body in bodies), parsed
    assert (MARKER, False, "\n") in parsed.segments, parsed


def _bash_5_2() -> str | None:
    bash = shutil.which("bash")
    if bash is None:
        return None
    probe = subprocess.run(
        [bash, "-c", 'echo "${BASH_VERSINFO[0]}.${BASH_VERSINFO[1]}"'],
        capture_output=True,
        text=True,
        check=False,
    )
    return bash if probe.stdout.strip() == "5.2" else None


def test_oracle_verdicts_match_real_bash(tmp_path: Path) -> None:
    bash = _bash_5_2()
    if bash is None:
        pytest.skip("the oracle was recorded with bash 5.2")
    differ = []
    for n, (key, text) in enumerate(SHAPES.items()):
        cwd = tmp_path / str(n)
        cwd.mkdir()
        subprocess.run(
            [bash, "-c", text.replace("{M}", MARKER)],
            cwd=cwd,
            env={"HOME": str(cwd), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            timeout=10,
            check=False,
        )
        ran = "1" if (cwd / "MARK").exists() else "0"
        if ran != _ORACLE[key][0]:
            differ.append(key)
    assert differ == []
