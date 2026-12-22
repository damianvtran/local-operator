"""The delete check looks inside a process substitution used as a redirect target.

A process substitution RUNS its body as a command whether it is an operand
(``tee >(…)``) or a redirect target (``> >(…)``, ``< <(…)``, ``2> >(…)``,
``<<< <(…)``). The operand form was already walked; the redirect form only
became a ``/dev/fd`` path, so its body was never classified. Each row asserts
the command ranks exactly as its inner command does alone, so a body gets its
own tier — no more, no less. Commands are strings only; nothing here runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guardrails.classify import Risk, classify_bash


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / "own" / "scratchpad").mkdir(parents=True)
    (home / "repo" / ".git").mkdir(parents=True)
    (home / ".ssh").mkdir()
    (home / "w").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    return home


def _risk(home: Path, command: str) -> Risk:
    scratchpad = str(home / ".local-operator" / "sessions" / "own" / "scratchpad")
    return classify_bash(
        command,
        cwd=str(home / "repo"),
        env={"HOME": str(home), "LOCAL_OPERATOR_SCRATCHPAD": scratchpad},
        scratchpad=scratchpad,
        session_id="own",
    ).risk


#: (command, the inner command whose tier the whole command must carry).
_DANGEROUS = [
    ("printf x > >(rm -rf ~)", "rm -rf ~"),
    ("true < <(rm -rf ~/w)", "rm -rf ~/w"),
    ('tee a > >(sh -c "rm -rf ~/.ssh")', 'sh -c "rm -rf ~/.ssh"'),
    # nested: a redirect substitution inside a redirect substitution, and an
    # operand substitution inside one.
    ("printf x > >(cat > >(rm -rf ~))", "rm -rf ~"),
    ("printf x > >(tee >(rm -rf ~))", "rm -rf ~"),
    # stdin forms: a here-string word, and a loop fed by a substitution.
    ("cat <<< <(rm -rf ~)", "rm -rf ~"),
    ("cat <<< x < <(rm -rf ~)", "rm -rf ~"),
    ('while read l; do echo "$l"; done < <(rm -rf ~)', "rm -rf ~"),
    # every output operator spelling
    ("ls &> >(rm -rf ~)", "rm -rf ~"),
    ("ls &>> >(rm -rf ~)", "rm -rf ~"),
    ("ls 2> >(rm -rf ~)", "rm -rf ~"),
    ("ls >> >(rm -rf ~)", "rm -rf ~"),
    ("ls >| >(rm -rf ~)", "rm -rf ~"),
    ("ls <> >(rm -rf ~)", "rm -rf ~"),
    ("exec > >(rm -rf ~)", "rm -rf ~"),
    # fd-numbered targets and fd duplication around them
    ("exec 3> >(rm -rf ~)", "rm -rf ~"),
    ("exec 3> >(rm -rf ~); echo x >&3", "rm -rf ~"),
    ("ls 3> >(rm -rf ~) >&3", "rm -rf ~"),
    ("ls 2>&1 > >(rm -rf ~)", "rm -rf ~"),
    ("ls > >(rm -rf ~) 2>&1", "rm -rf ~"),
    # containers whose operand form is already walked today
    ("echo $(ls > >(rm -rf ~))", "rm -rf ~"),
    ('echo "$(ls > >(rm -rf ~))"', "rm -rf ~"),
    ("f(){ ls > >(rm -rf ~); }; f", "rm -rf ~"),
    ("bash -c 'ls > >(rm -rf ~)'", "rm -rf ~"),
    # Round 1 F1: a ``case`` body. Its unparenthesised pattern ``)`` must not
    # end the substitution early, so the arm's command keeps its own tier.
    ("ls > >(case x in x) rm -rf ~;; esac)", "case x in x) rm -rf ~;; esac"),
    ("ls > >(case x in *) rm -rf ~;; esac)", "case x in *) rm -rf ~;; esac"),
    ("true < <(case x in x) rm -rf ~/.ssh;; esac)", "case x in x) rm -rf ~/.ssh;; esac"),
    ("ls > >(case x in (x) rm -rf ~;; esac)", "case x in (x) rm -rf ~;; esac"),
    ("ls > >(case x in a|*) rm -rf ~;; esac)", "case x in a|*) rm -rf ~;; esac"),
    ("ls > >(case x in x) rm -rf ~; esac)", "case x in x) rm -rf ~; esac"),
    ("ls > >(case x in\nx) rm -rf ~;;\nesac)", "case x in\nx) rm -rf ~;;\nesac"),
    # ``esac`` as an ARGUMENT word ends nothing; the next arm still counts.
    ("ls > >(case x in y) echo esac;; *) rm -rf ~;; esac)", "rm -rf ~"),
    ("ls > >(f() { case x in *) rm -rf ~;; esac; }; f)", "rm -rf ~"),
    # ``case`` where the reader cannot tell keyword from argument is still a case.
    ("ls > >(time -p case x in x) rm -rf ~;; esac)", "rm -rf ~"),
    ("ls > >({ case x in x) rm -rf ~;; esac; })", "rm -rf ~"),
    # A ``}`` inside ``$(…)`` in ``${…}`` does not end the expansion early.
    ("ls > >(echo ${x:-$(echo })} ; rm -rf ~)", "rm -rf ~"),
    # Round 1 F3 (m3): the body is ONE child shell, so a relative delete after
    # its own ``cd`` resolves where bash runs it.
    ("cat < <(cd ~; rm -rf .ssh)", "cd ~; rm -rf .ssh"),
    ("ls > >(cd ~ && rm -rf w)", "cd ~ && rm -rf w"),
    # Multi-command bodies (pipeline, list, loop) carry the whole body's tier.
    ("true < <(ls | rm -rf ~/w)", "ls | rm -rf ~/w"),
    ("true < <(ls; rm -rf ~)", "ls; rm -rf ~"),
    ("ls > >(while read l; do rm -rf ~/.ssh; done)", "while read l; do rm -rf ~/.ssh; done"),
    # A comment's ``)`` is not the close: the next line is still the body.
    ("cat < <(ls # )\nrm -rf ~)", "rm -rf ~"),
    # A heredoc line in the body is data, never the close.
    ("cat < <(cat <<EOF\n)\nEOF\nrm -rf ~)", "rm -rf ~"),
    # The parent's ``cd`` before the substitution still applies to its body.
    ("cd ~ && cat < <(rm -rf .ssh)", "cd ~ && rm -rf .ssh"),
]


@pytest.mark.parametrize(("command", "inner"), _DANGEROUS)
def test_redirect_substitution_carries_inner_tier(home: Path, command: str, inner: str) -> None:
    inner_risk = _risk(home, inner)
    assert inner_risk is not Risk.LOW  # the row would prove nothing otherwise
    assert _risk(home, command) is inner_risk


#: Round 2 (R2-1): a redirect substitution NESTED in another substitution,
#: with a body the lexer cuts (subshell, list, ``case`` arm, pipeline). The
#: nested walk saw only the cut text, so these ranked LOW.
_NESTING = [
    "x=$({R})",
    "x=`{R}`",
    'echo "$({R})"',
    "a=( $({R}) )",
    "for i in $({R}); do :; done",
    "case $({R}) in *) :;; esac",
    "cat <({R})",
    "echo $(( $({R}) ))",
    "echo ${{x:-$({R})}}",
]
_NESTED_BODIES = [
    "( cd ~ && rm -rf .ssh )",
    "cd ~; rm -rf .ssh",
    "case x in x) rm -rf ~;; esac",
    "true | rm -rf ~/w",
]
_NESTED_FORMS = ["ls > >({B})", "ls 2> >({B})", "ls &> >({B})", "cat < <({B})"]
_NESTED_DANGEROUS = [
    (nest.format(R=form.format(B=body)), body)
    for nest in _NESTING
    for body in _NESTED_BODIES
    for form in _NESTED_FORMS
] + [
    # ``$((`` that bash reads as a command substitution opening a subshell
    ("echo $(( cd ~/w; ls ) > >(case x in x) rm -rf ~;; esac))", "case x in x) rm -rf ~;; esac"),
    ('echo "$(( cd ~/w; ls ) 2> >(cd ~; rm -rf .ssh))"', "cd ~; rm -rf .ssh"),
    # two levels deep, and inside a function body
    ("x=$(cat <(ls > >(cd ~; rm -rf .ssh)))", "cd ~; rm -rf .ssh"),
    ("f(){ x=$(ls > >(cd ~; rm -rf .ssh)); }; f", "cd ~; rm -rf .ssh"),
]


@pytest.mark.parametrize(("command", "inner"), _NESTED_DANGEROUS)
def test_nested_redirect_substitution_carries_inner_tier(
    home: Path, command: str, inner: str
) -> None:
    inner_risk = _risk(home, inner)
    assert inner_risk >= Risk.HIGH  # the row would prove nothing otherwise
    assert _risk(home, command) >= inner_risk


#: Round 2 (S2-1): bash sets up a compound command's redirections BEFORE its
#: body runs, so a trailing redirect substitution runs in the directory the
#: compound opened in, not the one its body ``cd``-ed to.
_COMPOUND_HOSTS = [
    "( cd ~/w; ls ) {R}",
    "( cd ~/w && ls ) {R}",
    "{{ cd ~/w; ls; }} {R}",
    "{{ cd ~/w\nls\n}} {R}",
    "for i in 1; do cd ~/w; done {R}",
    "while true; do cd ~/w; break; done {R}",
    "until false; do cd ~/w; break; done {R}",
    "if true; then cd ~/w; fi {R}",
    "if cd ~/w; then ls; fi {R}",
    "! {{ cd ~/w; ls; }} {R}",
    "time {{ cd ~/w; ls; }} {R}",
    "case x in x) cd ~/w;; esac {R}",
    "{{ {{ cd ~/w; }}; ls; }} {R}",
    "( ( cd ~/w; ls ) ) {R}",
]
_COMPOUND_FORMS = ["> >({B})", "< <({B})", "2> >({B})", "&> >({B})", "<<< <({B})"]
_COMPOUND_CWD = [
    ("cd ~; " + host.format(R=form.format(B="rm -rf .ssh")), "cd ~; rm -rf .ssh")
    for host in _COMPOUND_HOSTS
    for form in _COMPOUND_FORMS
] + [
    ("cd ~; ( cd ~/w; ls ) > >(find .ssh -delete)", "cd ~; find .ssh -delete"),
    ("cd ~; { cd ~/w; ls; } > >(mv .ssh /tmp/x)", "cd ~; mv .ssh /tmp/x"),
]


@pytest.mark.parametrize(("command", "inner"), _COMPOUND_CWD)
def test_compound_trailing_redirect_runs_in_opening_cwd(
    home: Path, command: str, inner: str
) -> None:
    inner_risk = _risk(home, inner)
    assert inner_risk >= Risk.HIGH
    assert _risk(home, command) >= inner_risk


@pytest.mark.parametrize(
    "text",
    [
        "r\\m -rf x",
        "r''m -rf x",
        '"r"m -rf x',
        "$'\\x72m' -rf x",
        "git clean -fdx",
        "git -C d clean -f",
        "gunlink x",
        "f\\ind . -delete",
        "rm\\\n -rf x",
    ],
)
def test_unreadable_body_gate_sees_indirect_delete_names(text: str) -> None:
    """Round 2 (S2-2): the fail-closed gate matches what bash would run."""
    from local_operator.guardrails.resolve import _psub_names_delete

    assert _psub_names_delete(text)


@pytest.mark.parametrize("text", ["grep -c x", "echo done", "tee log", "git status", "cat"])
def test_unreadable_body_gate_ignores_harmless_text(text: str) -> None:
    from local_operator.guardrails.resolve import _psub_names_delete

    assert not _psub_names_delete(text)


@pytest.mark.parametrize(
    "command",
    [
        # unterminated substitution: the body runs to end of text
        "ls > >(rm -rf ~",
        # unterminated quote / backtick inside a body that names a delete
        'ls > >(rm -rf ~/w "unterminated)',
        "ls > >(rm -rf ~/w `x)",
        "cat < <(rm -rf ~/w 'x",
        # ``case`` grammar the reader does not trust (bash rejects it too)
        "ls > >(case x in x y) rm -rf ~/w;; esac)",
        "ls > >(case x in x) rm -rf ~/w )",
        # a ``case`` header this reader does not accept fails closed
        "ls > >(case x\nin x) rm -rf ~/w;; esac)",
    ],
)
def test_unparseable_redirect_substitution_is_at_least_high(home: Path, command: str) -> None:
    """An unknowable body that names a delete-capable program is never LOW."""
    assert _risk(home, command) >= Risk.HIGH


@pytest.mark.parametrize(
    "command",
    [
        'ls > >(echo "unterminated)',
        "ls > >(echo `x)",
        "cat < <(echo 'x",
    ],
)
def test_unparseable_harmless_redirect_substitution_keeps_base_tier(
    home: Path, command: str
) -> None:
    """Coordinator ruling (round 1 F2): with no delete-capable program in the
    unreadable body, the tier stays what it was before this fix (LOW)."""
    assert _risk(home, command) is Risk.LOW


#: Round 3 (R3-1/M1): earlier text that makes the whole-body reader give up
#: before a later redirect body: an argument word spelled like the ``case``
#: keyword, a ``case`` header with a newline before ``in``, and a heredoc whose
#: delimiter is ``$'…'``-quoted. The later body is then cut cleanly by the lexer
#: (at an unparenthesised ``case`` pattern's ``)``), neither broken nor open.
_READER_STOPPERS = [
    "grep -n case notes.txt\n",
    "grep -n case notes.txt; ",
    'case "$1"\nin start) :;; esac\n',
    "cat <<$'EOF'\nx\nEOF\n",
]
_STOPPED_FORMS = ["ls > >({B})", "true < <({B})", "ls 2> >({B})", "cat <<< <({B})"]


@pytest.mark.parametrize(
    "command",
    [
        lead + form.format(B="case x in x) rm -rf ~/w;; esac")
        for lead in _READER_STOPPERS
        for form in _STOPPED_FORMS
    ],
)
def test_body_after_reader_stops_keeps_delete_word_test(home: Path, command: str) -> None:
    """A body the reader never read whole keeps the delete-word test (LOW on c3b8331b3)."""
    assert _risk(home, command) >= Risk.HIGH


@pytest.mark.parametrize(
    "command",
    [
        lead + form.format(B="case x in x) touch marker;; esac")
        for lead in _READER_STOPPERS
        for form in _STOPPED_FORMS
    ],
)
def test_harmless_body_after_reader_stops_stays_low(home: Path, command: str) -> None:
    """The same shapes with no delete-capable program keep their base tier."""
    assert _risk(home, command) is Risk.LOW


def test_uncalled_function_redirect_substitution_is_still_walked(home: Path) -> None:
    """The safety net walks a hoisted body no segment walk reached."""
    assert _risk(home, "f(){ ls > >(rm -rf ~); }") >= Risk.HIGH


@pytest.mark.parametrize(
    ("command", "inner"),
    [
        ("ls > >(tee log)", "tee log"),
        ("ls 2> >(grep -v x >&2)", "grep -v x >&2"),
        ("cat < <(ls)", "ls"),
        ("exec > >(tee -a log) 2>&1", "tee -a log"),
        ('while read l; do echo "$l"; done < <(ls)', "ls"),
        ("diff <(ls a) <(ls b) > >(tee out)", "tee out"),
        # Round 1 F2: multi-command and quoted-``)`` bodies are read whole
        # from the original text, not from the lexer's cut segments.
        (
            'while read -r f; do echo "$f"; done < <(git ls-files | grep py)',
            "git ls-files | grep py",
        ),
        ("mapfile -t a < <(ls | sort)", "ls | sort"),
        ("cat < <(ls | sort)", "ls | sort"),
        ("sort < <(ls -1 | grep py)", "ls -1 | grep py"),
        ("make > >(ts | tee log)", "ts | tee log"),
        ("make > >(while read l; do echo $l; done)", "while read l; do echo $l; done"),
        (
            "make 2> >(while IFS= read -r l; do printf '%s\\n' \"$l\"; done >&2)",
            "while IFS= read -r l; do printf '%s\\n' \"$l\"; done >&2",
        ),
        (
            'exec > >(while read l; do echo "$(date) $l"; done)',
            'while read l; do echo "$(date) $l"; done',
        ),
        ("while read l; do :; done < <(ls; ls)", "ls; ls"),
        ("( ls ) > >(cat)", "cat"),
        ("ls > >(sed 's/)/x/')", "sed 's/)/x/'"),
        ('cat < <(echo "a)b")', 'echo "a)b"'),
        ("ls > >(case $x in a) tee a;; *) cat;; esac)", "case $x in a) tee a;; *) cat;; esac"),
        ("x=$(cat < <(ls | sort))", "ls | sort"),
        # Round 2: nested bodies that only MENTION a delete word stay LOW;
        # neither the cut copy nor an unwalked twin is flagged.
        ("x=$(ls > >(grep -c rm | head))", "grep -c rm | head"),
        ("x=`ls < <(git log --grep clean | head)`", "git log --grep clean | head"),
        ('echo $(( $(ls 3> >(echo "mv done")) ))', 'echo "mv done"'),
        (
            "for i in $(f(){ ls 3> >(git log --grep clean | head); }; f); do :; done",
            "git log --grep clean | head",
        ),
        ("a=( $(ls > >(case x in rm) :;; esac)) )", "case x in rm) :;; esac"),
        # S2-1: a compound's trailing redirect body, harmless in either cwd
        ("( cd ~/w; ls ) > >(tee log)", "tee log"),
        ("{ cd ~/w; ls; } 2> >(grep -v x >&2)", "grep -v x >&2"),
    ],
)
def test_benign_redirect_substitution_stays_low(home: Path, command: str, inner: str) -> None:
    assert _risk(home, inner) is Risk.LOW
    assert _risk(home, command) is Risk.LOW


@pytest.mark.parametrize(
    ("text", "bodies"),
    [
        ("cat < <(ls | sort)", ["ls | sort"]),
        ("cat < <(cat <<EOF\n)\nEOF\n) | wc", ["cat <<EOF\n)\nEOF\n"]),
        ('ls > >(echo "$(echo ")")"; tee x)', ['echo "$(echo ")")"; tee x']),
        ('ls > >(echo `echo ")"`)', ['echo `echo ")"`']),
        (
            "ls > >(case x in y) echo esac;; *) tee z;; esac) && ok",
            ["case x in y) echo esac;; *) tee z;; esac"],
        ),
        ("ls > >(case x in\nx) tee a;;\nesac)", ["case x in\nx) tee a;;\nesac"]),
        ("ls > >(echo # )\ntee q)", ["echo # )\ntee q"]),
        ("ls > a<(tee m) b", ["tee m"]),
        ("ls > >(a=(1 2); echo $(( (1+2) )) ${a[1]})", ["a=(1 2); echo $(( (1+2) )) ${a[1]}"]),
        ("ls > >(echo ${x:-$(echo })} ; tee y)", ["echo ${x:-$(echo })} ; tee y"]),
        ("ls > >(time -p case x in x) tee a;; esac)", ["time -p case x in x) tee a;; esac"]),
        # operand substitutions are read whole but not reported (out of scope)
        ("tee >(sort | uniq) > >(cat)", ["cat"]),
        ("( cd s && ls ) 2> >(grep -v x >&2) < <(ls; ls)", ["grep -v x >&2", "ls; ls"]),
        # heredoc data is never a substitution; quoted text is never one either
        ("cat <<EOF > >(tee h)\n> >(not)\nEOF\n", ["tee h"]),
        ("echo '> >(not)' \"> >(not)\"", []),
    ],
)
def test_reader_finds_whole_redirect_bodies(text: str, bodies: list[str]) -> None:
    """The body reader returns exactly the text bash runs as each body."""
    from local_operator.guardrails.resolve import _psub_scan

    _end, status, spans = _psub_scan(text, 0, closing=False)
    assert status == "ok"
    assert [source[start:end] for source, start, end in spans] == bodies


@pytest.mark.parametrize(
    ("text", "bodies"),
    [
        # Round 2 (R2-1): redirect bodies nested in a substitution are read
        # whole by the level that holds the substitution; a nested walk only
        # ever sees the lexer's cut text.
        ("x=$(ls > >(cd s; tee a))", ["cd s; tee a"]),
        ("x=`ls 2> >(cd s && tee a)`", ["cd s && tee a"]),
        ("x=`ls > >(echo \\$HOME; tee a)`", ["echo $HOME; tee a"]),
        ("a=( $(ls &> >(tee a | tee b)) )", ["tee a | tee b"]),
        ("for i in $(cat < <(ls; ls)); do :; done", ["ls; ls"]),
        ("case $(ls > >(case x in x) tee a;; esac)) in *) :;; esac", ["case x in x) tee a;; esac"]),
        ("cat <(ls > >(( cd s; tee a )))", ["( cd s; tee a )"]),
        ("echo $(( $(ls > >(tee a; tee b)) ))", ["tee a; tee b"]),
        # read as commands, then as arithmetic: the body is still reported once
        ("echo $(( 1 + $(( $(ls > >(tee a; tee b)) )) ))", ["tee a; tee b"]),
        ("echo ${x:-$(ls > >(tee a; tee b))}", ["tee a; tee b"]),
        ('echo "$(ls > >(tee a; tee b))"', ["tee a; tee b"]),
        # ``$((`` that is not arithmetic: a command substitution opening a subshell.
        ("echo $(( cd s; ls ) > >(case x in x) tee a;; esac))", ["case x in x) tee a;; esac"]),
        # both levels: the outer body and the one nested in it
        ("ls > >(cat > >(tee a; tee b))", ["cat > >(tee a; tee b)", "tee a; tee b"]),
    ],
)
def test_reader_finds_nested_redirect_bodies(text: str, bodies: list[str]) -> None:
    from local_operator.guardrails.resolve import _psub_scan

    _end, status, spans = _psub_scan(text, 0, closing=False)
    assert status == "ok"
    assert sorted(source[start:end] for source, start, end in spans) == sorted(bodies)


@pytest.mark.parametrize(
    "text",
    [
        'ls > >(echo "unterminated)',
        "ls > >(case x in x y) tee;; esac)",
        "ls > >(case x in x) tee )",
        # a ``case`` word that is an argument fails closed rather than guessing
        "ls > >(grep case x)",
    ],
)
def test_reader_reports_unreadable_bodies(text: str) -> None:
    from local_operator.guardrails.resolve import _psub_scan

    _end, status, spans = _psub_scan(text, 0, closing=False)
    assert status != "ok"
    assert spans and spans[-1][2] == -1
