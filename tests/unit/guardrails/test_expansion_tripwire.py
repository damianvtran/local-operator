"""The expansion tripwire: unexamined shell expansion + delete word => review.

Stopgap ahead of the general expansion-body walk
(``docs/design/guard-expansion-walk.md``). Each class row pins that a command
combining one construct the walker does not examine with a delete-capable
word ranks at least HIGH. The payloads are deliberately harmless (``touch``
markers, a delete word in a non-executing position): the tripwire reads the
raw text, so a row only needs the construct and the word, and this file must
never carry a working spelling of a gap the general walk still has to close.
Real delete payloads appear only where a tier is already CRITICAL/HIGH on
main (the no-drop invariant) or in a trap action, which this stopgap leaves
at its pre-pass tier.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guardrails import classify as classify_mod
from local_operator.guardrails import expansion_tripwire
from local_operator.guardrails.classify import Risk, Verdict, classify_bash
from local_operator.tools.search_guard import lex
from tests.unit.guardrails import test_loop_cd_never_lowers as loop_cd

# The committed corpus's fixtures (its HOME and OWNER's ledger rows), reused
# so the raise-only pin below ranks exactly as that file's base pins were made.
home = loop_cd.home
layout = loop_cd.layout


@pytest.fixture
def tw_home(tmp_path: Path) -> Path:
    home = tmp_path / "tw-home"
    (home / ".local-operator" / "sessions" / "own" / "scratchpad").mkdir(parents=True)
    (home / "repo").mkdir()
    return home


def _rank(root: Path, command: str) -> Risk:
    return _verdict(root, command).risk


def _verdict(root: Path, command: str) -> Verdict:
    pad = root / ".local-operator" / "sessions" / "own" / "scratchpad"
    env = {
        "HOME": str(root),
        "LOCAL_OPERATOR_CONFIG_DIR": str(root / ".local-operator"),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
    }
    return classify_bash(
        command, cwd=str(root / "repo"), env=env, scratchpad=str(pad), session_id="own"
    )


def _tripwire_reasons(verdict: Verdict) -> list[str]:
    return [r for r in verdict.reasons if r.startswith(expansion_tripwire.REASON)]


def _assert_raised(root: Path, command: str) -> None:
    """At least HIGH; when HIGH, the tripwire's generic reason says why."""
    verdict = _verdict(root, command)
    assert verdict.risk >= Risk.HIGH
    if verdict.risk is Risk.HIGH:
        assert _tripwire_reasons(verdict)


# One row per tracked class this stopgap covers, by construct (G, trap action
# strings, is deliberately NOT covered: see the module docstring). The marker payload never deletes:
# the delete word is a ``touch`` operand or ``echo`` text, which is enough for
# a raw-text tripwire and useless as a spelling.
CLASS_ROWS = {
    "A_input_redirect_word": "cat < $(touch marker; echo rm)",
    "A_here_string_word": "cat <<< `touch marker; echo find`",
    "B_backtick_trailing_separator": "x=`touch marker; echo unlink;`",
    "C_arithmetic_substitution": "echo $(( $(touch marker; echo 1) )) rmdir",
    "D_exec_fd_then_shell": "exec 3<<<'touch marker'\nbash <&3\necho shred",
    "E_interpreter_fed_text": "bash < <(echo touch marker) # then git clean",
    "F_case_arm_in_substitution": "echo $(case x in x) touch marker rm;; esac)",
    "H_array_subscript_substitution": "a=(1); [[ -v 'a[$(touch marker; echo rm)]' ]]",
}


@pytest.mark.parametrize("command", list(CLASS_ROWS.values()), ids=list(CLASS_ROWS))
def test_unexamined_expansion_with_delete_word_goes_to_review(tw_home: Path, command: str) -> None:
    _assert_raised(tw_home, command)


@pytest.mark.parametrize("command", list(CLASS_ROWS.values()), ids=list(CLASS_ROWS))
def test_same_construct_without_delete_word_stays_low(tw_home: Path, command: str) -> None:
    """The construct alone is not enough: every delete word swapped out stays LOW."""
    benign = (
        command.replace("rmdir", "date")
        .replace("rm", "ls")
        .replace("find", "date")
        .replace("unlink", "date")
        .replace("shred", "date")
        .replace("git clean", "git status")
    )
    assert not expansion_tripwire.scan(benign).delete_word
    assert _rank(tw_home, benign) is Risk.LOW


def test_case_arm_counts_only_with_the_delete_inside_the_span(tw_home: Path) -> None:
    """F is narrowed: a complete case in a substitution next to an ordinary
    delete the walker already ranks is not a trigger."""
    command = 'echo "$(case a in a) echo;; esac)"; rm -f x'
    assert "case_in_substitution" not in expansion_tripwire.scan(command).constructs
    assert _rank(tw_home, command) is Risk.LOW
    # An unterminated span runs to the end (fail closed).
    assert "case_in_substitution" in expansion_tripwire.scan("x=$(case a in a) rm").constructs


@pytest.mark.parametrize(
    "command",
    [
        "trap 'touch marker; echo rm' EXIT",
        'trap "$cleanup" EXIT; echo rm',
        'tmp=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/t.XXXXXXXX")\n'
        """trap 'rm -rf -- "$tmp"' EXIT""",
    ],
)
def test_trap_actions_are_not_a_trigger(tw_home: Path, command: str) -> None:
    """G stays open in this stopgap, literal or not: the ordinary mktemp-trap
    cleanup would otherwise go to review. A trap keeps its pre-pass tier."""
    assert not expansion_tripwire.scan(command).constructs
    verdict = _verdict(tw_home, command)
    assert not _tripwire_reasons(verdict)
    pad = tw_home / ".local-operator" / "sessions" / "own" / "scratchpad"
    env = {
        "HOME": str(tw_home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(tw_home / ".local-operator"),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
    }
    before = classify_mod._classify_bash_text(
        command, cwd=str(tw_home / "repo"), env=env, scratchpad=str(pad), session_id="own"
    )
    assert verdict.risk is before.risk


def test_literal_trap_cleanup_is_not_raised_above_the_bare_cleanup(tw_home: Path) -> None:
    """The ordinary temp-file cleanup idiom is not raised by the tripwire."""
    bare = _rank(tw_home, 'rm -f "$tmp"')
    trapped = _verdict(tw_home, """trap 'rm -f "$tmp"' EXIT""")
    assert trapped.risk <= bare
    assert not _tripwire_reasons(trapped)


@pytest.mark.parametrize(
    "command",
    [
        # Quoted heredoc bodies are data: a script written to a file.
        "cat > clean.sh <<'EOF'\nrm -rf \"$(ls build)\" `pwd`/out\nEOF",
        'cat > clean.sh <<"EOF"\nfind . -name "$(( $(echo 1) ))" -delete\nEOF',
        # Ordinary substitutions without any delete word.
        'echo "built at $(date)" > stamp.txt',
        "echo `date +%s` > stamp.txt",
        "ls -la $(git rev-parse --show-toplevel)",
    ],
)
def test_benign_rows_stay_low(tw_home: Path, command: str) -> None:
    assert not expansion_tripwire.scan(command).fires
    assert _rank(tw_home, command) is Risk.LOW


@pytest.mark.parametrize(
    "command",
    [
        'w=.worktrees/demo-core-source; id=$(git rev-parse HEAD); find "$w" -print',
        "git branch -vv --list feature/demo-source; id=$(git rev-parse HEAD); find . -type d",
        'printf "%s" "build-sh"; id=$(pwd); find . -print',
    ],
)
def test_hyphenated_name_is_not_a_shell_fed_generated_text(tw_home: Path, command: str) -> None:
    scan = expansion_tripwire.scan(command)
    assert scan.delete_word  # find still counts; only the spurious consumer goes away.
    assert not scan.constructs
    assert _rank(tw_home, command) is Risk.LOW


@pytest.mark.parametrize(
    "consumer",
    [
        ";source",
        " && eval",
        " || .",
        " | /bin/sh",
        "\nbash",
        "; -source",
        "; --sh",
        "; ${name-source}",
        "; ${!name-eval}",
    ],
)
def test_possible_shell_consumer_after_a_name_still_counts(consumer: str) -> None:
    command = f"echo demo-source{consumer} $(echo find)"
    scan = expansion_tripwire.scan(command)
    assert "shell_fed" in scan.constructs and scan.fires


def test_hyphenated_name_does_not_lower_a_real_find_delete(tw_home: Path) -> None:
    command = "w=demo-source; id=$(git rev-parse HEAD); find . -delete"
    assert _rank(tw_home, command) >= Risk.HIGH


def test_quoted_heredoc_boundary_is_structural() -> None:
    """The body is located by the shared lexer, even nested in a substitution."""
    command = "x=\"$(cat <<'EOF'\nrm `x`\nEOF\n)\"; echo ok"
    stripped = expansion_tripwire.without_quoted_heredoc_data(command)
    assert "rm" not in stripped and "EOF" in stripped
    # An UNQUOTED body is expanded by bash, so it is kept.
    unquoted = "cat <<EOF\n$(( $(echo 1) )) rm\nEOF"
    assert expansion_tripwire.without_quoted_heredoc_data(unquoted) == unquoted
    # An unterminated quoted body stays text (fail closed).
    assert lex("cat <<'EOF'\nrm `x`\n").quoted_body_spans == []


def test_quoted_heredoc_body_ends_where_bash_ends_it(tw_home: Path) -> None:
    """Text after the delimiter line is code again and is scanned."""
    command = "cat > f <<'EOF'\nok\nEOF\necho `touch marker` rm"
    assert expansion_tripwire.scan(command).fires
    assert _rank(tw_home, command) >= Risk.HIGH


#: Quoted-delimiter shapes PR #5079 verified against real bash 5.2
#: (``test_arith_shift_not_heredoc.MISREAD``): inside ``((`` the ``<<`` is a
#: shift, so the "body" lines RUN. The lexer still records a quoted span there
#: and marks the line ``open``; the tripwire must not strip that span as data.
ARITH_FRAMED_OPENERS = {
    "dparen_sq": "(( x = 1 <<'E' ))\n{row}\nE",
    "dparen_dq": '(( x = 1 <<"E" ))\n{row}\nE',
    "for_dparen_dq": 'for ((i=1<<"E";i<0;)); do :; done\n{row}\nE',
}


@pytest.mark.parametrize("shape", list(ARITH_FRAMED_OPENERS))
def test_arith_framed_quoted_opener_is_not_stripped(tw_home: Path, shape: str) -> None:
    """Fail closed after #5079: an ``open`` lex keeps every "body" as code."""
    command = ARITH_FRAMED_OPENERS[shape].replace("{row}", "echo `touch marker` rm")
    lexed = lex(command)
    assert lexed.open and lexed.quoted_body_spans  # the misread this guards
    assert expansion_tripwire.without_quoted_heredoc_data(command) == command
    assert expansion_tripwire.scan(command).fires
    assert _rank(tw_home, command) >= Risk.HIGH


#: Seam with #5070: the resolver reads a redirect target's ``<(…)``/``>(…)``
#: body whole and walks it, so the body is examined; a delete word only
#: MENTIONED there is not a reason to raise. ``{w}`` is that word; the
#: dangerous twin puts a real delete in its place, already >= HIGH through
#: the resolver's own walk (the no-drop invariant).
WALKED_REDIRECT_BODIES = {
    "cmdsub_output": "x=$(ls > >({w} | head))",
    "backtick_input": "x=`ls < <({w} | head)`",
    "arith_fd3": "echo $(( $(ls 3> >({w})) ))",
    "function_in_loop": "for i in $(f(){{ ls 3> >({w} | head); }}; f); do :; done",
    "case_in_array": "a=( $(ls > >(case x in y) {w};; esac)) )",
}


@pytest.mark.parametrize("shape", list(WALKED_REDIRECT_BODIES))
def test_redirect_body_the_resolver_walks_is_examined(tw_home: Path, shape: str) -> None:
    benign = WALKED_REDIRECT_BODIES[shape].format(w="grep -c rm")
    assert not expansion_tripwire.scan(benign).fires
    assert _rank(tw_home, benign) is Risk.LOW
    dangerous = WALKED_REDIRECT_BODIES[shape].format(w="rm -rf ~/w")
    assert _rank(tw_home, dangerous) >= Risk.HIGH


@pytest.mark.parametrize(
    "command",
    [
        # Unreadable body (unterminated quote): the tripwire still counts it.
        'x=$(ls > >(echo "rm) `true`',
        # A shell reads the body's OUTPUT: generated text, never examined.
        "bash < <(echo touch marker) # rm",
        # The body itself holds an unexamined construct.
        "ls > >(echo `touch marker; echo rm`)",
    ],
)
def test_redirect_body_left_unread_still_trips(command: str) -> None:
    assert expansion_tripwire.scan(command).fires


@pytest.mark.parametrize(
    ("command", "tier"),
    [
        ("rm -rf ~", Risk.CRITICAL),
        ("rm -rf ~/.ssh", Risk.CRITICAL),
        ("echo $(rm -rf ~)", Risk.CRITICAL),
        ("find ~ -delete", Risk.CRITICAL),
        ("rm -rf /etc", Risk.CRITICAL),
        ('rm -rf "$UNSET_DIR"', Risk.HIGH),
        ("rm -rf ../elsewhere", Risk.HIGH),
    ],
)
def test_no_tier_ever_drops(tw_home: Path, command: str, tier: Risk) -> None:
    """Invariant: the final pass only raises; existing CRITICAL/HIGH rows hold."""
    assert _rank(tw_home, command) is tier
    # Wrapping the same command in an unexamined construct never lowers it.
    assert _rank(tw_home, f"echo `true`; {command}") >= tier


def test_whole_committed_corpus_only_rises(layout: Path) -> None:
    """Every corpus row, both roles: head >= its pinned base tier, and the
    final pass raised none of them (the corpus's measured false-raise count)."""
    lowered, raised = [], []
    for row in loop_cd._rows():
        for role, sid in (("unrelated", loop_cd.UNRELATED), ("owner", loop_cd.OWNER)):
            head = loop_cd._rank(layout, row, sid)
            if head < Risk[row["base"][role]]:
                lowered.append((role, row["base"][role], head.name, row["cmd"][:120]))
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(classify_mod, "classify_bash", classify_mod._classify_bash_text)
                mp.setattr(loop_cd, "classify_bash", classify_mod._classify_bash_text)
                before = loop_cd._rank(layout, row, sid)
            if head != before:
                raised.append((role, before.name, head.name, row["cmd"][:120]))
    assert not lowered, lowered
    assert not raised, raised


# -- review round 1 (PR #5076) ------------------------------------------------
# Every row below keeps the file's marker discipline: the "delete" is a word in
# ``echo`` text or a ``touch`` operand, never a working delete.

#: A quoted heredoc's body is code when a shell reads it (review M2/S1). Each
#: wrapper takes a class row as the body. ``{row}`` is replaced verbatim.
SHELL_FEEDS = {
    "bash_stdin": "bash <<'EOF'\n{row}\nEOF",
    "bash_dq_delim": 'bash <<"EOF"\n{row}\nEOF',
    "sh_dash_s": "sh -s <<'EOF'\n{row}\nEOF",
    "dash_tab_strip": "dash <<-'EOF'\n{row}\nEOF",
    "partly_quoted_delim": "zsh <<E'O'F\n{row}\nEOF",
    "env_ksh": "env ksh <<'EOF'\n{row}\nEOF",
    "cat_pipe_bash": "cat <<'EOF' | bash\n{row}\nEOF",
    "source_dev_stdin": "source /dev/stdin <<'EOF'\n{row}\nEOF",
    "dot_dev_stdin": ". /dev/stdin <<'EOF'\n{row}\nEOF",
    "eval_cat_substitution": "eval \"$(cat <<'EOF'\n{row}\nEOF\n)\"",
    "xargs_sh_c": "xargs -0 sh -c <<'EOF'\n{row}\nEOF",
    "group_piped_to_shell": "{ cat <<'EOF'; } | bash\n{row}\nEOF",
}

#: The same bodies handed to programs that never run them as shell code.
DATA_SINKS = {
    "cat_to_file": "cat > notes.md <<'EOF'\n{row}\nEOF",
    "tee_to_file": 'tee notes.md >/dev/null <<"EOF"\n{row}\nEOF',
    "gh_body_file": "gh pr comment 1 --body-file - <<'EOF'\n{row}\nEOF",
    "body_substitution": "gh pr comment 1 --body \"$(cat <<'EOF'\n{row}\nEOF\n)\"",
    "python_script": "python3 - <<'EOF'\n{row}\nEOF",
    # A shell runs elsewhere in the command, but not this body (the
    # resolver's R5/R6-3 sinks): the body is still data.
    "to_file_then_other_script": "cat > notes.md <<'EOF'\n{row}\nEOF\nbash scripts/x.sh",
    "piped_to_grep_then_shell": "cat <<'EOF' | grep rm; echo ok | bash scripts/x.sh\n{row}\nEOF",
    "dev_null_then_shell": "cat <<'EOF' >/dev/null; echo hi | bash\n{row}\nEOF",
    "git_commit_then_shell": "git commit -F - <<'EOF'\n{row}\nEOF\necho ok | bash",
    "quoted_file_target_then_shell": "cat > \"notes.md\" <<'EOF'\n{row}\nEOF\nbash scripts/x.sh",
    "tee_quoted_file_then_shell": "tee -a \"notes.md\" <<'EOF'\n{row}\nEOF\nbash scripts/x.sh",
    # Write-then-run is declared OPEN (the heredoc's own reader is ``cat``;
    # the resolver's write-then-run gap belongs to the general walk). Pinned
    # so a change to it is a deliberate one.
    "write_then_run_open": "cat > step.sh <<'EOF'\n{row}\nEOF\nbash step.sh",
}


@pytest.mark.parametrize("feed", list(SHELL_FEEDS))
@pytest.mark.parametrize("row", list(CLASS_ROWS))
def test_quoted_heredoc_a_shell_reads_is_scanned(tw_home: Path, feed: str, row: str) -> None:
    command = SHELL_FEEDS[feed].replace("{row}", CLASS_ROWS[row])
    assert expansion_tripwire.without_quoted_heredoc_data(command) == command
    assert expansion_tripwire.scan(command).fires
    # At least HIGH; some feeds (``eval`` of a substitution) already rank HIGH
    # in the resolver, so the tripwire's reason is not required here.
    assert _rank(tw_home, command) >= Risk.HIGH


@pytest.mark.parametrize("sink", list(DATA_SINKS))
@pytest.mark.parametrize("row", list(CLASS_ROWS))
def test_quoted_heredoc_a_non_shell_reads_stays_data(tw_home: Path, sink: str, row: str) -> None:
    command = DATA_SINKS[sink].replace("{row}", CLASS_ROWS[row])
    assert CLASS_ROWS[row] not in expansion_tripwire.without_quoted_heredoc_data(command)
    assert not expansion_tripwire.scan(command).fires
    assert _rank(tw_home, command) is Risk.LOW


@pytest.mark.parametrize(
    "command",
    [
        "find . -name '*.py' -print",  # ``.`` as an operand, not the builtin
        "ls run.sh scripts/build.sh",  # a script NAME is not a shell
        "git add . && git status",
    ],
)
def test_shell_consumer_needs_a_shell_word(command: str) -> None:
    assert not expansion_tripwire._shell_consumes(command)


#: Spellings inside the claimed classes the first head missed (review S4).
S4_ROWS = {
    "A_here_string_text_before_sub": 'cat <<< "x $(touch marker; echo rm)"',
    "A_here_string_mixed_quotes": "cat <<< 'a'\" b $(touch marker; echo rm)\"",
    "A_quoted_word_with_space": 'cat < "a b$(touch marker; echo rm)"',
    "A_escaped_space": "cat < a\\ b$(touch marker; echo rm)",
    "A_ansi_c_word_with_space": "cat < $'a b'$(touch marker; echo rm)",
    "A_line_continuation_after_redirect": "cat <\\\n$(touch marker; echo rm)",
    "A_line_continuation_here_string": 'cat <<<\\\n"$(touch marker; echo rm)"',
    "E_dot_builtin_process_substitution": ". <(echo touch marker) # rm",
    "H_subshell_substitution_in_subscript": "a=(1); [[ -v 'a[$((touch marker) )]' ]] # rm",
    # Review R2-1: a ``${…}`` target word with a blank or tab before the
    # substitution (the first head's ``${`` alternative, lost in round 1).
    "A_brace_default_blank": "cat < ${x:-a b $(touch marker; echo rm)}",
    "A_brace_default_tab": "cat < ${x:-a\tb $(touch marker; echo rm)}",
    "A_brace_alternate_here_string": "cat <<< ${x:+ $(touch marker; echo rm)}",
    "A_brace_pattern_substitution": "cat < ${x/ /$(touch marker; echo rm)}",
    "A_brace_exec_fd": "exec 3< ${x:-a b $(touch marker; echo rm)}",
    "A_brace_backtick": "cat < ${x:-a b `touch marker; echo rm`}",
}


@pytest.mark.parametrize("command", list(S4_ROWS.values()), ids=list(S4_ROWS))
def test_s4_spellings_inside_claimed_classes(tw_home: Path, command: str) -> None:
    assert expansion_tripwire.scan(command).fires
    _assert_raised(tw_home, command)


@pytest.mark.parametrize(
    "command",
    [
        # Arithmetic is not a substitution, in a subscript or a redirect word.
        'echo "${a[$((i+1))]}"; rm -f x',
        "echo hi > $((n+1)).log; rm -f x",
        # A here-string with no substitution in its word.
        'cat <<< "a b c"; rm -f x',
        # A ``${…}`` target word with blanks and no substitution in it.
        "cat < ${x:-a b}; rm -f x",
        "cat < ${x:-a b}.log $(date); rm -f x",
    ],
)
def test_arithmetic_and_plain_words_are_no_substitution(tw_home: Path, command: str) -> None:
    assert not expansion_tripwire.scan(command).constructs
    assert not _tripwire_reasons(_verdict(tw_home, command))


#: Interpreter file-API deletes (review S2): delete-capable for the tripwire.
API_DELETE_WORDS = [
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "shutil.rmtree",
    "shutil.move",
    "pathlib.Path(p).unlink(",
    "Path(p).rmdir(",
    "fs.rm(",
    "fs.rmSync(",
    "fs.unlink(",
    "fs.unlinkSync(",
    "fs.rmdir(",
    "subprocess.run(['rm'",
    "subprocess.call('rm",
]


@pytest.mark.parametrize("word", API_DELETE_WORDS)
def test_interpreter_api_delete_is_delete_capable(tw_home: Path, word: str) -> None:
    command = f'cat < $(touch marker; echo "{word}")'
    assert expansion_tripwire.scan(command).delete_word
    _assert_raised(tw_home, command)


@pytest.mark.parametrize(
    "command",
    ["echo `date` > f; python3 -c 'a = [1]; a.remove(1)'", "echo `date`; os.removable"],
)
def test_ordinary_method_names_are_not_api_deletes(command: str) -> None:
    assert not expansion_tripwire.scan(command).delete_word


# -- exec counts only when a later read can use the descriptor ------------------
#
# Merge-gate failure on #5076: main's ``exec 2>/dev/null; rm -rf …`` cwd row
# (test_resolver_pwd_tracking ``exec-fd-only``) went to review because any
# ``exec`` redirect counted. Output-only re-pointing parks nothing a later
# read can run, so it does not count; an input-capable redirect still does,
# wherever it sits in the exec's simple command.


def _base_risk(root: Path, command: str) -> Risk:
    """The tier before the tripwire pass (main's ``classify_bash`` body)."""
    pad = root / ".local-operator" / "sessions" / "own" / "scratchpad"
    env = {
        "HOME": str(root),
        "LOCAL_OPERATOR_CONFIG_DIR": str(root / ".local-operator"),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
    }
    return classify_mod._classify_bash_text(
        command, cwd=str(root / "repo"), env=env, scratchpad=str(pad), session_id="own"
    ).risk


#: The three spellings the gate-failure fix names; each is LOW before the pass.
EXEC_OUTPUT_ONLY_LOW = {
    "stderr_to_null": "exec 2>/dev/null; rm -rf build",
    "stdout_log_stderr_dup": "exec >log 2>&1; rm -rf build",
    "close_fd": "exec 3>&-; rm -rf build",
}


@pytest.mark.parametrize(
    "command", list(EXEC_OUTPUT_ONLY_LOW.values()), ids=list(EXEC_OUTPUT_ONLY_LOW)
)
def test_exec_output_only_redirect_stays_low(tw_home: Path, command: str) -> None:
    assert _base_risk(tw_home, command) is Risk.LOW
    assert _rank(tw_home, command) is Risk.LOW


EXEC_OUTPUT_ONLY = {
    **EXEC_OUTPUT_ONLY_LOW,
    "close_input_fd": "exec 3<&-; rm -rf build",
    "append_both": "exec &>>log; rm -rf build",
    "clobber_and_append": "exec 3>|out 4>>more; rm -rf build",
    "named_fd_output_and_close": "exec {fd}>log {fd}>&-; rm -rf build",
    "save_and_restore_stdout": "exec 3>&1; exec 1>&3 3>&-; rm -rf build",
    "quoted_target": 'exec 2>"$LOG"; rm -rf build',
    "arithmetic_target": "exec 2>$((n+1)).log; rm -rf build",
    "subshell": "( exec 2>/dev/null ); rm -rf build",
    # A later line's redirect is its own (null) command, not exec's.
    "input_on_a_later_line": "exec 2>/dev/null\n3<in; rm -rf build",
}


@pytest.mark.parametrize("command", list(EXEC_OUTPUT_ONLY.values()), ids=list(EXEC_OUTPUT_ONLY))
def test_exec_output_only_redirect_is_not_counted(tw_home: Path, command: str) -> None:
    """Not counted, so the pass leaves the tier where the resolver put it
    (some targets, ``"$LOG"`` or ``$((n+1)).log``, are HIGH there already)."""
    assert "exec_redirect" not in expansion_tripwire.scan(command).constructs
    verdict = _verdict(tw_home, command)
    assert not _tripwire_reasons(verdict)
    assert verdict.risk is _base_risk(tw_home, command)


#: Harmless payloads (an ``echo``'d delete word), as in :data:`CLASS_ROWS`.
EXEC_INPUT = {
    "stdin": "exec <in; echo rm",
    "stdin_no_blank": "exec<in; echo rm",
    "fd0": "exec 0<in; echo rm",
    "fd_then_shell": "exec 3<in; bash <&3; echo shred",
    "read_write": "exec 3<>in; echo rm",
    "here_string": "exec 3<<<'touch marker'; echo rm",
    "heredoc": "exec 3<<E\ntouch marker\nE\necho rm",
    "dup_input": "exec 3<&0; echo rm",
    "move_input": "exec 0<&3-; echo rm",
    "named_fd": "exec {fd}<in; echo rm",
    "named_fd_read_write": "exec {fd}<>in; echo rm",
    # Mixed with output redirects: every redirect of the exec is read.
    "after_output": "exec 2>/dev/null 3<in; echo rm",
    "after_output_dup": "exec >log 2>&1 0<in; echo rm",
    "after_end_of_options": "exec 2>/dev/null -- 3<in; echo rm",
    "after_empty_expansion": "exec 2>/dev/null $EMPTY 3<in; echo rm",
    # A separator inside a target word does not end the exec early.
    "after_quoted_separator": 'exec 2>"a;b" 3<in; echo rm',
    "after_brace_separator": "exec 2>${x:-a;b} 3<in; echo rm",
    "after_escaped_separator": "exec 2>a\\;b 3<in; echo rm",
    "after_arithmetic": "exec 2>$((1)) 3<in; echo rm",
    # Unreadable output targets fail closed.
    "process_substitution_target": "exec 3>(cat); echo rm",
    "unclosed_quote_target": "exec 2>'a 3<in; echo rm",
}


@pytest.mark.parametrize("command", list(EXEC_INPUT.values()), ids=list(EXEC_INPUT))
def test_exec_input_redirect_still_counts(tw_home: Path, command: str) -> None:
    """Counted and at least HIGH; where the resolver left it LOW, the exec
    kind in the tripwire's reason is what raised it."""
    scanned = expansion_tripwire.scan(command)
    assert "exec_redirect" in scanned.constructs and scanned.fires
    verdict = _verdict(tw_home, command)
    assert verdict.risk >= Risk.HIGH
    if _base_risk(tw_home, command) is Risk.LOW:
        assert any(
            expansion_tripwire.KINDS["exec_redirect"] in r for r in _tripwire_reasons(verdict)
        )


def test_exec_reason_names_the_kind_and_no_command_text(tw_home: Path) -> None:
    reasons = _tripwire_reasons(_verdict(tw_home, "exec 2>/dev/null 3<in; echo rm"))
    assert reasons == [
        f"{expansion_tripwire.REASON} ({expansion_tripwire.KINDS['exec_redirect']}) "
        "and a delete-capable token (not proof of deletion); review the whole command"
    ]
    assert "/dev/null" not in reasons[0] and "in;" not in reasons[0]


# -- the judge is told why (review R1-m2) --------------------------------------

_RAISED = "cat < $(touch marker; echo rm)"
_KIND = expansion_tripwire.KINDS["redirect_word"]


def test_reason_names_the_construct_kind_and_no_command_text(tw_home: Path) -> None:
    reasons = _tripwire_reasons(_verdict(tw_home, _RAISED))
    assert len(reasons) == 1
    assert reasons[0] == (
        f"{expansion_tripwire.REASON} ({_KIND}) and a delete-capable token "
        "(not proof of deletion); review the whole command"
    )
    assert "marker" not in reasons[0] and "touch" not in reasons[0]


@pytest.mark.parametrize(
    ("command", "signals"),
    [
        (
            "bash -c 'free=$(df -k .); (( free > 20 )); true'; "
            "id=$(git rev-parse HEAD); find . -type f -print",
            ["arithmetic", "shell_fed"],
        ),
        ("ls scripts/test_task.sh; id=$(git rev-parse HEAD); find . -type d -print", ["shell_fed"]),
        # Actual nesting still needs review; the raw scan proves only ordering.
        ("echo $(( $(echo find) + 1 ))", ["arithmetic"]),
    ],
)
def test_expansion_signals_do_not_claim_nesting_or_execution(
    tw_home: Path, command: str, signals: list[str]
) -> None:
    scan = expansion_tripwire.scan(command)
    assert scan.fires and scan.constructs == signals
    verdict = _verdict(tw_home, command)
    assert verdict.risk is Risk.HIGH
    assert _tripwire_reasons(verdict) == [scan.reason]
    assert scan.reason.startswith("potential unexamined shell expansion")
    if "arithmetic" in signals:
        assert "arithmetic opener before a substitution" in scan.reason
    if "shell_fed" in signals:
        assert "possible shell name" in scan.reason and "before generated text" in scan.reason
    assert "delete-capable token (not proof of deletion)" in scan.reason
    assert scan.reason.endswith("review the whole command")
    assert all(word not in scan.reason for word in ("free", "test_task", "rev-parse", "find"))


@pytest.fixture
def guard_env(tw_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state = tw_home / ".local-operator"
    (state / "rules").mkdir(parents=True, exist_ok=True)
    (state / "config.yml").write_text("version: 1\nvalues: {}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tw_home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    return tw_home


def _ctx(home: Path):
    from local_operator.guardrails.check import CallContext

    pad = home / ".local-operator" / "sessions" / "own" / "scratchpad"
    return CallContext(
        cwd=str(home / "repo"), env={"HOME": str(home)}, scratchpad=str(pad), session_id="own"
    )


@pytest.mark.asyncio
async def test_judge_prompt_carries_the_tripwire_reason(guard_env: Path) -> None:
    from local_operator.guardrails.check import GuardSettings, check_tool_call

    briefs: list[str] = []

    async def judge(system_prompt: str, brief: str) -> str:
        briefs.append(brief)
        return "BLOCK\nnot shown why"

    outcome = await check_tool_call(
        "bash",
        {"command": _RAISED},
        _ctx(guard_env),
        judge=judge,
        settings=GuardSettings(rules_dirs=(guard_env / ".local-operator" / "rules",)),
    )
    assert outcome is not None and outcome.blocked
    assert len(briefs) == 1
    assert f"whole command: {expansion_tripwire.REASON} ({_KIND})" in briefs[0]


def test_preview_shows_the_tripwire_reason(guard_env: Path) -> None:
    from local_operator.guardrails.check import GuardSettings
    from local_operator.guardrails.preview import preview_tool_call

    report = preview_tool_call(
        "bash",
        {"command": _RAISED},
        _ctx(guard_env),
        settings=GuardSettings(rules_dirs=(guard_env / ".local-operator" / "rules",)),
    )
    assert report.builtin_risk.upper() == "HIGH"
    facts = [f for f in report.builtin_facts if expansion_tripwire.REASON in f]
    reason = (
        f"{expansion_tripwire.REASON} ({_KIND}) and a delete-capable token "
        "(not proof of deletion); review the whole command"
    )
    # Since #5162 main also names a call-level review cause on the targets
    # line (``check._targets_text``), so the reason reaches the reviewer
    # there too; this PR's ``whole command:`` fact stays the explicit row.
    assert facts == [f"Flagged targets: call-level review: {reason}", f"whole command: {reason}"]
    assert all(fact in report.render() for fact in facts)


# -- linear time (review S5) ---------------------------------------------------


def _best(fn, command: str, runs: int = 5) -> float:
    import time

    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        fn(command)
        best = min(best, time.perf_counter() - start)
    return best


_SIZE = 100_000
LONG_INPUTS = {
    # The reviewers' quadratic shapes, at 100 KB: one quoted run of redirect
    # operators, of shell words and of construct openers, each beside a delete
    # word. (A quoted run of ``((`` is left out: the resolver alone takes
    # seconds on it at base, a pre-existing cost this pass does not change;
    # ``test_scan_grows_linearly`` covers this pass on it.)
    "quoted_redirect_ops": "echo '" + "<" * _SIZE + "' rm",
    "quoted_shell_words": "echo '" + "sh " * (_SIZE // 3) + "' rm",
    "quoted_construct_openers": "echo '" + "<a $(x) a[ `" * (_SIZE // 12) + "' rm",
    # Review R2-6: a quoted run of backslash-escaped operators. (A run of
    # unclosed ``${`` words is left out like ``((``: the resolver alone takes
    # about a minute on it at base; ``test_scan_grows_linearly`` covers it.)
    "quoted_escaped_operators": "printf '%s' '" + "<\\" * (_SIZE // 2) + "' rm",
    "quoted_escaped_gt_operators": "printf '%s' '" + ">\\" * (_SIZE // 2) + "' rm",
    "base64_echo": "echo '" + "QUJD" * (_SIZE // 4) + "' | base64 -d > out.bin",
}


@pytest.mark.parametrize("command", list(LONG_INPUTS.values()), ids=list(LONG_INPUTS))
def test_long_input_classifies_in_under_twice_the_base(tw_home: Path, command: str) -> None:
    """The final pass adds less than the resolver's own time (head < 2x base)."""
    pad = tw_home / ".local-operator" / "sessions" / "own" / "scratchpad"

    def base(c: str) -> object:
        return classify_mod._classify_bash_text(
            c,
            cwd=str(tw_home / "repo"),
            env={"HOME": str(tw_home)},
            scratchpad=str(pad),
            session_id="own",
        )

    assert _best(expansion_tripwire.scan, command) < _best(base, command)


@pytest.mark.parametrize(
    "unit",
    [
        "<",
        "sh ",
        "demo-source ",
        "(( ",
        "a[",
        "git ",
        "case ",
        "$(x) ",
        '<"',
        # Review R2-6 and R2-1's ``${…}`` piece.
        "<\\",
        ">\\",
        '"<\\',
        "\\\\<",
        "<${a ",
        "<${a\\",
        # Many quoted heredocs beside a shell word: the consumer check.
        "cat > f <<'E'\n`x` rm\nE\nbash g\n",
        "gh c --body \"$(cat <<'E'\n`x` rm\nE\n)\"; bash g\n",
        # Walked redirect bodies (#5070 seam), plain and read from backticks.
        "ls > >(grep x) `y`; ",
        "x=`ls < <(grep x)`; ",
        # The exec reader: one long exec command, many short ones, and
        # unclosed target words it has to give up on.
        "exec 2>a ",
        "exec 2>a; ",
        "exec exec ",
        'exec 2>"',
        "exec 2>${a ",
    ],
)
def test_scan_grows_linearly(unit: str) -> None:
    """Quadrupling the input at most ~quadruples the scan (a quadratic scan
    would take 16x); a generous 8x bound keeps timer noise out."""
    small = unit * (25_000 // len(unit)) + " rm x"
    large = unit * (100_000 // len(unit)) + " rm x"
    assert _best(expansion_tripwire.scan, large) < 8 * max(
        _best(expansion_tripwire.scan, small), 1e-3
    )
