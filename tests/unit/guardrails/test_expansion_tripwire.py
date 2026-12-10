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
    verdict = _verdict(tw_home, command)
    assert verdict.risk >= Risk.HIGH
    if verdict.risk is Risk.HIGH:
        assert expansion_tripwire.REASON in verdict.reasons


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
    assert expansion_tripwire.REASON not in verdict.reasons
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
    assert expansion_tripwire.REASON not in trapped.reasons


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
