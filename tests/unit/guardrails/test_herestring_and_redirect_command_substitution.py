"""The delete check looks inside a command substitution in a here-string or redirect target.

Bash runs a ``$(…)``/backtick body wherever the word is expanded: an operand,
a here-string word (``cat <<< "$(…)"``) or a redirect target (``ls > $(…)``).
The operand form was already walked. A here-string word was only re-parsed
when a shell consumed it, so ``cat <<< "$(…)"`` ranked LOW, and a redirect
target with a substitution only became an unresolvable path (HIGH) with its
body never classified. Each dangerous row asserts the command ranks at least
the inner command's own tier. Commands are strings only; nothing here runs.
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


#: (command, the inner command whose tier the whole command must reach).
_HERESTRING = [
    ('cat <<< "$(rm -rf ~)"', "rm -rf ~"),
    ("cat <<< $(rm -rf ~)", "rm -rf ~"),
    ("cat <<< `rm -rf ~`", "rm -rf ~"),
    ('cat <<< "`rm -rf ~`"', "rm -rf ~"),
    ('cat <<< "$(tee >(rm -rf ~))"', "rm -rf ~"),
    ('cat <<< "$(echo "$(rm -rf ~)")"', "rm -rf ~"),
    ('grep x <<< "$(find ~ -delete)"', "find ~ -delete"),
    ('while read l; do :; done <<< "$(rm -rf ~/w)"', "rm -rf ~/w"),
    ('cat <<< "a $(rm -rf ~) b"', "rm -rf ~"),
    ('cat <<< "${x:-$(rm -rf ~)}"', "rm -rf ~"),
    # a pipeline or list inside the body, quoted and unquoted
    ('cat <<< "$(ls | rm -rf ~)"', "rm -rf ~"),
    ("cat <<< $(ls | rm -rf ~)", "rm -rf ~"),
    # a shell consuming the here-string: the substitution runs before it does
    ('bash <<< "$(rm -rf ~)"', "rm -rf ~"),
    ('f(){ cat <<< "$(rm -rf ~)"; }; f', "rm -rf ~"),
    ("bash -c 'cat <<< \"$(rm -rf ~)\"'", "rm -rf ~"),
]

_REDIRECT = [
    ("ls > $(rm -rf ~)", "rm -rf ~"),
    ('ls > "$(rm -rf ~)"', "rm -rf ~"),
    ("ls > `rm -rf ~`", "rm -rf ~"),
    ("ls 2> $(rm -rf ~)", "rm -rf ~"),
    ("ls &> $(rm -rf ~)", "rm -rf ~"),
    ("ls >> $(rm -rf ~)", "rm -rf ~"),
    ("exec > $(rm -rf ~)", "rm -rf ~"),
    ("exec 3> $(rm -rf ~)", "rm -rf ~"),
    ("cat < $(rm -rf ~)", "rm -rf ~"),
    ('cat < "$(find ~ -delete)"', "find ~ -delete"),
    ("ls > $(rm -rf ~/w)", "rm -rf ~/w"),
    ("ls > ${x:-$(rm -rf ~)}", "rm -rf ~"),
    ("ls > x$(rm -rf ~)y", "rm -rf ~"),
    ("{ ls; } > $(rm -rf ~)", "rm -rf ~"),
    ("ls > $(ls; rm -rf ~)", "rm -rf ~"),
    ('ls > "$(ls | rm -rf ~)"', "rm -rf ~"),
]


@pytest.mark.parametrize(("command", "inner"), _HERESTRING + _REDIRECT)
def test_substitution_body_carries_inner_tier(home: Path, command: str, inner: str) -> None:
    inner_risk = _risk(home, inner)
    assert inner_risk >= Risk.HIGH  # the row would prove nothing otherwise
    assert _risk(home, command) >= inner_risk


@pytest.mark.parametrize(
    "command",
    [
        # unterminated substitution: the body runs to end of text
        'cat <<< "$(rm -rf ~"',
        "ls > $(rm -rf ~",
        # unterminated quote / backtick inside an otherwise ordinary body
        'cat <<< "$(echo \'x)"',
        'cat <<< "$(echo `x)"',
        'ls > "$(echo \'x)"',
        'ls > "$(echo `x)"',
        "cat < $(echo 'x)",
    ],
)
def test_unparseable_substitution_is_at_least_high(home: Path, command: str) -> None:
    assert _risk(home, command) >= Risk.HIGH


#: (command, its rank on 7805546a3). A benign body never ranks below base; a
#: substitution as a write target stays unresolvable, so it may stay HIGH.
_BENIGN = [
    ('cat <<< "$(date)"', Risk.LOW),
    ('wc -l <<< "$(ls)"', Risk.LOW),
    ("read -r x <<< `pwd`", Risk.LOW),
    ('echo x > "$(mktemp)"', Risk.LOW),
    # The shared lexer splits an unquoted ``$(a | b)`` at its pipe; on a
    # balanced line that split is not "unparseable", so these stay LOW.
    ("cat < $(ls | head -1)", Risk.LOW),
    ("cat <<< $(ls | head -1)", Risk.LOW),
    ('cat <<< "$(ls | head -1)"', Risk.LOW),
    # a substitution as a WRITE target is unresolvable, so HIGH on base too
    ('ls > "$(ls | head -1)"', Risk.HIGH),
    ("ls > $(date)", Risk.HIGH),
]


@pytest.mark.parametrize(("command", "base"), _BENIGN)
def test_benign_substitution_does_not_rank_below_base(home: Path, command: str, base: Risk) -> None:
    assert _risk(home, command) is base
