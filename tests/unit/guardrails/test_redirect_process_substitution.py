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
]


@pytest.mark.parametrize(("command", "inner"), _DANGEROUS)
def test_redirect_substitution_carries_inner_tier(home: Path, command: str, inner: str) -> None:
    inner_risk = _risk(home, inner)
    assert inner_risk is not Risk.LOW  # the row would prove nothing otherwise
    assert _risk(home, command) is inner_risk


@pytest.mark.parametrize(
    "command",
    [
        # unterminated substitution: the body runs to end of text
        "ls > >(rm -rf ~",
        # unterminated quote / backtick inside an otherwise ordinary body
        'ls > >(echo "unterminated)',
        "ls > >(echo `x)",
        "cat < <(echo 'x",
    ],
)
def test_unparseable_redirect_substitution_is_at_least_high(home: Path, command: str) -> None:
    assert _risk(home, command) >= Risk.HIGH


@pytest.mark.parametrize(
    ("command", "inner"),
    [
        ("ls > >(tee log)", "tee log"),
        ("ls 2> >(grep -v x >&2)", "grep -v x >&2"),
        ("cat < <(ls)", "ls"),
        ("exec > >(tee -a log) 2>&1", "tee -a log"),
        ('while read l; do echo "$l"; done < <(ls)', "ls"),
        ("diff <(ls a) <(ls b) > >(tee out)", "tee out"),
    ],
)
def test_benign_redirect_substitution_stays_low(home: Path, command: str, inner: str) -> None:
    assert _risk(home, inner) is Risk.LOW
    assert _risk(home, command) is Risk.LOW
