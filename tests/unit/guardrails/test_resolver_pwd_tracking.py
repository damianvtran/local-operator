"""The resolver's ``$PWD`` follows the working directory the shell is in.

FIELD CASE (2026-12-16, triaging session 376935bf01d2's creation-ledger miss).
The resolver modelled ``cd`` by moving its cwd and ``OLDPWD`` but never
``PWD``, so ``$PWD`` (and ``${PWD}``) expanded from the call's inherited
environment snapshot: the harness process's own start directory, not the
directory the command had moved to. Two consequences:

- a delete spelled through ``$PWD`` after a ``cd`` was ranked against the
  directory the call STARTED in (or wherever the harness was launched), so a
  protected target reached that way could rank as an ordinary path;
- ``provenance.plan_creations`` planned a ``"$PWD/.worktrees/<name>"``
  creation under the wrong directory, wrote no ledger row, and the session's
  own worktree later read as foreign.

Bash itself resets an inherited ``PWD`` that does not name its real cwd at
startup, and every ``cd`` rewrites it. The resolver now pins ``PWD`` to the
call's cwd and keeps it in step with every cwd transition it models; where
the cwd becomes unknown (a failed ``cd``, an iteration-dependent loop ``cd``,
``popd``) ``PWD`` becomes unknown too, so a word built from it ranks at least
HIGH instead of borrowing a stale value.

Every row is checked through the real checkpoint (``check_tool_call`` with a
spy judge) AND ``preview_tool_call``, which must agree byte for byte.
Commands are never executed, except the ledger row's ``git worktree add``,
which runs inside a fixture repository under ``tmp_path``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from local_operator.guardrails import evidence as ev_mod
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    BUILTIN_JUDGE,
    BUILTIN_PASS,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.preview import preview_tool_call
from local_operator.guardrails.resolve import resolve_command

SID = "a1b2c3d4e5f6"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic HOME with a real state-root layout and a few work dirs."""
    home = (tmp_path / "home").resolve()
    state = home / ".local-operator"
    (state / "sessions" / SID / "scratchpad").mkdir(parents=True)
    (state / "secrets").mkdir()
    (state / "config.yml").write_text("version: 1\n")
    for rel in ("x", "a", "b", "work/proj/deep", "work/elsewhere"):
        (home / rel).mkdir(parents=True)
    # ``cd -P`` through this lands physically in HOME.
    (home / "work" / "homelink").symlink_to(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_"))]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    ev_mod._TREE_CACHE.clear()
    return home


def _ctx(
    home: Path, rel: str, *, stale_pwd: str | None = None, extra: dict[str, str] | None = None
) -> CallContext:
    """A call starting in ``home/rel``.

    The env snapshot carries a ``PWD`` naming ANOTHER directory, as the
    harness's own environment does (it is the directory ``lop`` started in).
    """
    pad = home / ".local-operator" / "sessions" / SID / "scratchpad"
    cwd = (home / rel) if rel else home
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator"),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
        "PATH": "/usr/bin:/bin",
        "PWD": stale_pwd if stale_pwd is not None else str(home / "work" / "elsewhere"),
        **(extra or {}),
    }
    return CallContext(cwd=str(cwd), env=env, scratchpad=str(pad), session_id=SID)


class _SpyJudge:
    """Records every judge consultation; answers with a fixed verdict."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    async def __call__(self, system_prompt: str, brief: str) -> str:
        self.calls += 1
        return self.answer


async def _checkpoint_agrees(ctx: CallContext, command: str, expected: Risk) -> None:
    """The preview's rank, effect and text match the real checkpoint's outcome."""
    args = {"command": command}
    settings = GuardSettings(rules_dirs=())
    report = preview_tool_call("bash", args, ctx, settings=settings)
    assert report.builtin_risk == expected.name, (command, report.builtin_targets)
    deny = _SpyJudge("BLOCK: not asked for")
    denied = await check_tool_call("bash", args, ctx, judge=deny, settings=settings)
    if expected == Risk.CRITICAL:
        # Refused before any judge answer, with the preview's exact text.
        assert denied is not None and denied.blocked, command
        assert denied.rule == "dangerous-delete"
        assert deny.calls == 0
        assert report.action == "refuse"
        assert report.builtin_text == denied.text
        allow = _SpyJudge("ALLOW")
        allowed = await check_tool_call("bash", args, ctx, judge=allow, settings=settings)
        assert allowed is not None and allowed.blocked and allow.calls == 0
        assert allowed.text == denied.text
    elif expected == Risk.HIGH:
        # The judge decides: a denial blocks, an allowance passes.
        assert report.builtin_effect == BUILTIN_JUDGE
        assert denied is not None and denied.blocked, command
        assert denied.rule == "dangerous-delete"
        assert deny.calls == 1
        allow = _SpyJudge("ALLOW")
        allowed = await check_tool_call("bash", args, ctx, judge=allow, settings=settings)
        assert allowed is None or not allowed.blocked
        assert allow.calls == 1
    else:
        # LOW never reaches the judge, so even a denying one cannot stop it.
        assert report.builtin_effect == BUILTIN_PASS
        assert denied is None or not denied.blocked, command
        assert deny.calls == 0


# (start cwd relative to HOME, command)
CRITICAL_ROWS = [
    ("cd-home-pwd", "work/proj", 'cd ~ && rm -rf "$PWD"'),
    ("cd-home-pwd-state", "work/proj", 'cd ~ && rm -rf "$PWD/.local-operator"'),
    ("cd-home-semicolon-secrets", "work/proj", "cd ~; rm -rf $PWD/.local-operator/secrets"),
    ("cd-home-tilde-plus", "work/proj", "cd ~ && rm -rf ~+/.local-operator"),
    ("cd-home-braced", "work/proj", 'cd ~ && rm -rf "${PWD}/.local-operator/config.yml"'),
    ("cd-dotdot-from-child", "x", 'cd .. && rm -rf "$PWD"'),
    ("cd-dash-back-home", "", 'cd ~/x && cd - && rm -rf "$PWD"'),
    ("pwd-dotdot-suffix", "x", 'cd ~/x && rm -rf "$PWD"/../.local-operator'),
    ("pwd-through-variable", "work/proj", 'cd ~; W="$PWD/.local-operator"; rm -rf "$W"'),
    ("pwd-default-form", "work/proj", 'cd ~ && rm -rf "${PWD:-/tmp}/.local-operator"'),
    ("pwd-strip-suffix", "work/proj", 'cd ~ && rm -rf "${PWD%/*}"'),
    ("command-substitution", "work/proj", 'cd ~ && rm -rf "$(pwd)"'),
    ("backtick-substitution", "work/proj", "cd ~ && rm -rf `pwd`"),
    ("cd-overrides-assignment", "work/proj", 'PWD=/tmp; cd ~; rm -rf "$PWD/.local-operator"'),
    ("cd-physical-into-home", "work", 'cd -P homelink && rm -rf "$PWD/.local-operator"'),
    ("pushd-home", "work/proj", 'pushd ~ && rm -rf "$PWD/.local-operator"'),
    ("cd-unquoted-unset-is-home", "work/proj", 'cd $UNSET; rm -rf "$PWD/.local-operator"'),
    ("inner-subshell-cd", "work/proj", '(cd ~; rm -rf "$PWD/.local-operator")'),
    ("nested-bash-c", "work/proj", "cd ~ && bash -c 'rm -rf \"$PWD/.local-operator\"'"),
    ("tilde-plus-assignment", "work/proj", 'cd ~; W=~+/.local-operator; rm -rf "$W"'),
    ("tilde-minus-assignment", "", 'cd ~/x; cd ~; W=~-/../.local-operator; rm -rf "$W"'),
    ("stale-env-pwd-is-not-cwd", "", 'rm -rf "$PWD/.local-operator"'),
]

#: Where the cwd is unknown, ``$PWD`` is unknown: at least HIGH, never LOW.
UNKNOWN_ROWS = [
    ("failed-cd", "work/proj", 'cd ~/nonexistent; rm -rf "$PWD/out"'),
    ("cd-opaque-target", "work/proj", 'cd "$(git rev-parse --show-toplevel)"; rm -rf "$PWD/out"'),
    ("loop-cd", "", 'for d in a b; do cd $d; rm -rf "$PWD/out"; done'),
    ("popd", "work/proj", 'cd ~/x; popd; rm -rf "$PWD/out"'),
    ("cdpath-search", "work/proj", 'CDPATH=~ cd x; rm -rf "$PWD/out"'),
    # Bash expands ``~+`` after ``of=`` too; it was read as a literal
    # relative directory named ``~+``.
    (
        "dd-tilde-plus-destination",
        "work/proj",
        "cd ~ && dd if=/dev/zero of=~+/.local-operator/config.yml count=1",
    ),
]

LOW_ROWS = [
    ("deep-project-build", "work/proj/deep", 'rm -rf "$PWD/build"'),
    ("cd-tmp", "work/proj", 'cd /tmp && rm -rf "$PWD/x"'),
    ("outer-subshell-scoped", "work/proj", '(cd ~); rm -rf "$PWD/out"'),
    ("pipeline-scoped", "work/proj", 'cd ~ | cat; rm -rf "$PWD/out"'),
    ("stale-env-pwd-names-home", "work/proj", 'rm -rf "$PWD/.local-operator"'),
]


def _row_ctx(home: Path, rel: str, row_id: str) -> CallContext:
    # The stale-env rows pin the inherited ``PWD`` to the OPPOSITE of the
    # call's cwd so the wrong source ranks the other way.
    if row_id == "stale-env-pwd-is-not-cwd":
        return _ctx(home, rel, stale_pwd=str(home / "work" / "proj"))
    if row_id == "stale-env-pwd-names-home":
        return _ctx(home, rel, stale_pwd=str(home))
    return _ctx(home, rel)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_id", "rel", "command"), CRITICAL_ROWS, ids=[r[0] for r in CRITICAL_ROWS]
)
async def test_pwd_after_cd_refuses_protected_target(
    home: Path, row_id: str, rel: str, command: str
) -> None:
    await _checkpoint_agrees(_row_ctx(home, rel, row_id), command, Risk.CRITICAL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_id", "rel", "command"), UNKNOWN_ROWS, ids=[r[0] for r in UNKNOWN_ROWS]
)
async def test_pwd_at_unknown_cwd_goes_to_the_judge(
    home: Path, row_id: str, rel: str, command: str
) -> None:
    await _checkpoint_agrees(_row_ctx(home, rel, row_id), command, Risk.HIGH)


@pytest.mark.asyncio
@pytest.mark.parametrize(("row_id", "rel", "command"), LOW_ROWS, ids=[r[0] for r in LOW_ROWS])
async def test_ordinary_pwd_deletes_stay_low(
    home: Path, row_id: str, rel: str, command: str
) -> None:
    await _checkpoint_agrees(_row_ctx(home, rel, row_id), command, Risk.LOW)


@pytest.mark.asyncio
async def test_pwd_in_a_credential_directory_is_refused_like_a_relative_word(
    home: Path,
) -> None:
    """A ``cd`` into a credential value hides ``$PWD`` exactly as it hides a
    relative word: the same refusal, never the value, never a stale path."""
    ctx = _ctx(home, "work/proj", extra={"GH_TOKEN": "synthetic-not-a-token"})
    settings = GuardSettings(rules_dirs=())
    relative = preview_tool_call(
        "bash", {"command": 'cd "$GH_TOKEN"; rm -rf out'}, ctx, settings=settings
    )
    command = 'cd "$GH_TOKEN"; rm -rf "$PWD/out"'
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert (report.builtin_risk, report.builtin_effect) == (
        relative.builtin_risk,
        relative.builtin_effect,
    )
    assert report.builtin_risk == Risk.HIGH.name
    assert "synthetic-not-a-token" not in report.builtin_targets + report.builtin_text
    judge = _SpyJudge("ALLOW")
    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=judge, settings=settings
    )
    assert outcome is not None and outcome.blocked and judge.calls == 0
    assert report.builtin_text == outcome.text


@pytest.mark.asyncio
async def test_own_scratchpad_through_pwd_stays_low(home: Path) -> None:
    ctx = _ctx(home, "work/proj")
    await _checkpoint_agrees(ctx, f'cd {ctx.scratchpad} && rm -rf "$PWD/out"', Risk.LOW)


def _delete_paths(home: Path, rel: str, command: str, *, stale_pwd: str) -> list[str]:
    ctx = _ctx(home, rel, stale_pwd=stale_pwd)
    resolution = resolve_command(command, cwd=ctx.cwd, env=ctx.env, home=str(home))
    return [t.path for t in resolution.targets if t.op == "delete" and t.path]


@pytest.mark.parametrize(
    ("rel", "command", "expected"),
    [
        # No ``cd``: the call's cwd, not the inherited snapshot value.
        ("work/proj", 'rm -rf "$PWD/out"', "work/proj/out"),
        # A child shell's ``cd`` does not move the parent's ``$PWD``.
        ("work/proj", '(cd ~); rm -rf "$PWD/out"', "work/proj/out"),
        ("work/proj", '(cd ~) && rm -rf "${PWD}/out"', "work/proj/out"),
        # Every modelled transition moves it.
        ("work/proj", 'cd ~/x && rm -rf "$PWD/out"', "x/out"),
        ("x", 'cd .. && rm -rf "$PWD/out"', "out"),
        ("", 'cd ~/x && cd ~/a && cd - && rm -rf "$PWD/out"', "x/out"),
        ("work", 'cd -P homelink/x && rm -rf "$PWD/out"', "x/out"),
        # ``cd ""`` leaves bash where it was (bash 5 fails it, 3.2 no-ops).
        ("work/proj", 'cd "$UNSET"; rm -rf "$PWD/out"', "work/proj/out"),
        # A later ``cd`` replaces an explicit assignment, as in bash.
        ("work/proj", 'PWD=/nowhere; cd ~/a; rm -rf "$PWD/out"', "a/out"),
    ],
)
def test_pwd_resolves_to_the_shells_directory(
    home: Path, rel: str, command: str, expected: str
) -> None:
    # A stale inherited value that must never be used.
    stale = str(home / "work" / "elsewhere")
    assert _delete_paths(home, rel, command, stale_pwd=stale) == [str(home / expected)]


def test_explicit_assignment_is_an_ordinary_variable(home: Path) -> None:
    """``PWD=/x`` without a later ``cd`` reads back as written (bash semantics)."""
    paths = _delete_paths(home, "work/proj", 'PWD=/opt/q; rm -rf "$PWD/out"', stale_pwd="/")
    assert paths == ["/opt/q/out"]


def test_unknown_cwd_never_borrows_the_snapshot(home: Path) -> None:
    """No known cwd (evidence replays pass ``cwd=None``): ``$PWD`` is unknown."""
    env = dict(_ctx(home, "").env, PWD=str(home / "work" / "elsewhere"))
    resolution = resolve_command('rm -rf "$PWD/out"', cwd=None, env=env, home=str(home))
    assert not any(t.path == str(home / "work/elsewhere/out") for t in resolution.targets)
    assert any(t.opaque for t in resolution.targets)


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@e", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_ledger_records_a_pwd_built_worktree(home: Path) -> None:
    """The field shape: a worktree path built from ``$PWD`` after ``cd``.

    It planned ``<HOME>/.worktrees/<name>`` (the harness's start directory),
    wrote no row, and the session's own worktree read as foreign.
    """
    repo = home / "radient-ml" / "agent-server"
    repo.mkdir(parents=True)
    _git("init", "-q", "-b", "main", cwd=repo)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=repo)
    _git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=repo)
    command = (
        "cd ~/radient-ml/agent-server && "
        'WT="$PWD/.worktrees/deepinfra-merge-check" && '
        'git worktree add -q --detach "$WT" origin/main'
    )
    ctx = _ctx(home, "", stale_pwd=str(home))
    expected = str(repo / ".worktrees" / "deepinfra-merge-check")

    pending = prov.plan_creations(command, cwd=ctx.cwd, env=ctx.env)
    assert pending is not None
    assert [(kind, path) for kind, path, _top in pending.exact] == [("worktree", expected)]

    subprocess.run(["bash", "-c", command], cwd=ctx.cwd, check=True, env={**os.environ})
    assert os.path.isdir(expected)
    recorded = prov.commit_creations(pending, session_id=SID, env=ctx.env, scratchpad=None)
    assert expected in recorded
    row = prov.owned_record(expected, SID)
    assert row is not None and row.kind == "worktree"
    assert prov.owned_record(str(home / ".worktrees" / "deepinfra-merge-check"), SID) is None


def test_classify_names_the_directory_the_shell_is_in(home: Path) -> None:
    """The refusal names the protected target the shell would really delete."""
    ctx = _ctx(home, "work/proj")
    verdict = classify_bash(
        'cd ~ && rm -rf "$PWD/.local-operator"',
        cwd=ctx.cwd,
        env=ctx.env,
        scratchpad=ctx.scratchpad,
        session_id=SID,
    )
    assert verdict.risk == Risk.CRITICAL
    assert not any(r.startswith("resolver error:") for r in verdict.reasons)
    assert str(home / "work" / "proj" / ".local-operator") not in " ".join(verdict.reasons)


# --- cwd builtins reached through ``builtin``/``command`` and friends ------
#
# The same defect class one level up: ``builtin cd DIR`` and ``command cd
# DIR`` (and chains of the two) are the ``cd`` builtin, run in this shell, but
# they read as an unknown program, so the walk's cwd never moved and a later
# relative delete was ranked at the old directory. ``pushd -n`` the other way
# round: it only edits the stack, yet read as a ``cd``. A ``source``d file runs
# in this shell and may change directory, but the walk kept its cwd.

_R = "rm -rf .local-operator"

#: (row id, start cwd relative to HOME, command, expected rank).
CWD_BUILTIN_ROWS = [
    ("builtin-cd", "work/proj", f"builtin cd ~ && {_R}", Risk.CRITICAL),
    ("command-cd", "work/proj", f"command cd ~ && {_R}", Risk.CRITICAL),
    ("builtin-pushd", "work/proj", f"builtin pushd ~ && {_R}", Risk.CRITICAL),
    ("command-p-cd", "work/proj", f"command -p cd ~ && {_R}", Risk.CRITICAL),
    ("command-p-dashdash-cd", "work/proj", f"command -p -- cd ~ && {_R}", Risk.CRITICAL),
    ("builtin-dashdash-cd", "work/proj", f"builtin -- cd ~ && {_R}", Risk.CRITICAL),
    ("builtin-command-cd", "work/proj", f"builtin command cd ~ && {_R}", Risk.CRITICAL),
    ("command-builtin-cd", "work/proj", f"command builtin cd ~ && {_R}", Risk.CRITICAL),
    ("escaped-builtin-cd", "work/proj", f"\\builtin cd ~ && {_R}", Risk.CRITICAL),
    ("quoted-command-cd", "work/proj", f"'command' cd ~ && {_R}", Risk.CRITICAL),
    ("time-builtin-cd", "work/proj", f"time builtin cd ~; {_R}", Risk.CRITICAL),
    ("builtin-cd-pwd", "work/proj", 'builtin cd ~ && rm -rf "$PWD/.local-operator"', Risk.CRITICAL),
    # ``pushd -n`` leaves the shell where it was.
    ("pushd-n-stays", "work/proj", f"cd ~ && pushd -n /tmp; {_R}", Risk.CRITICAL),
    # Already modelled; pinned so the new readings cannot lower them.
    ("eval-cd", "work/proj", f"eval cd ~; {_R}", Risk.CRITICAL),
    ("eval-quoted-cd", "work/proj", f"eval 'cd ~'; {_R}", Risk.CRITICAL),
    ("function-cd", "work/proj", f"f(){{ cd ~; }}; f; {_R}", Risk.CRITICAL),
    ("time-cd", "work/proj", f"time cd ~; {_R}", Risk.CRITICAL),
    ("cd-redirected", "work/proj", f"cd ~ 2>/dev/null; {_R}", Risk.CRITICAL),
    ("group-cd", "work/proj", f"{{ cd ~; }}; {_R}", Risk.CRITICAL),
    ("if-cd", "work/proj", f"if cd ~; then {_R}; fi", Risk.CRITICAL),
    ("cd-or-exit", "work/proj", f"cd ~ || exit; {_R}", Risk.CRITICAL),
    ("exec-fd-then-cd", "work/proj", f"exec 3>/dev/null; cd ~; {_R}", Risk.CRITICAL),
    # ``pushd`` alone swaps back to ``~`` here: the old ``cd ~`` reading's
    # twin keeps it CRITICAL while the new one reads the stack as unknown.
    ("pushd-swap", "work/proj", f"cd ~; pushd /tmp; pushd; {_R}", Risk.CRITICAL),
    # Unknown afterwards: a later relative target goes to the judge.
    ("builtin-popd", "work/proj", f"builtin popd; {_R}", Risk.HIGH),
    ("command-popd", "work/proj", f"command popd; {_R}", Risk.HIGH),
    ("popd-index", "work/proj", f"popd +1; {_R}", Risk.HIGH),
    ("pushd-rotate", "work/proj", f"pushd +1; {_R}", Risk.HIGH),
    ("source-file", "work/proj", f"source ./goto.sh; {_R}", Risk.HIGH),
    ("dot-file", "work/proj", f". ./goto.sh; {_R}", Risk.HIGH),
    ("builtin-source-file", "work/proj", f"builtin source ./goto.sh; {_R}", Risk.HIGH),
    ("source-heredoc-cd", "work/proj", f"source /dev/stdin <<'EOF'\ncd ~\nEOF\n{_R}", Risk.HIGH),
    ("positional-cd", "work/proj", f'set -- ~; cd "$1"; {_R}', Risk.HIGH),
    # No directory change at all.
    ("command-v", "work/proj", f"command -v cd && {_R}", Risk.LOW),
    ("command-capital-v", "work/proj", f"command -V cd; {_R}", Risk.LOW),
    ("exec-fd-only", "work/proj", f"exec 2>/dev/null; {_R}", Risk.LOW),
    ("builtin-cd-elsewhere", "work/proj", f"builtin cd /tmp && {_R}", Risk.LOW),
    # ``/usr/bin/command`` is a separate program: its ``cd`` moves only itself.
    ("external-command-cd", "work/proj", f"/usr/bin/command cd ~ && {_R}", Risk.LOW),
    ("source-absolute-target", "", f"source ./goto.sh; rm -rf /tmp/abs-{SID}", Risk.LOW),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_id", "rel", "command", "expected"),
    CWD_BUILTIN_ROWS,
    ids=[r[0] for r in CWD_BUILTIN_ROWS],
)
async def test_cwd_builtin_spellings(
    home: Path, row_id: str, rel: str, command: str, expected: Risk
) -> None:
    await _checkpoint_agrees(_ctx(home, rel), command, expected)


@pytest.mark.parametrize(
    "prefix",
    [
        "builtin",
        "builtin --",
        "command",
        "command -p",
        "command -p --",
        "builtin command",
        "command builtin",
        "\\builtin",
    ],
)
def test_bash_runs_the_prefixed_cd_in_this_shell(tmp_path: Path, prefix: str) -> None:
    """Real bash moves the shell for every prefix the resolver now peels;
    ``pushd -n`` and ``command -v`` do not. Only ``pwd`` runs, never a delete."""
    start, dest = tmp_path / "start", tmp_path / "dest"
    start.mkdir()
    dest.mkdir()
    script = f'{prefix} cd "$1" >/dev/null && pwd -P'
    moved = subprocess.run(
        ["bash", "-c", script, "bash", str(dest)], cwd=start, capture_output=True, text=True
    )
    assert moved.stdout.strip() == str(dest.resolve())
    for stays in ('pushd -n "$1" >/dev/null; pwd -P', "command -v cd >/dev/null; pwd -P"):
        out = subprocess.run(
            ["bash", "-c", stays, "bash", str(dest)], cwd=start, capture_output=True, text=True
        )
        assert out.stdout.strip() == str(start.resolve())


# --- a read-only working-directory variable -------------------------------
#
# Review round 1 (PR #5398): once ``PWD`` followed every ``cd``, a read-only
# ``PWD`` was rewritten too. Bash still moves the shell but leaves the frozen
# value (bash 5 also fails the ``cd`` with status 1; 3.2 returns 0), and each
# ``cd`` copies that frozen ``PWD`` into ``OLDPWD``. A read-only ``OLDPWD`` is
# never rewritten, so ``cd -`` returns to it. ``set -r`` makes bash refuse
# every later ``cd``.

_FREEZES = [
    ("readonly", "readonly PWD=~"),
    ("declare-r", "declare -r PWD=~"),
    ("typeset-r", "typeset -r PWD=~"),
    ("assign-then-readonly", "PWD=~; readonly PWD"),
    ("readonly-state-root", 'readonly PWD="$HOME/.local-operator"'),
]
_FROZEN_TAILS = {
    "readonly-state-root": ['cd /tmp; rm -rf "$PWD/secrets"', 'cd /tmp; rm -rf "$PWD"'],
}
_DEFAULT_TAILS = ['cd /tmp; rm -rf "$PWD/.local-operator"', 'cd /tmp; rm -rf "$PWD"']

READONLY_CRITICAL_ROWS = [
    (f"{fid}-{t}-{sep_id}", f"{setup}{sep}{tail}")
    for fid, setup in _FREEZES
    for t, tail in enumerate(_FROZEN_TAILS.get(fid, _DEFAULT_TAILS))
    for sep_id, sep in (("semicolon", "; "), ("newline", "\n"))
] + [
    (f"{rid}-{sep_id}", sep.join(parts))
    for rid, parts in (
        (
            "valueless-readonly-after-cd",
            ["cd ~", "readonly PWD", 'cd /tmp; rm -rf "$PWD/.local-operator"'],
        ),
        (
            "readonly-oldpwd-cd-dash",
            ["cd ~", "cd /tmp", "readonly OLDPWD", "cd /", f"cd -; {_R}"],
        ),
    )
    for sep_id, sep in (("semicolon", "; "), ("newline", "\n"))
]

READONLY_OTHER_ROWS = [
    # Each ``cd`` copies the frozen PWD into OLDPWD, so ``cd -`` returns there.
    ("frozen-pwd-cd-dash", f"readonly PWD=~; cd /tmp; cd /usr; cd -; {_R}", Risk.CRITICAL),
    ("frozen-oldpwd-value", f"readonly OLDPWD=~; cd /tmp; cd -; {_R}", Risk.CRITICAL),
    (
        "command-readonly",
        'command readonly PWD=~; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.CRITICAL,
    ),
    ("declare-xr", 'declare -xr PWD=~; cd /tmp; rm -rf "$PWD/.local-operator"', Risk.CRITICAL),
    (
        "readonly-dashdash",
        'readonly -- PWD=~; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.CRITICAL,
    ),
    (
        "readonly-two-names",
        'readonly X=1 PWD=~; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.CRITICAL,
    ),
    # Bash refuses to assign, unset or read into a read-only variable.
    (
        "assign-after-freeze",
        'readonly PWD=~; PWD=/tmp; rm -rf "$PWD/.local-operator"',
        Risk.CRITICAL,
    ),
    (
        "unset-after-freeze",
        'readonly PWD=~; unset PWD; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.CRITICAL,
    ),
    # ``readonly`` is global even inside a function; ``local -r`` holds there.
    (
        "function-readonly",
        'f(){ readonly PWD=~; }; f; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.CRITICAL,
    ),
    (
        "function-local-r",
        'f(){ local -r PWD=~; cd /tmp; rm -rf "$PWD/.local-operator"; }; f',
        Risk.CRITICAL,
    ),
    # ``declare -gr`` is global in bash 5 and an error in 3.2: unknown.
    (
        "function-declare-gr",
        'f(){ declare -gr PWD=~; }; f; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.HIGH,
    ),
    # Restricted mode: the ``cd`` is refused, the shell stays in HOME.
    ("set-r", f"set -r; cd /tmp; {_R}", Risk.CRITICAL),
    ("set-er", f"set -er; cd /tmp && {_R}", Risk.CRITICAL),
    # Scoped or no freeze at all: the tracked value, as before.
    (
        "function-local-ends",
        'f(){ declare -r PWD=~; }; f; cd /tmp; rm -rf "$PWD/.local-operator"',
        Risk.LOW,
    ),
    ("subshell-freeze", '(readonly PWD=~); cd /tmp; rm -rf "$PWD/.local-operator"', Risk.LOW),
    ("piped-freeze", 'readonly PWD=~ | cat; cd /tmp; rm -rf "$PWD/.local-operator"', Risk.LOW),
    ("subshell-set-r", f"(set -r); cd /tmp; {_R}", Risk.LOW),
    ("readonly-p", 'readonly -p; cd /tmp; rm -rf "$PWD/.local-operator"', Risk.LOW),
    ("declare-rp", 'declare -rp PWD; cd /tmp; rm -rf "$PWD/.local-operator"', Risk.LOW),
    ("readonly-f", 'readonly -f PWD; cd /tmp; rm -rf "$PWD/.local-operator"', Risk.LOW),
    ("readonly-other", 'readonly X=1; cd /tmp; rm -rf "$PWD/.local-operator"', Risk.LOW),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_id", "command"),
    READONLY_CRITICAL_ROWS,
    ids=[r[0] for r in READONLY_CRITICAL_ROWS],
)
async def test_read_only_pwd_keeps_its_frozen_value(home: Path, row_id: str, command: str) -> None:
    await _checkpoint_agrees(_ctx(home, "work/proj"), command, Risk.CRITICAL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_id", "command", "expected"),
    READONLY_OTHER_ROWS,
    ids=[r[0] for r in READONLY_OTHER_ROWS],
)
async def test_read_only_and_restricted_spellings(
    home: Path, row_id: str, command: str, expected: Risk
) -> None:
    rel = "" if row_id.startswith(("set-", "subshell-set")) else "work/proj"
    await _checkpoint_agrees(_ctx(home, rel), command, expected)


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        # (shell script with ``$1`` = frozen dir, ``$2`` = cd target; what it prints)
        ('readonly PWD="$1"; cd "$2"; printf "%s|%s" "$PWD" "$(pwd -P)"', "{a}|{b}"),
        ('declare -r PWD="$1"\ncd "$2"; printf "%s|%s" "$PWD" "$(pwd -P)"', "{a}|{b}"),
        ('PWD="$1"; readonly PWD; cd "$2"; printf "%s|%s" "$PWD" "$OLDPWD"', "{a}|{a}"),
        ('readonly PWD="$1"; cd "$2"; cd /; cd - >/dev/null; pwd -P', "{a}"),
        ('cd "$1"; cd "$2"; readonly OLDPWD; cd /; cd - >/dev/null; pwd -P', "{a}"),
        ('f(){ local -r PWD="$1"; cd "$2"; }; f; printf "%s" "$PWD"', "{start}"),
        ('(readonly PWD="$1"); cd "$2"; printf "%s" "$PWD"', "{b}"),
        ('set -r; cd "$2"; pwd -P', "{start}"),
    ],
)
def test_bash_freezes_the_working_directory_variables(
    tmp_path: Path, script: str, expected: str
) -> None:
    """What the rows above model, run in real bash (``pwd``/``printf`` only)."""
    start, a, b = (tmp_path / n for n in ("start", "a", "b"))
    for d in (start, a, b):
        d.mkdir()
    start, a, b = start.resolve(), a.resolve(), b.resolve()
    out = subprocess.run(
        ["bash", "-c", script, "bash", str(a), str(b)],
        cwd=start,
        env={**os.environ, "PWD": str(start)},
        capture_output=True,
        text=True,
    )
    assert out.stdout.strip() == expected.format(a=a, b=b, start=start), out.stderr
