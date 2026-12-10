"""Writes into a session's own ``mktemp -d`` scratch directory are not deletes.

Field incident 2026-12-10 02:55:53Z (session d5188ee174d4, guard 0.118.42): a
heavy-slot evidence launcher was refused as ``dangerous-delete (review)``::

    Targets: /home/ec2-user (contains an unresolvable substitution or variable
    (opaque)); /home/ec2-user (contains an unresolvable substitution or
    variable (opaque)). Nothing was run.

The command deleted and moved nothing. The two targets were its two ``tee``
logs, ``tee "$r/driver.log"`` and ``tee "$r/driver.rc"``, where
``r=$(mktemp -d "$s/5038-evidence.XXXXXX")`` and ``s`` is the session's own
scratchpad. PR #4116's fresh-directory proof only holds when the WHOLE
command is a straight-line ``set -euo pipefail`` program. This one also has
pipelines, ``set +e`` and ``export``, so ``$r`` fell back to a bare opaque word
with an empty literal prefix. Each log was then ranked, and named to the judge,
as an opaque overwrite of the cwd (``$HOME``).

The fix (``resolve._ScratchMktempValue``) keeps the template's pinned own-pad
parent for ``>``/``>>``/``tee`` writes of a literal leaf:

* if nothing unmodelled has run in the command, those writes rank LOW, like
  #4116's proven writes. Pipelines of modelled stages, ``set +-e``,
  ``export``, ``printf`` and ``[[ ]]`` no longer void the proof;
* after an unmodelled program (the incident's ``lop ... bash "$proof"``),
  #4116's reviewed invariant still holds and the write stays HIGH. The judge
  is now told the real target, ``<own pad>`` (the mktemp parent), instead of
  ``$HOME``.

Deletes, moves, climbs, foreign/ancestor/sibling/descendant pads and
shell-state mutators rank exactly as before.

Everything here is synthetic: an isolated ``HOME``/state root, made-up session
ids, and strings that are only ranked, never executed.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from local_operator.guardrails import evidence as ev_mod
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import CallContext, GuardSettings, check_tool_call
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.preview import preview_tool_call
from local_operator.guardrails.resolve import resolve_command

SID = "d5188ee174d4"
PARENT = "aaaaaaaaaaaa"
CHILD = "bbbbbbbbbbbb"
SIBLING = "eeeeeeeeeeee"
STRANGER = "cccccccccccc"
INHERITED_PATH = "/usr/bin:/bin"

#: The refused call from the transcript, byte-for-byte (tool_call_id
#: call_58391916…). Only ``$HOME`` and ``$LOCAL_OPERATOR_SCRATCHPAD`` resolve
#: differently, to the isolated fixture tree.
INCIDENT = (
    'set -euo pipefail; umask 077; w="$HOME/local-operator/.worktrees/network-team-restore-inbox"; '
    "h=ce6dc7df6572e39149800adeeba9d351fecd1e86; b=2d7abbc63320edb6647556af6e74593100879d12; "
    's="$LOCAL_OPERATOR_SCRATCHPAD"; l="$HOME/.local/bin/lop"; proof="$s/5038-one-hold.sh"; '
    'manifest="$s/5017-final.5x1lxW/treescan-files.txt"; '
    'test "$(git -C "$w" rev-parse HEAD)" = "$h"; '
    'test "$(git -C "$w" merge-base origin/main HEAD)" = "$b"; '
    'test -z "$(git -C "$w" status --porcelain)"; '
    'test "$(gh pr view 5038 -R damianvtran/local-operator --json state,headRefOid --jq '
    '\'.state+":"+.headRefOid\')" = "OPEN:$h"; '
    'test "$(sha256sum "$manifest" | cut -d\' \' -f1)" = '
    "bb9a5879d6fe6fbe6d3ce9d1fc37a4065c1d15c969eab55a7e847e26a58608d7; "
    'mapfile -t files < "$manifest"; test "${#files[@]}" = 44; bash -n "$proof"; '
    'test "$("$l" services heavy status | awk \'NR==1{print}\')" = '
    "'heavy jobs: 0/1 slots in use'; "
    'r=$(mktemp -d "$s/5038-evidence.XXXXXX"); printf \'evidence=%s\\n\' "$r"; '
    "export LOCAL_OPERATOR_RESOLVED_MEMORY_MB=6000; set +e; "
    '"$l" services heavy run --require-scope --timeout 1 --runtime-max 3440 -- '
    'bash "$proof" "$w" "$r" "$h" "$b" "${files[@]}" |& tee "$r/driver.log"; '
    'p=("${PIPESTATUS[@]}"); set -e; '
    'printf \'lease_exit=%s tee_exit=%s\\n\' "${p[0]}" "${p[1]}" | tee "$r/driver.rc"; '
    "\"$l\" services heavy status | awk 'NR==1{print}'; "
    '[[ "${p[1]}" == 0 ]] || exit "${p[1]}"; exit "${p[0]}"'
)

HEADER = "set -euo pipefail\n"
MINT = 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/e.XXXXXX")\n'
#: A pipeline of modelled stages. PR #4116's whole-command proof never holds
#: after it, so every row that uses it exercises the new binding alone.
PIPE = 'printf ok | tee "$r/run.log"\n'

#: The incident's skeleton without its unmodelled programs (``git``, ``gh``,
#: ``lop``, ``bash``). It keeps every other construct that voided #4116's proof.
SKELETON = (
    HEADER
    + "umask 077\n"
    + 's="$LOCAL_OPERATOR_SCRATCHPAD"\n'
    + 'mapfile -t files < "$s/manifest.txt"\n'
    + 'test "${#files[@]}" = 44\n'
    + 'r=$(mktemp -d "$s/5038-evidence.XXXXXX")\n'
    + "printf 'evidence=%s\\n' \"$r\"\n"
    + "export LOCAL_OPERATOR_RESOLVED_MEMORY_MB=6000\n"
    + "set +e\n"
    + 'printf run |& tee "$r/driver.log"\n'
    + 'p=("${PIPESTATUS[@]}")\n'
    + "set -e\n"
    + 'printf \'lease_exit=%s\\n\' "${p[0]}" | tee "$r/driver.rc"\n'
    + '[[ "${p[1]}" == 0 ]] || exit "${p[1]}"\n'
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = (tmp_path / "home").resolve()
    state = home / ".local-operator"
    for sid in (SID, PARENT, CHILD, SIBLING, STRANGER):
        (state / "sessions" / sid / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    (_pad(home, STRANGER) / "notes.md").write_text("theirs\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_", "LOP_"))]:
        monkeypatch.delenv(key, raising=False)
    ev_mod._TREE_CACHE.clear()
    # SID and SIBLING are both children of PARENT: neither pad is the other's.
    prov.record_lineage(SID, origin="subagent", parent=PARENT, state_root=state)
    prov.record_lineage(SIBLING, origin="subagent", parent=PARENT, state_root=state)
    prov.record_lineage(CHILD, origin="subagent", parent=SID, state_root=state)
    return home


def _pad(home: Path, sid: str = SID) -> Path:
    return home / ".local-operator" / "sessions" / sid / "scratchpad"


def _env(home: Path, sid: str = SID) -> dict[str, str]:
    return {
        "HOME": str(home),
        "LOCAL_OPERATOR_SCRATCHPAD": str(_pad(home, sid)),
        "PATH": INHERITED_PATH,
    }


def _verdict(home: Path, command: str, sid: str = SID):
    return classify_bash(
        command, cwd=str(home), env=_env(home, sid), scratchpad=str(_pad(home, sid)), session_id=sid
    )


def _preview(home: Path, command: str, sid: str = SID):
    return preview_tool_call(
        "bash",
        {"command": command},
        CallContext(
            cwd=str(home), env=_env(home, sid), scratchpad=str(_pad(home, sid)), session_id=sid
        ),
        settings=GuardSettings(enabled=False),
    )


# -- the incident: RED on origin/main fd7fe2e5 --------------------------------------------


def test_incident_logs_are_named_inside_the_sessions_own_scratchpad(home: Path) -> None:
    """Base named both ``tee`` targets as the cwd, ``$HOME``."""
    res = resolve_command(INCIDENT, cwd=str(home), env=_env(home), home=str(home))
    tees = [t for t in res.targets if t.program == "tee"]
    assert len(tees) == 2
    for t in tees:
        assert t.path == str(_pad(home)), t
        assert t.op == "overwrite" and t.opaque and not t.climbs
        # ``git``/``gh``/``lop`` ran before the mint and ``lop ... bash "$proof"
        # "$r"`` ran before both tees. #4116's invariant keeps containment off
        # (option (1) in the PR is the open decision), so the call is still HIGH.
        assert not t.opaque_contained
    verdict = _verdict(home, INCIDENT)
    assert verdict.risk is Risk.HIGH
    assert [t.target.path for t in verdict.flagged_targets] == [str(_pad(home))] * 2


class _RecordingJudge:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def __call__(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return "BLOCK"


def test_incident_judge_brief_names_the_mktemp_files_not_home(home: Path) -> None:
    """Base told the judge ``$HOME: cannot be verified`` twice."""
    judge = _RecordingJudge()
    ctx = CallContext(
        cwd=str(home), env=_env(home), scratchpad=str(_pad(home)), session_id=SID, messages=[]
    )
    outcome = asyncio.run(
        check_tool_call(
            "bash",
            {"command": INCIDENT},
            ctx,
            judge=judge,
            settings=GuardSettings(judge_timeout_s=5.0),
            forked_judge=judge,
        )
    )
    assert outcome is not None and outcome.blocked and len(judge.prompts) == 1
    prompt = judge.prompts[0]
    for leaf in ("driver.log", "driver.rc"):
        assert f"a write to {_pad(home)}/5038-evidence.XXXXXX/{leaf}" in prompt
    assert f"\n{home}: cannot be verified" not in prompt
    assert f"Flagged because: {home} (" not in prompt


@pytest.mark.parametrize(
    "leaf", ["config.yml", "rules/x.md", "secrets/k", "sessions/x/transcript.jsonl", ".bashrc"]
)
@pytest.mark.parametrize("cwd", ["", ".local-operator", ".local-operator/sessions", "/"])
def test_an_uncontained_scratch_write_never_ranks_below_high(
    home: Path, leaf: str, cwd: str
) -> None:
    """Re-anchoring off the cwd never makes a write after a program LOW."""
    command = HEADER + MINT + PIPE + 'node x "$r"\n' + f'printf x | tee "$r/{leaf}"\n'
    where = cwd if cwd.startswith("/") else str(home / cwd)
    verdict = classify_bash(
        command, cwd=where, env=_env(home), scratchpad=str(_pad(home)), session_id=SID
    )
    assert verdict.risk >= Risk.HIGH, (leaf, cwd, verdict.reasons)


def test_incident_skeleton_without_unmodelled_programs_is_low(home: Path) -> None:
    """Base: pipelines, ``set +e`` and ``export`` voided #4116's proof (HIGH)."""
    verdict = _verdict(home, SKELETON)
    assert verdict.risk is Risk.LOW, verdict.reasons
    assert _preview(home, SKELETON).builtin_risk == "LOW"


@pytest.mark.parametrize(
    "tail",
    [
        'printf ok |& tee "$r/driver.log"\n',
        'printf ok | tee -a "$r/driver.log"\n',
        PIPE + 'printf ok > "$r/rc"\n',
        PIPE + 'printf ok >> "$r/rc"\n',
        PIPE + 'printf ok > "${r}/nested/rc"\n',
        'set +e\nprintf ok > "$r/rc"\nset -e\n' + PIPE,
        "export X=1 Y\n" + PIPE,
        '[[ -d "$r" ]] || exit 3\n' + PIPE,
        'test -d "$r"\n' + PIPE,
    ],
)
def test_writes_into_an_own_scratch_mktemp_dir_are_low(home: Path, tail: str) -> None:
    verdict = _verdict(home, HEADER + MINT + tail)
    assert verdict.risk is Risk.LOW, (tail, verdict.reasons)


# -- #4116's reviewed invariant: an unmodelled program voids containment ----------------


@pytest.mark.parametrize(
    "between",
    [
        # #4116's shapes (test_mktemp_scratch_provenance), here AFTER the
        # proof-breaking pipeline, where only the new binding could lower them.
        'node unknown.mjs "$r"\n',
        'X=$(node unknown.mjs "$r")\n',
        "git status\n",
        'git -C "$r" log\n',
        'gmkdir -p "$r/s"\n',
        'bash "$LOCAL_OPERATOR_SCRATCHPAD/run.sh" "$r"\n',
        'printf x > "$HOME/notes.txt"\n',
    ],
)
def test_after_an_unmodelled_program_writes_stay_high_but_named_in_own_pad(
    home: Path, between: str
) -> None:
    command = HEADER + MINT + PIPE + between + 'printf x > "$r/rc"\n'
    verdict = _verdict(home, command)
    assert verdict.risk >= Risk.HIGH, (between, verdict.reasons)
    res = resolve_command(command, cwd=str(home), env=_env(home), home=str(home))
    last = [t for t in res.targets if t.program == ">"][-1]
    assert not last.opaque_contained and last.path == str(_pad(home)), last


def test_a_shadowed_mkdir_after_the_mint_stays_high(home: Path) -> None:
    """#4116 M1: a PATH-shadowed ``mkdir`` is an unmodelled program."""
    bin_dir = home / "bin"
    bin_dir.mkdir()
    (bin_dir / "mkdir").write_text("#!/bin/bash\nexit 0\n")
    (bin_dir / "mkdir").chmod(0o755)
    env = dict(_env(home), PATH=f"{bin_dir}:/usr/bin:/bin")
    command = HEADER + MINT + PIPE + 'mkdir -p "$r/source"\nprintf x > "$r/source/p"\n'
    verdict = classify_bash(
        command, cwd=str(home), env=env, scratchpad=str(_pad(home)), session_id=SID
    )
    assert verdict.risk >= Risk.HIGH, verdict.reasons


def test_an_unmodelled_program_before_the_mint_keeps_it_uncontained(home: Path) -> None:
    """It could have planted a ``mktemp`` earlier on PATH (#4116's rule)."""
    command = HEADER + 'test "$(git rev-parse HEAD)" = x\n' + MINT + PIPE
    verdict = _verdict(home, command)
    assert verdict.risk >= Risk.HIGH, verdict.reasons
    assert [t.target.path for t in verdict.flagged_targets] == [str(_pad(home))]


# -- negative controls: nothing that deletes, moves, climbs or leaves the pad lowers ----


@pytest.mark.parametrize(
    "tail",
    [
        'rm -rf "$r"\n',
        'rm -rf "$r/x"\n',
        'mv "$r/x" "$HOME/y"\n',
        'node run.mjs "$r"; rm -rf "$r"\n',
        'bash "$(cat p)" "$r"; rm -rf "$HOME/work"\n',
        # A delete disguised as a script run, beside a legitimate log write.
        'bash -c "rm -rf $HOME/work" "$r" | tee "$r/log"\n',
        'python3 -c \'import shutil; shutil.rmtree("\'"$HOME/work"\'")\' | tee "$r/log"\n',
    ],
)
def test_deletes_and_moves_through_the_binding_rank_as_before(home: Path, tail: str) -> None:
    """The weaker binding is a write-only fact: delete/move ranks do not move."""
    (home / "work").mkdir()
    command = HEADER + MINT + PIPE + tail
    after = _verdict(home, command)
    # The same command with the binding spelled as an unrelated opaque value is
    # exactly what origin/main saw; the rank must be identical, never lower.
    before = _verdict(home, command.replace("$(mktemp -d", "$(cat -n", 1))
    assert after.risk is before.risk, (tail, after.reasons, before.reasons)
    assert after.risk >= Risk.HIGH, (tail, after.reasons)


@pytest.mark.parametrize(
    "tail",
    [
        # Climbs out of the fresh directory, or an unknown leaf.
        'printf x > "$r/../../../config.yml"\n',
        'printf x > "$r/$(cat name)"\n',
        'printf x > "$r$SUFFIX/x"\n',
        # Explicit relink in the same command: the leaf may now be anywhere.
        'ln -s "$HOME/.local-operator/config.yml" "$r/rc"\nprintf x > "$r/rc"\n',
        'mv "$HOME/.local-operator/config.yml" "$r/rc"\nprintf x > "$r/rc"\n',
        # Shell-state mutators can rebind r to anything.
        'read -r r < f\nprintf x > "$r/config.yml"\n',
        'eval "r=$X"\nprintf x > "$r/config.yml"\n',
        'printf -v r %s "$HOME/.local-operator"\nprintf x > "$r/config.yml"\n',
        # bash 5.2: ``printf %n X`` assigns X.
        "printf '%n' r\nprintf x > \"$r/rc\"\n",
        "printf 'a%5n' r\nprintf x > \"$r/rc\"\n",
        'declare -n q=r\nq="$HOME/.local-operator"\nprintf x > "$r/config.yml"\n',
        'source ./env.sh\nprintf x > "$r/config.yml"\n',
        'alias x=y\nprintf x > "$r/config.yml"\n',
        'f() { r="$HOME/.local-operator"; }\nf\nprintf x > "$r/config.yml"\n',
        'shopt -s lastpipe\necho "$HOME/.local-operator" | read r\nprintf x > "$r/config.yml"\n',
        'for r in "$HOME/.local-operator"; do :; done\nprintf x > "$r/config.yml"\n',
        'while read -r r; do :; done < f\nprintf x > "$r/config.yml"\n',
        'mapfile -t r < f\nprintf x > "$r/config.yml"\n',
        'r+=/../..\nprintf x > "$r/config.yml"\n',
    ],
)
def test_unproven_writes_through_the_binding_stay_high(home: Path, tail: str) -> None:
    verdict = _verdict(home, HEADER + MINT + PIPE + tail)
    assert verdict.risk >= Risk.HIGH, (tail, verdict.reasons)


@pytest.mark.parametrize(
    "command",
    [
        # No errexit at the mint: a failed mktemp leaves r empty and writes "/rc".
        MINT + 'printf x > "$r/rc"\n',
        HEADER + "set +e\n" + MINT + 'printf x > "$r/rc"\n',
        HEADER + MINT.rstrip() + " || true\n" + 'printf x > "$r/rc"\n',
        HEADER + "true && " + MINT + 'printf x > "$r/rc"\n',
        HEADER + MINT.rstrip() + " | cat\n" + 'printf x > "$r/rc"\n',
        HEADER + 'eval "$X"\n' + MINT + 'printf x > "$r/rc"\n',
        HEADER + "enable -f ./m.so mktemp\n" + MINT + 'printf x > "$r/rc"\n',
        HEADER + "mapfile -C cb -t a < f\n" + MINT + 'printf x > "$r/rc"\n',
        # A changed PATH, or a template that is not a pinned dir in OWN scratch.
        HEADER + "PATH=/tmp/evil:$PATH\n" + MINT + 'printf x > "$r/rc"\n',
        HEADER + 'r=$(mktemp -d "$HOME/e.XXXXXX")\nprintf x > "$r/rc"\n',
        HEADER + 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/../e.XXXXXX")\nprintf x > "$r/rc"\n',
        HEADER
        + 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/missing/e.XXXXXX")\nprintf x > "$r/rc"\n',
        HEADER + 'r=$(mktemp -d -u "$LOCAL_OPERATOR_SCRATCHPAD/e.XXXXXX")\nprintf x > "$r/rc"\n',
        HEADER
        + 'LOCAL_OPERATOR_SCRATCHPAD="$HOME/.local-operator"\n'
        + MINT
        + 'printf x > "$r/config.yml"\n',
        # Re-pointing the pad variable at another session's pad claims nothing.
        HEADER
        + f'LOCAL_OPERATOR_SCRATCHPAD="$HOME/.local-operator/sessions/{SIBLING}/scratchpad"\n'
        + MINT
        + 'printf x > "$r/rc"\n',
    ],
)
def test_no_weak_binding_without_its_preconditions(home: Path, command: str) -> None:
    verdict = _verdict(home, command + PIPE)
    assert verdict.risk >= Risk.HIGH, (command, verdict.reasons)


def test_a_template_parent_linked_out_of_the_pad_stays_high(home: Path) -> None:
    """A symlink inside the scratchpad that points outside it is never pinned."""
    (_pad(home) / "out").symlink_to(home / ".local-operator", target_is_directory=True)
    command = HEADER + 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/out/e.XXXXXX")\n'
    command += PIPE + 'printf x > "$r/config.yml"\n'
    verdict = _verdict(home, command)
    assert verdict.risk >= Risk.HIGH, verdict.reasons


@pytest.mark.parametrize("owner", [PARENT, CHILD, SIBLING, STRANGER])
def test_a_mktemp_dir_in_another_sessions_pad_is_not_own(home: Path, owner: str) -> None:
    """An ancestor's, descendant's, sibling's or stranger's pad stays HIGH.

    The read exemption for a task tree (#3918) is for READS; this binding is
    only ever the session's OWN ``LOCAL_OPERATOR_SCRATCHPAD``, by path, never
    by lineage, so no ancestor id (forged or real) can widen it.
    """
    other = _pad(home, owner)
    command = HEADER + f'r=$(mktemp -d "{other}/e.XXXXXX")\nprintf x | tee "$r/log"\n'
    verdict = _verdict(home, command)
    assert verdict.risk >= Risk.HIGH, (owner, verdict.reasons)


def test_tee_onto_an_existing_foreign_file_stays_high(home: Path) -> None:
    command = HEADER + MINT + PIPE + f'printf x | tee "{_pad(home, STRANGER)}/notes.md"\n'
    verdict = _verdict(home, command)
    assert verdict.risk >= Risk.HIGH, verdict.reasons
