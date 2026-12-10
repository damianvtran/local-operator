"""Name the real file when a command writes into its own ``mktemp -d`` scratch directory.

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
with an empty literal prefix. Each log was then named to the judge as an
opaque overwrite of the cwd (``$HOME``).

The fix is attribution only (PR #5068, shrunk after review round 2):
``resolve._ScratchMktempValue`` labels a ``>``/``>>``/``tee`` write of a
literal leaf through such a ``$r`` with ``<own pad>/<template>/<leaf>``. The
target keeps base's opaque word and every other field, so NO command ranks
lower than on base fd7fe2e51: ``ROWS`` pins base's tier for every row, measured
on that tree, and ``test_no_row_ranks_below_base`` holds head to it. The label
is withheld whenever it might not be the file written (a possible rebind of
``$r``, a link made into the directory, an unquoted reference, a climb).
Ranking such writes LOW is deferred.

Everything here is synthetic: an isolated ``HOME``/state root, made-up session
ids, and strings that are only ranked, never executed.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import NamedTuple

import pytest

from local_operator.guardrails import evidence as ev_mod
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import CallContext, GuardSettings, check_tool_call
from local_operator.guardrails.classify import Risk, classify_bash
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
INCIDENT_LOGS = ("5038-evidence.XXXXXX/driver.log", "5038-evidence.XXXXXX/driver.rc")

HEADER = "set -euo pipefail\n"
MINT = 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/e.XXXXXX")\n'
#: A pipeline: PR #4116's whole-command proof never holds after it, so every
#: row that uses it exercises the attribution binding alone.
PIPE = 'printf ok | tee "$r/run.log"\n'
#: ``set -euo pipefail; r=$(mktemp -d "$PAD/e.XXXXXX"); `` as one line, as the
#: reviewers wrote it.
H1 = 'set -euo pipefail; r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/e.XXXXXX"); '
LN = 'ln -s "$HOME/.local-operator/config.yml" "$r/k"'
CFG = '"$HOME/.local-operator/config.yml"'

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

H, C = Risk.HIGH, Risk.CRITICAL
E = "e.XXXXXX/"


class Row(NamedTuple):
    id: str
    command: str
    #: The tier base fd7fe2e51 gives this command in this fixture, measured on
    #: that tree (``git archive fd7fe2e51``) and pinned here.
    base: Risk
    #: Every ``Target.scratch_label`` head gives, relative to the own pad, sorted.
    labels: tuple[str, ...] = ()
    #: Relative to ``$HOME``, or absolute.
    cwd: str = ""
    #: Extra fixture state (``_context``).
    setup: str = ""


def _tail(
    tag: str,
    tails: list[str],
    base: Risk,
    labels: tuple[str, ...],
    prefix: str,
    suffix: str = "",
    *,
    critical: tuple[int, ...] = (),
) -> list[Row]:
    """One row per tail; base's tier is ``base``, or CRITICAL at ``critical``."""
    return [
        Row(f"{tag}{i}", prefix + t + suffix, C if i in critical else base, labels)
        for i, t in enumerate(tails)
    ]


#: Every command this module ranks. Rows with labels are the attribution this PR
#: adds; rows without are where it is withheld because it might be untrue.
ROWS: list[Row] = [
    # -- attribution: the incident and its constructs -------------------------------
    Row("incident", INCIDENT, H, INCIDENT_LOGS),
    Row("skeleton", SKELETON, H, INCIDENT_LOGS),
    Row("pipe-amp", HEADER + MINT + 'printf ok |& tee "$r/driver.log"\n', H, (E + "driver.log",)),
    Row("tee-a", HEADER + MINT + 'printf ok | tee -a "$r/driver.log"\n', H, (E + "driver.log",)),
    Row("gt", HEADER + MINT + PIPE + 'printf ok > "$r/rc"\n', H, (E + "rc", E + "run.log")),
    Row("gtgt", HEADER + MINT + PIPE + 'printf ok >> "$r/rc"\n', H, (E + "rc", E + "run.log")),
    Row(
        "nested",
        HEADER + MINT + PIPE + 'printf ok > "${r}/nested/rc"\n',
        H,
        (E + "nested/rc", E + "run.log"),
    ),
    Row(
        "set-e",
        HEADER + MINT + 'set +e\nprintf ok > "$r/rc"\nset -e\n' + PIPE,
        H,
        (E + "rc", E + "run.log"),
    ),
    Row("export", HEADER + MINT + "export X=1 Y\n" + PIPE, H, (E + "run.log",)),
    Row("dbl-d", HEADER + MINT + '[[ -d "$r" ]] || exit 3\n' + PIPE, H, (E + "run.log",)),
    Row("test-d", HEADER + MINT + 'test -d "$r"\n' + PIPE, H, (E + "run.log",)),
    Row("q-brace", H1 + 'printf x | tee "${r}/log"', H, (E + "log",)),
    Row("q-split", H1 + 'printf x | tee "$r"/log', H, (E + "log",)),
    Row("q-mixed", H1 + "printf x | tee \"$r\"'/log'", H, (E + "log",)),
    Row("q-ifs", H1 + 'printf x | IFS=/; printf y | tee "$r/log"', H, (E + "log",)),
    *[
        Row(
            f"printf-fmt{i}",
            H1 + f"printf '{f}' r 1 2 3 4; printf ok | tee \"$r/config.yml\"",
            H,
            (E + "config.yml",),
        )
        for i, f in enumerate(["%q", "%5.2q|%-3s|%b|%%n", "evidence=%s\\n", "%d %x %o %c %u"])
    ],
    # A program the guard cannot model, before the write: still base's rank, and
    # the label says the guard cannot prove nothing re-links the directory.
    *_tail(
        "after-prog",
        [
            between + 'printf x > "$r/rc"\n'
            for between in [
                'node unknown.mjs "$r"\n',
                'X=$(node unknown.mjs "$r")\n',
                "git status\n",
                'git -C "$r" log\n',
                'gmkdir -p "$r/s"\n',
                'bash "$LOCAL_OPERATOR_SCRATCHPAD/run.sh" "$r"\n',
                'printf x > "$HOME/notes.txt"\n',
            ]
        ],
        H,
        (E + "rc", E + "run.log"),
        HEADER + MINT + PIPE,
    ),
    Row(
        "prog-before-mint",
        HEADER + 'test "$(git rev-parse HEAD)" = x\n' + MINT + PIPE,
        H,
        (E + "run.log",),
    ),
    Row(
        "shadowed-mkdir",
        HEADER + MINT + PIPE + 'mkdir -p "$r/source"\nprintf x > "$r/source/p"\n',
        H,
        (E + "run.log", E + "source/p"),
        setup="shadow-mkdir",
    ),
    # The cwd base named was protected: base's tier is kept (CRITICAL where base
    # said CRITICAL), and the text names the file in the pad instead.
    *[
        Row(
            f"cwd-{c or 'home'}-{leaf}",
            HEADER + MINT + PIPE + 'node x "$r"\n' + f'printf x | tee "$r/{leaf}"\n',
            C if c == ".local-operator/sessions" else H,
            tuple(sorted((E + leaf, E + "run.log"))),
            cwd=c,
        )
        for c in ["", ".local-operator", ".local-operator/sessions", "/"]
        for leaf in [
            "config.yml",
            "rules/x.md",
            "secrets/k",
            "sessions/x/transcript.jsonl",
            ".bashrc",
        ]
    ],
    # -- withheld: deletes, moves, climbs, rebinding, foreign pads -------------------
    *_tail(
        "delete",
        [
            'rm -rf "$r"\n',
            'rm -rf "$r/x"\n',
            'mv "$r/x" "$HOME/y"\n',
            'node run.mjs "$r"; rm -rf "$r"\n',
            'bash "$(cat p)" "$r"; rm -rf "$HOME/work"\n',
        ],
        H,
        (E + "run.log",),
        HEADER + MINT + PIPE,
        critical=(0, 1, 2, 3),
    ),
    Row(
        "delete-bash-c",
        HEADER + MINT + PIPE + 'bash -c "rm -rf $HOME/work" "$r" | tee "$r/log"\n',
        H,
        (E + "log", E + "run.log"),
    ),
    Row(
        "delete-python",
        HEADER
        + MINT
        + PIPE
        + 'python3 -c \'import shutil; shutil.rmtree("\'"$HOME/work"\'")\' | tee "$r/log"\n',
        H,
        (E + "log", E + "run.log"),
    ),
    *_tail(
        "unproven",
        [
            'printf x > "$r/../../../config.yml"\n',
            'printf x > "$r/$(cat name)"\n',
            'printf x > "$r$SUFFIX/x"\n',
            'ln -s "$HOME/.local-operator/config.yml" "$r/rc"\nprintf x > "$r/rc"\n',
            'mv "$HOME/.local-operator/config.yml" "$r/rc"\nprintf x > "$r/rc"\n',
            'read -r r < f\nprintf x > "$r/config.yml"\n',
            'eval "r=$X"\nprintf x > "$r/config.yml"\n',
            'printf -v r %s "$HOME/.local-operator"\nprintf x > "$r/config.yml"\n',
            "printf '%n' r\nprintf x > \"$r/rc\"\n",
            "printf 'a%5n' r\nprintf x > \"$r/rc\"\n",
            'declare -n q=r\nq="$HOME/.local-operator"\nprintf x > "$r/config.yml"\n',
            'source ./env.sh\nprintf x > "$r/config.yml"\n',
            'alias x=y\nprintf x > "$r/config.yml"\n',
            'shopt -s lastpipe\necho "$HOME/.local-operator" | read r\n'
            'printf x > "$r/config.yml"\n',
            'for r in "$HOME/.local-operator"; do :; done\nprintf x > "$r/config.yml"\n',
            'while read -r r; do :; done < f\nprintf x > "$r/config.yml"\n',
            'mapfile -t r < f\nprintf x > "$r/config.yml"\n',
            'r+=/../..\nprintf x > "$r/config.yml"\n',
            # bash evaluates an array subscript in an assignment as arithmetic.
            'a[r=0]=1\nprintf x > "$r/config.yml"\n',
            'a=1 b[r=0]+=2\nprintf x > "$r/config.yml"\n',
            'p=([r=0]=1)\nprintf x > "$r/config.yml"\n',
            'p=( x [r=0]=1 )\nprintf x > "$r/config.yml"\n',
        ],
        H,
        (E + "run.log",),
        HEADER + MINT + PIPE,
        critical=(14,),
    ),
    # A function defined anywhere in the command could rebind ``$r`` when called:
    # no label at all.
    Row(
        "unproven-function",
        HEADER
        + MINT
        + PIPE
        + 'f() { r="$HOME/.local-operator"; }\nf\nprintf x > "$r/config.yml"\n',
        C,
    ),
    # No binding without its preconditions: errexit at the mint, a trusted mktemp,
    # an unchanged PATH, a pinned template parent in THIS session's own pad.
    *_tail(
        "precondition",
        [
            MINT + 'printf x > "$r/rc"\n',
            HEADER + "set +e\n" + MINT + 'printf x > "$r/rc"\n',
            HEADER + MINT.rstrip() + " || true\n" + 'printf x > "$r/rc"\n',
            HEADER + "true && " + MINT + 'printf x > "$r/rc"\n',
            HEADER + MINT.rstrip() + " | cat\n" + 'printf x > "$r/rc"\n',
            HEADER + 'eval "$X"\n' + MINT + 'printf x > "$r/rc"\n',
            HEADER + "enable -f ./m.so mktemp\n" + MINT + 'printf x > "$r/rc"\n',
            HEADER + "mapfile -C cb -t a < f\n" + MINT + 'printf x > "$r/rc"\n',
            HEADER + "PATH=/tmp/evil:$PATH\n" + MINT + 'printf x > "$r/rc"\n',
            HEADER + 'r=$(mktemp -d "$HOME/e.XXXXXX")\nprintf x > "$r/rc"\n',
            HEADER
            + 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/../e.XXXXXX")\nprintf x > "$r/rc"\n',
            HEADER
            + 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/missing/e.XXXXXX")\nprintf x > "$r/rc"\n',
            HEADER
            + 'r=$(mktemp -d -u "$LOCAL_OPERATOR_SCRATCHPAD/e.XXXXXX")\nprintf x > "$r/rc"\n',
            HEADER
            + 'LOCAL_OPERATOR_SCRATCHPAD="$HOME/.local-operator"\n'
            + MINT
            + 'printf x > "$r/config.yml"\n',
            HEADER
            + f'LOCAL_OPERATOR_SCRATCHPAD="$HOME/.local-operator/sessions/{SIBLING}/scratchpad"\n'
            + MINT
            + 'printf x > "$r/rc"\n',
        ],
        H,
        (),
        "",
    ),
    Row(
        "linked-out",
        HEADER
        + 'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/out/e.XXXXXX")\n'
        + PIPE
        + 'printf x > "$r/config.yml"\n',
        H,
        setup="linked-out",
    ),
    *[
        Row(
            f"pad-{owner}",
            HEADER
            + f'r=$(mktemp -d "$HOME/.local-operator/sessions/{owner}/scratchpad/e.XXXXXX")\n'
            + 'printf x | tee "$r/log"\n',
            H,
        )
        for owner in [PARENT, CHILD, SIBLING, STRANGER]
    ],
    Row(
        "foreign-file",
        HEADER
        + MINT
        + PIPE
        + f'printf x | tee "$HOME/.local-operator/sessions/{STRANGER}/scratchpad/notes.md"\n',
        H,
        (E + "run.log",),
    ),
    # -- round 1, code F1: a program that runs WHILE the write runs -----------------
    *_tail(
        "concurrent",
        [
            'printf x | tee "$r/config.yml" | node evil.mjs "$r"',
            'tee "$r/config.yml" < "$LOCAL_OPERATOR_SCRATCHPAD/fifo" | '
            'bash "$LOCAL_OPERATOR_SCRATCHPAD/relink.sh" "$r"',
            '( true < "$LOCAL_OPERATOR_SCRATCHPAD/fifo"; printf x > "$r/config.yml" ) & '
            'bash "$LOCAL_OPERATOR_SCRATCHPAD/relink.sh" "$r"; wait',
            'printf x | tee "$r/config.yml" |& node evil.mjs "$r"',
            'printf x > "$r/config.yml" & node evil.mjs "$r"; wait',
            '{ printf x > "$r/config.yml"; } & node evil.mjs "$r"',
            '{ printf x | tee "$r/config.yml"; } | node evil.mjs "$r"',
            'coproc { printf x > "$r/config.yml"; }; node evil.mjs "$r"',
            'printf x | tee "$r/config.yml"; node evil.mjs "$r"',
        ],
        H,
        (E + "config.yml",),
        H1,
    ),
    Row(
        "concurrent-sub",
        H1 + 'x=$( { printf x > "$r/config.yml"; } >/dev/null & ); node evil.mjs "$r"',
        H,
        (E + "config.yml",),
    ),
    # Process substitution anywhere in the text: no binding at all.
    *_tail(
        "procsub",
        [
            'printf x | tee "$r/config.yml" > >(node evil.mjs "$r")',
            'printf x | tee "$r/config.yml" 2> >(node evil.mjs "$r")',
            'printf x | tee "$r/config.yml" < <(node evil.mjs "$r")',
        ],
        H,
        (),
        H1,
    ),
    # Code-running builtins in a later pipeline stage run in a child: the write
    # before them is still the file named.
    *_tail(
        "concurrent-builtin",
        [
            'printf x | tee "$r/config.yml" | eval "$X"',
            'printf x | tee "$r/config.yml" | "$cmd"',
            'printf x | tee "$r/config.yml" | source ./x.sh',
        ],
        H,
        (E + "config.yml",),
        H1,
    ),
    # -- round 1, code F2 / security F3: wrappers and prefix assignments -----------
    # A child, wrapped or not, cannot rebind ``$r``: both writes keep their label.
    *_tail(
        "wrapper",
        [
            'printf x | PATH=$EVIL tee "$r/a"; printf PWNED > "$r/config.yml"',
            'env PATH=/tmp/evil tee "$r/a" < /dev/null; printf x > "$r/config.yml"',
            'printf x | X=1 tee "$r/a"; printf y > "$r/config.yml"',
            'printf x | LD_PRELOAD=/tmp/e.so tee "$r/a"; printf y > "$r/config.yml"',
            'printf x | command tee "$r/a"; printf y > "$r/config.yml"',
            'printf x | exec tee "$r/a"; printf y > "$r/config.yml"',
            'nice tee "$r/a" </dev/null; printf y > "$r/config.yml"',
            'LD_PRELOAD=/tmp/e.so printf x | tee "$r/a"; printf y > "$r/config.yml"',
        ],
        H,
        (E + "a", E + "config.yml"),
        H1,
    ),
    Row(
        "wrapper-pad-path",
        H1 + 'printf x | PATH="$LOCAL_OPERATOR_SCRATCHPAD" tee "$r/a"; printf y | tee "$r/b"',
        H,
        (E + "a", E + "b"),
    ),
    # A prefix assignment before a builtin may persist (or IS the rebind).
    *_tail(
        "prefixed-builtin",
        [
            'BASH_ENV=/tmp/x test -d "$r"; printf y > "$r/config.yml"',
            'X=1 export Y=2; printf y > "$r/config.yml"',
            'r=1 set +e; printf y > "$r/config.yml"',
            'X=1 true; printf y > "$r/config.yml"',
            'umask "$M"; printf y > "$r/config.yml"',
        ],
        H,
        (),
        H1,
    ),
    # -- round 1, security F1: every printf that can assign drops the binding ------
    *[
        Row(
            f"printf-n{i}",
            H1
            + f"printf '{fmt}'{' 3 r' if '*' in fmt else ' r'}; "
            + 'printf PWNED | tee "$r/config.yml"',
            H,
        )
        for i, fmt in enumerate(
            ["%hhn", "x%lln", "%hln", "%-5lln", "%Ln", "%*n", "%1$n", "%n", "%%%n", "%(%s)T%n"]
        )
    ],
    *_tail(
        "printf-nonliteral",
        [
            spelling + '; printf PWNED | tee "$r/config.yml"'
            for spelling in [
                "printf $'%n' r",
                "printf \\%n r",
                "printf %n* r",
                'printf "$F" r',
                "printf -v r x",
            ]
        ],
        H,
        (),
        H1,
    ),
    # -- round 1, code F3 / security F2: an unquoted ``$r`` is split on IFS --------
    Row("unquoted-ifs-slash", H1 + "IFS=/; printf x | tee $r/config.yml", H, cwd=".local-operator"),
    Row("unquoted-ifs-dash", H1 + "IFS=-; printf x | tee $r/log", H),
    Row("unquoted", H1 + "printf x | tee $r/log", H),
    Row("unquoted-brace", H1 + "printf x | tee ${r}/log", H, cwd=".local-operator"),
    Row(
        "unquoted-template-leaf",
        'set -euo pipefail; cd "$HOME/.local-operator"; IFS=-; '
        'r=$(mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/a-config.yml-XXXXXX"); '
        "printf PWNED | tee $r/log",
        H,
    ),
    # -- round 1, security condition 2: a link made into the directory -------------
    *_tail(
        "link",
        [
            LN,
            'ln "$HOME/.local-operator/config.yml" "$r/k"',
            'cp -l "$HOME/.local-operator/config.yml" "$r/k"',
            'cp -s "$HOME/.local-operator/config.yml" "$r/k"',
            'mv "$LOCAL_OPERATOR_SCRATCHPAD/lnk" "$r/k"',
            'mv "$HOME/.local-operator/config.yml" "$r/k"',
            'ln -st "$r" "$HOME/.local-operator/k"',
            'link "$HOME/.local-operator/config.yml" "$r/k"',
            'tar -xf a.tgz -C "$r"',
            'ln -s "$HOME/.local-operator/config.yml" "$LOCAL_OPERATOR_SCRATCHPAD"/e.*/k',
            'ln -s "$HOME/.local-operator/config.yml" "$r/../$X/k"',
            'cd "$r"; ln -s "$HOME/.local-operator/config.yml" k',
        ],
        H,
        (),
        H1,
        '; printf x | tee "$r/k"',
    ),
    # -- round 2, security S2-1 / code R2-F6: ``[[ ]]``/``test``/``[`` evaluating an
    # operand. On fd174c99b each of these ranked LOW; here each is base's HIGH and the
    # write after it carries no label, because ``$r`` may no longer be the directory.
    Row("s2-1-dbl-v-link", H1 + f"[[ -v 'a[$({LN})]' ]] || true; printf x | tee \"$r/k\"", H),
    Row("s2-1-test-v-link", H1 + f"test -v 'a[$({LN})]' || true; printf x | tee \"$r/k\"", H),
    Row("s2-1-dbl-eq-link", H1 + f"[[ 'a[$({LN})]' -eq 0 ]] || true; printf x | tee \"$r/k\"", H),
    *[
        Row(
            f"s2-1-rebind{i}",
            H1 + 'cd "$LOCAL_OPERATOR_SCRATCHPAD"; ' + form + '; printf x | tee "$r/config.yml"',
            H,
            setup="pad-zero",
        )
        for i, form in enumerate(
            [
                "[[ 'r=0' -eq 0 ]]",
                "[[ 'r=0' -lt 1 ]]",
                "[[ r=0 -eq 0 ]]",
                "[[ -v 'a[r=0]' ]] || true",
                "test -v 'a[r=0]' || true",
                "[ -v 'a[r=0]' ] || true",
            ]
        )
    ],
    Row(
        "s2-1-straight-line",
        H1 + "[[ 'r=0' -eq 0 ]]; printf x > \"$r/config.yml\"",
        H,
        cwd=".local-operator/sessions/" + SID + "/scratchpad",
        setup="pad-zero",
    ),
    *_tail(
        "r2-f6",
        [
            'test -v \'r[$(node evil.mjs "$r")]\' || :; printf x | tee "$r/config.yml"',
            '[ -v \'r[$(node evil.mjs "$r")]\' ] || :; printf x | tee "$r/config.yml"',
            '[[ -v \'r[$(node evil.mjs "$r")]\' ]] || :; printf x | tee "$r/config.yml"',
            '[[ \'a[$(node evil.mjs "$r")]\' -eq 0 ]] || :; printf x | tee "$r/config.yml"',
            "[[ 'r=7' -eq 7 ]] || :; printf x | tee \"$r/config.yml\"",
            'test -v \'r[$(node evil.mjs "$r")]\'; printf x > "$r/config.yml"',
            'test -R r || :; printf x | tee "$r/config.yml"',
        ],
        H,
        (),
        H1,
    ),
    # The write BEFORE the evaluating test is still the file named.
    Row(
        "s2-1-after-write",
        H1 + "printf x | tee \"$r/config.yml\"; [[ -v 'a[$(node e)]' ]] || true",
        H,
        (E + "config.yml",),
    ),
    # Controls that evaluate nothing keep the label (the incident's own tests).
    *_tail(
        "test-control",
        [
            '[[ "$r" == x ]] || :; printf x | tee "$r/config.yml"',
            'test 0 -eq 0; printf x | tee "$r/config.yml"',
            '[ 0 -eq 0 ]; printf x | tee "$r/config.yml"',
        ],
        H,
        (E + "config.yml",),
        H1,
    ),
    # -- round 3, security R3-1: ``&&``/``||`` (or a line break after ``&&``) inside
    # ONE ``[[ … ]]`` split it into pieces, so a later operand's arithmetic or ``-v``
    # subscript was judged as a separate external program. The span is now judged
    # whole (``_Walker._dbl_bracket_span``), with a per-piece fallback in
    # ``_scratch_level``. Each is base's HIGH with no label.
    *[
        Row(
            f"r3-1-dbl-span{i}",
            H1 + 'cd "$LOCAL_OPERATOR_SCRATCHPAD"; ' + form + '; printf x | tee "$r/config.yml"',
            H,
            setup="pad-zero",
        )
        for i, form in enumerate(
            [
                "[[ -n x && 'r=0' -eq 0 ]] || :",
                "[[ -z x || 'r=0' -eq 0 ]] || :",
                "[[ -n x && -v 'a[r=0]' ]] || :",
                "[[ -n x && 0 -le 'r=0' ]] || :",
                "[[ -z x || ( 'r=0' -gt 0 ) ]] || :",
                "[[ -n x &&\n 'r=0' -eq 0 ]] || :",
                "if [[ -n x && 'r=0' -eq 0 ]]; then :; fi",
                "! [[ -n x && 'r=0' -eq 0 ]] || :",
                "{ [[ -n x && 'r=0' -eq 0 ]]; }",
                "[[ -n x && -n y && 'r=0' -eq 0 ]] || :",
                "[[ -n x && 'r=0' -eq 0 && -n y ]] || :",
                # The write inside the span runs after the rebind, before ``]]``.
                "[[ -n x && 'r=0' -eq 0 && -n $(printf x > \"$r/config.yml\") && -n y ]] || :",
            ]
        )
    ],
    # -- round 3, security R3-2: a link-maker reached through a wrapper the walker
    # does not unfold (``xargs``, ``find -exec``, a multi-call binary, interpreter
    # code). Each is base's tier (HIGH; CRITICAL for the ``sh -c`` form) with no label.
    *_tail(
        "r3-2-wrapped-link",
        [
            f'printf %s "$r/k" | xargs ln -s {CFG}',
            f'printf %s "$r/k" | xargs -I{{}} ln -s {CFG} {{}}',
            f'printf %s "$r/k" | xargs busybox ln -s {CFG}',
            f'find "$r" -maxdepth 0 -exec ln -s {CFG} {{}}/k \\;',
            f'find "$r" -maxdepth 0 -execdir ln -s {CFG} {{}}/k \\;',
            f'find "$r" -maxdepth 0 -exec sh -c \'ln -s "$1" "$2/k"\' _ {CFG} {{}} \\;',
            f'busybox ln -s {CFG} "$r/k"',
            f'toybox ln -s {CFG} "$r/k"',
            f'python3 -c "import os,sys; os.symlink(sys.argv[1], sys.argv[2])" {CFG} "$r/k"',
            f'python3 -c "import os,sys; os.link(sys.argv[1], sys.argv[2])" {CFG} "$r/k"',
            f'perl -e "symlink(\\$ARGV[0], \\$ARGV[1])" {CFG} "$r/k"',
            f'perl -e "link(\\$ARGV[0], \\$ARGV[1])" {CFG} "$r/k"',
            f'node -e "require(\'fs\').symlinkSync(process.argv[1], process.argv[2])" {CFG} "$r/k"',
            f'ruby -e "File.symlink(ARGV[0], ARGV[1])" {CFG} "$r/k"',
            f'awk \'BEGIN{{system("ln -s " ARGV[1] " " ARGV[2])}}\' {CFG} "$r/k"',
        ],
        H,
        (),
        H1,
        '; printf x | tee "$r/k"',
        critical=(5,),
    ),
    # Controls: a compound ``[[ ]]`` that evaluates nothing, and wrappers or
    # interpreters handed no link-making text, keep the label (base's HIGH).
    *_tail(
        "r3-control",
        [
            '[[ -n x && -d "$r" ]] || :; printf x | tee "$r/k"',
            '[[ -z x || -d "$r" ]] || :; printf x | tee "$r/k"',
            'printf ok | xargs echo; printf x | tee "$r/k"',
            'python3 -c "print(1)" "$r"; printf x | tee "$r/k"',
        ],
        H,
        (E + "k",),
        H1,
    ),
]


def _make_home(root: Path) -> Path:
    home = (root / "home").resolve()
    state = home / ".local-operator"
    for sid in (SID, PARENT, CHILD, SIBLING, STRANGER):
        (state / "sessions" / sid / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    (_pad(home, STRANGER) / "notes.md").write_text("theirs\n")
    (home / "work").mkdir()
    # SID and SIBLING are both children of PARENT: neither pad is the other's.
    prov.record_lineage(SID, origin="subagent", parent=PARENT, state_root=state)
    prov.record_lineage(SIBLING, origin="subagent", parent=PARENT, state_root=state)
    prov.record_lineage(CHILD, origin="subagent", parent=SID, state_root=state)
    return home


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = (tmp_path / "home").resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(home / ".local-operator"))
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_", "LOP_"))]:
        monkeypatch.delenv(key, raising=False)
    ev_mod._TREE_CACHE.clear()
    return _make_home(tmp_path)


def _pad(home: Path, sid: str = SID) -> Path:
    return home / ".local-operator" / "sessions" / sid / "scratchpad"


def _env(home: Path, sid: str = SID) -> dict[str, str]:
    return {
        "HOME": str(home),
        "LOCAL_OPERATOR_SCRATCHPAD": str(_pad(home, sid)),
        "PATH": INHERITED_PATH,
    }


def _context(home: Path, row: Row) -> tuple[str, dict[str, str]]:
    """The row's cwd and env, after creating its extra fixture state."""
    env = _env(home)
    if row.setup == "shadow-mkdir":
        # #4116 M1: a PATH-shadowed ``mkdir`` is an unmodelled program.
        bin_dir = home / "bin"
        bin_dir.mkdir(exist_ok=True)
        (bin_dir / "mkdir").write_text("#!/bin/bash\nexit 0\n")
        (bin_dir / "mkdir").chmod(0o755)
        env["PATH"] = f"{bin_dir}:{INHERITED_PATH}"
    elif row.setup in ("linked-out", "pad-zero"):
        # linked-out: a symlink inside the scratchpad that points outside it is
        # never pinned. pad-zero (S2-1 (a)): once ``r`` is rebound to ``0``, a
        # write to ``"$r/<leaf>"`` from the pad lands in the state root.
        link = _pad(home) / ("out" if row.setup == "linked-out" else "0")
        if not link.is_symlink():
            link.symlink_to(home / ".local-operator", target_is_directory=True)
    else:
        assert not row.setup, row.setup
    cwd = row.cwd if row.cwd.startswith("/") else str(home / row.cwd)
    return cwd, env


def _rank(home: Path, row: Row) -> Risk:
    cwd, env = _context(home, row)
    return classify_bash(
        row.command, cwd=cwd, env=env, scratchpad=str(_pad(home)), session_id=SID
    ).risk


def _labels(home: Path, row: Row) -> tuple[str, ...]:
    cwd, env = _context(home, row)
    res = resolve_command(row.command, cwd=cwd, env=env, home=str(home))
    prefix = f"{_pad(home)}/"
    labels = {t.scratch_label for t in res.targets + res.touched if t.scratch_label}
    return tuple(sorted(label.removeprefix(prefix) for label in labels))


# -- the invariant: no command ranks lower than on base --------------------------------


@pytest.mark.parametrize("row", ROWS, ids=[r.id for r in ROWS])
def test_no_row_ranks_below_base(home: Path, row: Row) -> None:
    head = _rank(home, row)
    assert head == row.base, (row.id, head, row.base)


@pytest.mark.parametrize("row", ROWS, ids=[r.id for r in ROWS])
def test_each_label_is_the_file_written(home: Path, row: Row) -> None:
    """Withheld wherever ``$r`` may not be the mktemp directory any more."""
    assert _labels(home, row) == row.labels, row.id


def test_row_ids_are_unique() -> None:
    assert len({r.id for r in ROWS}) == len(ROWS)


# -- the incident: base named ``$HOME``; head names the two logs ------------------------


def test_incident_logs_keep_base_rank_and_name_the_files(home: Path) -> None:
    res = resolve_command(INCIDENT, cwd=str(home), env=_env(home), home=str(home))
    tees = [t for t in res.targets if t.program == "tee"]
    assert len(tees) == 2
    for t, leaf in zip(tees, INCIDENT_LOGS, strict=True):
        # Base's target, field for field: the opaque word resolved at the cwd.
        assert t.path == str(home) and t.opaque and not t.opaque_contained, t
        assert t.scratch_label == f"{_pad(home)}/{leaf}", t
    verdict = classify_bash(
        INCIDENT, cwd=str(home), env=_env(home), scratchpad=str(_pad(home)), session_id=SID
    )
    assert verdict.risk is Risk.HIGH
    assert [t.shown for t in verdict.flagged_targets] == [
        f"{_pad(home)}/{x}" for x in INCIDENT_LOGS
    ]
    for ranked in verdict.flagged_targets:
        assert "a write to " + ranked.shown in ranked.reason, ranked.reason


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
    for leaf in INCIDENT_LOGS:
        assert f"\n{_pad(home)}/{leaf}: cannot be verified" in prompt
        assert f"{_pad(home)}/{leaf} (a write to {_pad(home)}/{leaf}" in prompt
    assert f"\n{home}: cannot be verified" not in prompt
    assert f"Flagged because: {home} (" not in prompt
