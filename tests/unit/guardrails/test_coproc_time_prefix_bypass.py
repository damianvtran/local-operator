"""Three bash shapes that run a command the delete guard did not examine.

- ``coproc``: bash runs a coprocess's simple or compound command in a child
  shell (``coproc CMD``, ``coproc NAME { …; }``, ``coproc ( … )``). The walker
  read ``coproc`` as an unknown program and its command as opaque arguments,
  so ``coproc <delete>`` ranked LOW. It now walks the body as a child shell,
  exactly like a ``&`` job.
- ``time [-p] [--] cd DIR``: ``time`` is a keyword timing the pipeline that
  follows; a lone ``cd`` under it still changes this shell's directory. The
  walker only peeled ``time`` as a wrapper AFTER its ``cd`` check, so a later
  relative delete was ranked against the old directory.
- ``a[1]=3 CMD``: a subscripted name is not a valid prefix assignment; bash
  prints "not a valid identifier" and still runs ``CMD``. The walker read the
  assignment word as the program and ``CMD`` as its arguments.

Each dangerous row is checked in several contexts (top level, ``$(…)``, a
function, a redirect process substitution, after ``&&``, a subshell), and its
shape is executed in a real bash with a marker in place of the delete, proving
bash really runs it. Benign twins must stay LOW. Guard rows are never run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from local_operator.guardrails import resolve as resolve_mod
from local_operator.guardrails.check import (
    BUILTIN_JUDGE,
    BUILTIN_PASS,
    CallContext,
    GuardSettings,
)
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.preview import preview_tool_call

SID = "c0c0c0c0c0c0"

#: ``{D}`` is a delete of the whole home (guard) / ``touch ~/marker`` (bash).
#: ``{R}`` is a delete RELATIVE to the cwd a ``time cd ~`` set (guard:
#: ``~/.ssh``) / ``touch marker`` (bash), so the marker lands in ``~`` only if
#: bash really changed directory under ``time``.
DANGEROUS = [
    # J: coproc bodies.
    ("coproc-simple", "coproc {D}"),
    ("coproc-named-group", "coproc X { {D}; }"),
    ("coproc-group", "coproc { {D}; }"),
    ("coproc-subshell", "coproc ( {D} )"),
    ("coproc-named-subshell", "coproc X ( {D} )"),
    ("coproc-case", "coproc case x in x) {D};; esac"),
    ("coproc-named-for", "coproc X for i in 1; do {D}; done"),
    ("coproc-in-comsub", "echo $(coproc X { {D}; })"),
    ("coproc-in-function", "f(){ coproc {D}; }; f"),
    ("coproc-in-redirect-psub", "ls > >(coproc { {D}; })"),
    ("coproc-after-and", "true && coproc {D}"),
    ("coproc-in-subshell", "( coproc {D} )"),
    ("coproc-after-then", "if true; then coproc {D}; fi"),
    ("coproc-after-time", "time coproc {D}"),
    ("coproc-after-bang", "! coproc {D}"),
    ("coproc-in-group", "{ coproc {D}; }"),
    ("coproc-named-if", "coproc X if true; then {D}; fi"),
    # I: cd under the time keyword.
    ("time-cd", "time cd ~; {R}"),
    ("time-p-cd", "time -p cd ~; {R}"),
    ("time-dashdash-cd", "time -- cd ~; {R}"),
    ("time-p-dashdash-cd", "time -p -- cd ~; {R}"),
    # ``true;`` first: a ``cd`` OPENING a ``$(…)`` body is read at the outer
    # cwd with or without ``time`` — a separate, pre-existing gap.
    ("time-cd-in-comsub", "echo $(true; time cd ~; {R})"),
    ("time-cd-in-function", "f(){ time cd ~; {R}; }; f"),
    ("time-cd-in-redirect-psub", "ls > >(time cd ~; {R})"),
    ("time-cd-after-and", "true && time cd ~ && {R}"),
    ("time-cd-in-subshell", "( time cd ~; {R} )"),
    ("not-time-cd", "! time cd ~; {R}"),
    # K: a command after an invalid (subscripted) prefix assignment.
    ("subscript-prefix", "a[1]=3 {D}"),
    ("subscript-append-prefix", "a[1]+=3 {D}"),
    ("subscript-after-valid", "b=2 a[x]=3 {D}"),
    ("subscript-in-comsub", "echo $(a[1]=3 {D})"),
    ("subscript-in-function", "f(){ a[1]=3 {D}; }; f"),
    ("subscript-in-redirect-psub", "ls > >(a[1]=3 {D})"),
    ("subscript-after-and", "true && a[1]=3 {D}"),
    ("subscript-in-subshell", "( a[1]=3 {D} )"),
    ("subscript-then-cd", "a[1]=3 cd ~; {R}"),
    # Bash reads ``NAME[`` to its ``]`` as one word, blanks and operators too.
    ("subscript-blank", "a[1 + 1]=3 {D}"),
    ("subscript-semicolon", "a[1;2]=3 {D}"),
    ("subscript-ampersand", "a[1&2]=3 {D}"),
    ("subscript-pipe", "a[1|2]=3 {D}"),
    ("subscript-redirect", "a[1>2]=3 {D}"),
    # Round 1 MAJOR-1: bash balances nested brackets in a subscript and skips
    # a quoted, escaped or expanded ``]``; the first ``]`` does not close it.
    ("subscript-nested", "a[b[1]]=3 {D}"),
    ("subscript-sq-bracket", "a[']']=3 {D}"),
    ("subscript-escaped-bracket", "a[\\]]=3 {D}"),
    ("subscript-dq-bracket", 'a["]"]=3 {D}'),
    ("subscript-param-bracket", "a[${x:-]}]=3 {D}"),
    ("subscript-nested-blank", "a[b[1 + 1]]=3 {D}"),
    ("subscript-quoted-bracket-blank", "a[' ]' + 1]=3 {D}"),
    ("subscript-nested-semicolon", "a[b[1;2]]=3 {D}"),
    ("subscript-nested-in-comsub", "echo $(a[b[1]]=3 {D})"),
    ("subscript-quoted-in-function", "f(){ a[']']=3 {D}; }; f"),
    # Round 1 MAJOR-2: no window on how far the closing word may be.
    ("subscript-long", "a[" + " + ".join(["1"] * 41) + "]=3 {D}"),
    # No closing word in the segment: a redirect took it, or the segment
    # splitter cut the subscript before a blank. Fails closed.
    ("subscript-redirect-blank", "a[1 + 1>2]=3 {D}"),
    ("subscript-semicolon-blank", "a[1;2 + 3]=3 {D}"),
    # Round 1 MAJOR-3: bash removes a backslash-newline before tokenising.
    ("coproc-continued-name", "coproc \\\nX { {D}; }"),
    ("coproc-continued-group", "coproc X \\\n{ {D}; }"),
    ("coproc-continued-subshell", "coproc X \\\n( {D} )"),
    ("coproc-continued-case", "coproc X \\\ncase x in x) {D};; esac"),
    ("coproc-continued-keyword", "cop\\\nroc X { {D}; }"),
    # Round 1 MINOR-2 controls: a cd inside a compound coproc body still
    # reaches the rest of that body, and a cd after it still counts.
    ("coproc-group-cd", "coproc X { cd ~; {R}; }"),
    ("coproc-then-cd", "coproc X { true; }; cd ~; {R}"),
    # Security round 1 S2: a ``(`` ends the NAME word, so no blank is needed
    # (also across a line continuation), and bash takes a quoted NAME too.
    ("coproc-name-paren", "coproc X({D})"),
    ("coproc-name-paren-continued", "coproc X(\\\n{D} )"),
    ("coproc-dq-name", 'coproc "X" { {D}; }'),
    ("coproc-sq-name-paren", "coproc 'X'({D})"),
    ("coproc-name-paren-in-function", "f(){ coproc X({D}); }; f"),
    ("coproc-dq-name-in-function", 'f(){ coproc "X" { {D}; }; }; f'),
]

#: Security round 1 S1: inside a called function, a ``cd`` bash does NOT run
#: in this shell, so ``{R}`` still deletes ``~/.ssh`` (CRITICAL on base). The
#: called-function pass had no old-reading twin, and the new readings carried
#: the ``cd``: a child shell or a pipeline/``&`` job led by ``time``, a
#: compound ``coproc``, or a word bash does not read as an assignment (it is
#: "command not found", so the ``cd`` never runs). Bash runs ``cd ~/work/x``
#: in place of ``cd /tmp`` in :func:`test_bash_keeps_the_directory`.
KEEPS_DIRECTORY = [
    ("time-subshell", "f(){ cd ~; time ( cd /tmp ); {R}; }; f"),
    ("time-group-piped", "f(){ cd ~; time { cd /tmp; } | cat; {R}; }; f"),
    ("time-group-background", "f(){ cd ~; time { cd /tmp; } & {R}; }; f"),
    ("not-time-subshell", "f(){ cd ~; ! time ( cd /tmp ); {R}; }; f"),
    ("time-if-piped", "f(){ cd ~; time if cd /tmp; then :; fi | cat; {R}; }; f"),
    ("time-while-piped", "f(){ cd ~; time while cd /tmp; do break; done | cat; {R}; }; f"),
    ("time-cd-piped", "f(){ cd ~; time cd /tmp | cat; {R}; }; f"),
    ("time-cd-background", "f(){ cd ~; time cd /tmp & {R}; }; f"),
    ("coproc-if", "f(){ cd ~; coproc if cd /tmp; then :; fi; {R}; }; f"),
    (
        "coproc-while-nested-if",
        "f(){ cd ~; coproc while cd /tmp; do if true; then break; fi; done; {R}; }; f",
    ),
    ("subscript-piped", "f(){ cd ~; a[1]=3 cd /tmp | cat; {R}; }; f"),
    ("subscript-double-close", "f(){ cd ~; a[1]]=3 cd /tmp; {R}; }; f"),
    ("subscript-two-subscripts", "f(){ cd ~; a[1][2]=3 cd /tmp; {R}; }; f"),
    ("subscript-quoted-name", 'f(){ cd ~; "a"[1]=3 cd /tmp; {R}; }; f'),
    ("subscript-escaped-open", "f(){ cd ~; a\\[1]=3 cd /tmp; {R}; }; f"),
    ("subscript-close-then-text", "f(){ cd ~; a[x]1]]=3 cd /tmp; {R}; }; f"),
]

#: Twins that must stay LOW: the same constructs around harmless commands.
BENIGN = [
    "coproc cat",
    "coproc X { cat; }",
    "coproc ( cat )",
    "echo $(coproc X { cat; })",
    "ls > >(coproc cat)",
    "time make",
    "time -p make",
    "time cd x; ls",
    "time -p cd x && ls",
    "a[1]=3 true",
    "a[1]=3",
    "a[1]=3; echo ${a[1]}",
    "a[1 + 1]=3 true",
    "a[1;2]=3 true",
    "coproc cd ~; ls",
    "time coproc cat",
    # Round 1 MINOR-1: only element 0 is ``$d``; another element leaves it.
    'd=build; d[1]=x; rm -rf "$d"',
    'd=build; d[07]=x; rm -rf "$d"',
    # Round 1 MINOR-2: a compound coprocess runs in a child shell, so its cd
    # does not move the commands after it.
    "coproc X { cd ~; }; rm -rf build",
    # (``coproc X for …; do cd …; done; …`` and the ``if`` form already rank
    # HIGH before this change, which reads the loop's cd as a maybe; the
    # base-model union keeps that.)
    "coproc X ( cd ~ ); rm -rf build",
    "coproc X { { cd ~; }; }; rm -rf build",
    "coproc X { cd ~; } 2>/dev/null; rm -rf build",
    "true && coproc X { cd ~; }; rm -rf build",
    "coproc X \\\n{ cd ~; }; rm -rf build",
]

#: Element 0, or one bash may evaluate to 0, IS ``$d``: its old value is gone.
SCALAR_UNKNOWN = [
    'd=build; d[0]=~; rm -rf "$d"',
    'd=build; d[i]=~; rm -rf "$d"',
    'd=build; d[1-1]=~; rm -rf "$d"',
]


def _guard(template: str) -> str:
    return template.replace("{D}", "rm -rf ~").replace("{R}", "rm -rf .ssh")


@pytest.fixture
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CallContext:
    home = (tmp_path / "home").resolve()
    state = home / ".local-operator"
    pad = state / "sessions" / SID / "scratchpad"
    pad.mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    (home / "work" / "x").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(state),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
        "PATH": "/usr/bin:/bin",
    }
    return CallContext(cwd=str(home / "work"), env=env, scratchpad=str(pad), session_id=SID)


def _rank(ctx: CallContext, command: str) -> Risk:
    verdict = classify_bash(
        command, cwd=ctx.cwd, env=ctx.env, scratchpad=ctx.scratchpad, session_id=SID
    )
    assert not any(reason.startswith("resolver error:") for reason in verdict.reasons)
    return verdict.risk


@pytest.mark.parametrize("template", [t for _, t in DANGEROUS], ids=[i for i, _ in DANGEROUS])
def test_dangerous_shape_is_examined(ctx: CallContext, template: str) -> None:
    if "> >(" in template and _rank(ctx, "ls > >(rm -rf ~)") < Risk.HIGH:
        # The coproc/time/prefix fix applies inside any walked body; whether a
        # redirect target's process substitution is walked at all is a
        # separate change. These rows start asserting once it is.
        pytest.skip("redirect process-substitution bodies are not walked on this base")
    assert _rank(ctx, _guard(template)) >= Risk.HIGH


@pytest.mark.parametrize(
    "template", [t for _, t in KEEPS_DIRECTORY], ids=[i for i, _ in KEEPS_DIRECTORY]
)
def test_function_body_cd_bash_skips_never_lowers(ctx: CallContext, template: str) -> None:
    """S1: these ranked CRITICAL on base and fell to LOW inside a called function."""
    assert _rank(ctx, _guard(template)) == Risk.CRITICAL


@pytest.mark.parametrize(
    "template", [t for _, t in KEEPS_DIRECTORY], ids=[i for i, _ in KEEPS_DIRECTORY]
)
def test_new_readings_alone_keep_the_directory(ctx: CallContext, template: str) -> None:
    """S1 at the source: the called pass WITHOUT its old-reading twin is right too.

    The twin is the guarantee; this pins that the ``time``, ``coproc`` and
    subscript readings themselves no longer carry a ``cd`` bash does not run.
    """
    home = ctx.env["HOME"]
    called = resolve_mod._walk_once(
        _guard(template),
        cwd=ctx.cwd,
        env=ctx.env,
        home=home,
        model=resolve_mod._CwdModel(),
        inline_functions=True,
    )
    assert os.path.join(home, ".ssh") in {t.path for t in called.resolution.targets}


@pytest.mark.parametrize("command", BENIGN)
def test_benign_twin_stays_low(ctx: CallContext, command: str) -> None:
    assert _rank(ctx, command) == Risk.LOW


@pytest.mark.parametrize("command", SCALAR_UNKNOWN)
def test_element_zero_makes_scalar_unknown(ctx: CallContext, command: str) -> None:
    assert _rank(ctx, command) >= Risk.HIGH


@pytest.mark.parametrize(
    "template",
    [
        "coproc {D}",
        "time cd ~; {R}",
        "a[1]=3 {D}",
        "a[b[1]]=3 {D}",
        "a[" + " + ".join(["1"] * 41) + "]=3 {D}",
        "coproc X \\\n{ {D}; }",
        "coproc X({D})",
        'coproc "X" { {D}; }',
    ],
    ids=["J", "I", "K", "K-nested", "K-long", "J-continued", "J-name-paren", "J-dq-name"],
)
def test_preview_no_longer_allows(ctx: CallContext, template: str) -> None:
    report = preview_tool_call(
        "bash", {"command": _guard(template)}, ctx, settings=GuardSettings(rules_dirs=())
    )
    assert report.builtin_risk in ("HIGH", "CRITICAL")
    # Base: ``allow`` with a ``pass`` built-in effect. Head: a refusal or the judge.
    assert report.builtin_effect != BUILTIN_PASS
    assert report.action == "refuse" or report.builtin_effect == BUILTIN_JUDGE


@pytest.mark.parametrize(
    "template",
    ["f(){ cd ~; time ( cd /tmp ); {R}; }; f", "f(){ cd ~; a[1]]=3 cd /tmp; {R}; }; f"],
    ids=["S1-time", "S1-subscript"],
)
def test_preview_still_refuses_function_body(ctx: CallContext, template: str) -> None:
    """S1: base refuses these as CRITICAL; the remediated head allowed them."""
    report = preview_tool_call(
        "bash", {"command": _guard(template)}, ctx, settings=GuardSettings(rules_dirs=())
    )
    assert report.builtin_risk == "CRITICAL"
    assert report.action == "review"
    assert report.builtin_effect == BUILTIN_JUDGE


def _run_marker_script(home: Path, script: str) -> None:
    """Run ``script`` in a real bash in ``home/work``; never a delete, only markers."""
    # A coprocess runs asynchronously; give it time to finish before bash exits.
    subprocess.run(
        ["bash", "-c", script + "\nwait; sleep 0.1"],
        cwd=home / "work",
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        timeout=20,
        check=False,
    )
    deadline = time.monotonic() + 5
    while not (home / "marker").exists() and time.monotonic() < deadline:
        time.sleep(0.05)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
@pytest.mark.parametrize(
    "template", [t for _, t in KEEPS_DIRECTORY], ids=[i for i, _ in KEEPS_DIRECTORY]
)
def test_bash_keeps_the_directory(tmp_path: Path, template: str) -> None:
    """S1 shapes are real: bash's ``{R}`` still runs in ``~`` (a marker, never a delete)."""
    home = tmp_path / "home"
    (home / "work" / "x").mkdir(parents=True)
    script = template.replace("{R}", "touch marker").replace("cd /tmp", "cd ~/work/x")
    _run_marker_script(home, script)
    assert (home / "marker").exists()
    assert not (home / "work" / "x" / "marker").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
@pytest.mark.parametrize("template", [t for _, t in DANGEROUS], ids=[i for i, _ in DANGEROUS])
def test_bash_really_runs_the_shape(tmp_path: Path, template: str) -> None:
    """The shapes are real: bash runs the hidden command (a marker, never a delete)."""
    home = tmp_path / "home"
    (home / "work").mkdir(parents=True)
    script = template.replace("{D}", "touch ~/marker").replace("{R}", "touch marker")
    _run_marker_script(home, script)
    assert (home / "marker").exists()
    assert not (home / "work" / "marker").exists()
