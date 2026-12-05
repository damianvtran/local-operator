"""Case argv proof boundaries and target provenance, without shell dispatch."""

from __future__ import annotations

import pytest

from local_operator.guardrails import resolve as resolver
from local_operator.tools.search_guard import Lexed

_CASE = [
    ("case chosen in", False, "\n"),
    ("chosen) : sample", False, ";;"),
    ("other) : unselected", False, ";;"),
    ("esac", False, ";"),
]
_UNKNOWN_CASE = [("case $SELECTOR in", False, "\n"), ("esac", False, "")]


def _operand_tokens(kind: str, text: str):
    program, operand = resolver._RawWord(), resolver._RawWord()
    program.add("bare", "rm")
    operand.add(kind, text)
    return [program, operand], []


@pytest.mark.parametrize(
    ("suffix", "complete"),
    [
        pytest.param([], True, id="known-literal-case"),
        pytest.param(_UNKNOWN_CASE, False, id="independent-unknown-case"),
        pytest.param(
            [
                ("case outer in other)", False, "\n"),
                _UNKNOWN_CASE[0],
                ("esac", False, ";;"),
                ("esac", False, ""),
            ],
            False,
            id="nested-unknown-in-later-case",
        ),
        pytest.param(
            [(": status", False, "&&"), (": next", False, "")],
            False,
            id="independent-status-list",
        ),
    ],
)
def test_case_proof_keeps_completed_serial_prefix(monkeypatch, suffix, complete):
    pieces = [*_CASE, *suffix]
    lexed = Lexed(
        segments=pieces,
        bodies=[[] for _ in pieces],
        open=False,
        nested_bodies=[[] for _ in pieces],
    )
    monkeypatch.setattr(resolver, "lex", lambda *_args, **_kwargs: lexed)
    scan = resolver.scan

    def fixture_scan(text, **kwargs):
        if text == ": sample":
            return _operand_tokens("pbare", "$UNBOUND")
        return scan(text, **kwargs)

    monkeypatch.setattr(resolver, "scan", fixture_scan)
    walker = resolver._Walker({}, "/fixture/work", "/fixture/home", case_argv=True)
    observed = []
    segment = walker._segment

    def observe(text, *args, **kwargs):
        observed.append((text, walker.case_argv_selected))
        segment(text, *args, **kwargs)

    monkeypatch.setattr(walker, "_segment", observe)
    walker.walk("case fixture", 0)
    assert observed == [(": sample", True)]
    assert walker.result.vanished_delete_operands
    assert not walker.result.targets
    assert walker.case_argv_selected is (True if complete else None)


@pytest.mark.parametrize(
    ("pieces", "raw_syntax", "lexer_complete"),
    [
        pytest.param(
            [_CASE[0], ("chosen) : sample", False, ";"), _UNKNOWN_CASE[0]],
            "case fixture",
            True,
            id="open-case",
        ),
        pytest.param(
            [("if :", False, ";"), ("then", False, "\n"), *_CASE, *_UNKNOWN_CASE],
            "case fixture",
            True,
            id="open-enclosing-compound",
        ),
        pytest.param(
            [*_CASE[:-1], ("esac", False, "|"), (": sink", True, "")],
            "case fixture",
            True,
            id="not-a-separate-pipeline",
        ),
        pytest.param([*_CASE, *_UNKNOWN_CASE], ";&", True, id="lossy-operator"),
        pytest.param([*_CASE, *_UNKNOWN_CASE], "case fixture", False, id="incomplete-lex"),
    ],
)
def test_case_proof_never_uses_unproved_prefix(pieces, raw_syntax, lexer_complete):
    owned = [[] for _ in pieces]
    assert resolver._literal_case_pieces(raw_syntax, pieces, owned, complete=lexer_complete) == (
        [],
        [],
        False,
    )


@pytest.mark.parametrize(
    ("selection", "linked", "supplemental"),
    [
        pytest.param(True, False, True, id="concrete-selected-target"),
        pytest.param(True, True, False, id="literal-spelling-made-opaque"),
        pytest.param(False, False, False, id="ordinary-rank-is-not-supplemental"),
        pytest.param(None, False, False, id="unknown-argv-bindings"),
    ],
)
def test_only_concrete_selected_case_targets_are_supplemental(
    monkeypatch, selection, linked, supplemental
):
    path = "/fixture/work/item"
    monkeypatch.setattr(resolver, "scan", lambda _text: _operand_tokens("sq", path))

    walker = resolver._Walker({}, "/fixture/work", "/fixture/home", case_argv=True)
    walker.case_argv_selected = selection
    if linked:
        # Model earlier link tracking directly; no filesystem link is created.
        walker.linked.add(path)
    walker._segment("synthetic invocation", 0)

    (recorded,) = walker.result.targets
    assert recorded.raw_path == path
    assert not recorded.unpinned
    assert recorded.opaque is linked
    assert walker.case_argv_targets == ([recorded] if supplemental else [])
