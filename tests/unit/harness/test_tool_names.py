"""Unit tests for :mod:`local_operator.harness.tool_names`.

The pure matcher is the whole ballgame for dispatch hints; the table here
pins the cases the architect specified, including the longest-prefix tie
and the exact-name negative.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from local_operator.harness.tool_names import near_miss_tool

CANDIDATES = ["bash", "read", "write", "grep"]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("bashLecture", "bash"),
        ("bashLectureLecture", "bash"),
        ("bashLectureLectureLecture", "bash"),
        ("bash-x", "bash"),
        ("bashFile", "bash"),
        ("readFile", "read"),
        ("writeFile", "write"),
        ("grepTool", "grep"),
    ],
)
def test_near_miss_matches_garbled_names(name: str, expected: str) -> None:
    assert near_miss_tool(name, CANDIDATES) == expected


@pytest.mark.parametrize(
    "name",
    [
        "bash",
        "read",
        "write",
        "grep",
        "bash_file",
        "read_file",
        "bash2",
        "mcp__linear_create_issue",
        "mcp__bashLecture",
        "ba",
        "x",
        "unknown_tool",
        "ghost",
        "",
    ],
)
def test_near_miss_rejects_exact_and_non_garbled(name: str) -> None:
    assert near_miss_tool(name, CANDIDATES) is None


def test_near_miss_longest_prefix_wins() -> None:
    candidates = ["bash", "bash_file", "read"]
    assert near_miss_tool("bash_fileLecture", candidates) == "bash_file"


def test_near_miss_rejects_remainder_starting_with_lowercase_or_digit() -> None:
    candidates = ["bash", "bash_file"]
    assert near_miss_tool("bash_file2", candidates) is None
    assert near_miss_tool("bash_filex", candidates) is None


def test_near_miss_ignores_short_and_mcp_candidates() -> None:
    candidates = ["ab", "mcp__linear", "bash"]
    assert near_miss_tool("abLecture", candidates) is None
    assert near_miss_tool("mcp__linearLecture", candidates) is None


def test_near_miss_filters_candidate_names_by_pattern() -> None:
    candidates = ["Bash", "bash-tool", "bash"]
    assert near_miss_tool("bashLecture", candidates) == "bash"
    assert near_miss_tool("BashLecture", candidates) is None


def test_candidate_pattern_matches_spec() -> None:
    pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    assert pattern.match("bash")
    assert pattern.match("read_file")
    assert not pattern.match("Bash")
    assert not pattern.match("bash-x")
    assert not pattern.match("_bash")


def _reference_near_miss_tool(name, tools):  # type: ignore[no-untyped-def]
    """The original candidate scan, kept verbatim as a parity oracle.

    ``near_miss_tool`` now walks the name's prefixes against a candidate SET
    built once, instead of rebuilding/filtering the tool list and scanning all
    candidates for every call. This copy makes the two answer identically over
    the cases below, including the exact-match-wins rule.
    """
    if not isinstance(name, str) or not name:
        return None
    candidates = []
    for tool in tools:
        tool_name = tool if isinstance(tool, str) else getattr(tool, "name", None)
        if not isinstance(tool_name, str):
            continue
        if len(tool_name) < 3 or tool_name.startswith("mcp__"):
            continue
        if not re.match(r"^[a-z][a-z0-9_]*$", tool_name):
            continue
        candidates.append(tool_name)
    best = None
    for candidate in candidates:
        if name == candidate:
            return None
        if name.startswith(candidate):
            remainder = name[len(candidate) :]
            if remainder and not re.match(r"^[a-z0-9_]", remainder):
                if best is None or len(candidate) > len(best):
                    best = candidate
    return best


def test_the_prefix_walk_agrees_with_the_original_candidate_scan() -> None:
    candidate_sets = [
        ["bash", "read", "write", "grep"],
        ["bash", "bash_file", "read"],
        ["bash", "bash_file"],
        ["Bash", "bash-tool", "bash", "mcp__linear", "ab", "bash_x"],
        ["bash", "bash_x", "bash_x_file"],
        ["tool_0", "tool_1", "tool_1_more", "tool_1x"],
    ]
    names = [
        "",
        "b",
        "ba",
        "bash",
        "bashLecture",
        "bashLectureLecture",
        "bash-x",
        "bash_file",
        "bash_file2",
        "bash_fileLecture",
        "bash_filex",
        "bash_x",
        "bash_xLecture",
        "bash_x_file",
        "bash_x_fileZ",
        "mcp__linearLecture",
        "mcp__bashLecture",
        "BashLecture",
        "readFile",
        "writeFile",
        "grepTool",
        "tool_0",
        "tool_0x",
        "tool_1_more",
        "tool_1_moreZ",
        "tool_1xY",
        "tool_10",
        "unknown_tool",
        "ghost",
        "bash" + "x" * 5_000,
        "bash" + "\u00e9" * 3,
    ]
    for candidates in candidate_sets:
        for name in names:
            assert near_miss_tool(name, candidates) == _reference_near_miss_tool(
                name, candidates
            ), (name, candidates)
    # Non-string names are not near-misses, as before.
    bad_names: list[Any] = [None, 123, []]
    for bad in bad_names:
        assert near_miss_tool(bad, ["bash"]) is None


def test_an_exact_candidate_wins_over_a_shorter_prefix_match() -> None:
    """``bash_x`` is a tool, not ``bash`` + a garble, even though both are candidates."""
    assert near_miss_tool("bash_x", ["bash", "bash_x"]) is None
    assert near_miss_tool("bash_xLecture", ["bash", "bash_x"]) == "bash_x"
