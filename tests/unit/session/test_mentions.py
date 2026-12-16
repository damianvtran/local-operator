"""Unit tests for the shared inline session-mention parser (`session://`)."""

from __future__ import annotations

import pytest

from local_operator.session.mentions import (
    SESSION_HREF_RE,
    SESSION_ID_RE,
    is_session_scheme,
    parse_session_href,
)


@pytest.mark.parametrize(
    ("href", "expected"),
    [
        ("session://a", "a"),
        ("session://a1b2c3d4e5f6", "a1b2c3d4e5f6"),
        ("SESSION://a1b2c3d4e5f6", "a1b2c3d4e5f6"),
        ("Session://Build_Fix-2026", "Build_Fix-2026"),
        ("session://0_9-aZ", "0_9-aZ"),
        ("session://" + "a" * 64, "a" * 64),
    ],
)
def test_parse_session_href_accepts_valid_targets(href: str, expected: str) -> None:
    assert parse_session_href(href) == expected
    assert SESSION_ID_RE.fullmatch(expected) is not None
    assert SESSION_HREF_RE.match(href) is not None
    assert is_session_scheme(href) is True


@pytest.mark.parametrize(
    "href",
    [
        "",
        "session://",
        "session://-leading-dash",
        "session://_leading_underscore",
        "session://" + "a" * 65,
        "session://../escape",
        "session://a/b",
        "session://a.b",
        "session://..",
        "session://abc?foo=1",
        "session://abc#frag",
        "session://abc%20def",
        "session://abc def",
        "session://abc\tdef",
        "session://abc\n",
        "session://abc\r",
        "session://abc\x00",
        "session://abc\x1b",
        " session://a1b2c3",
        "session://a1b2c3 ",
        "session:a1b2c3",
        "session:///a1b2c3",
        "session://café",
        "https://example.com",
        "http://session/a1b2c3",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "conversation://a1b2c3",
    ],
)
def test_parse_session_href_rejects_invalid_and_hostile_targets(href: str) -> None:
    assert parse_session_href(href) is None
    assert SESSION_HREF_RE.match(href) is None


@pytest.mark.parametrize(
    ("href", "expected"),
    [
        ("session://a1b2c3", True),
        ("SESSION://../bad", True),
        ("Session:malformed", True),
        ("  session://spaced", True),
        ("https://session.example.com", False),
        ("javascript:session://abc", False),
        ("conversation://abc", False),
        ("", False),
    ],
)
def test_is_session_scheme(href: str, expected: bool) -> None:
    assert is_session_scheme(href) is expected


def test_session_id_re_rejects_trailing_newline() -> None:
    assert SESSION_ID_RE.match("a1b2c3\n") is None
    assert SESSION_ID_RE.fullmatch("a1b2c3\n") is None
    assert SESSION_HREF_RE.match("session://a1b2c3\n") is None
