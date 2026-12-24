"""Windows stdout/stderr UTF-8 reconfiguration (#5781)."""

from __future__ import annotations

import io
import sys
from typing import Any

import pytest

from local_operator import stdio_encoding


@pytest.fixture(autouse=True)
def _clean_pythonioencoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that expect reconfiguration must not inherit an explicit override."""
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)


class _RecordingStream:
    def __init__(self, *, error: BaseException | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._error = error

    def reconfigure(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error


class _NoReconfigure:
    pass


class _NonCallableReconfigure:
    reconfigure = "not callable"


def test_reconfigures_both_streams_to_utf8_with_replace_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, err = _RecordingStream(), _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    expected = [{"encoding": "utf-8", "errors": "replace"}]
    assert out.calls == expected
    assert err.calls == expected


def test_a_real_cp1252_stream_stops_raising_on_an_arrow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reported failure and the fix on a real text stream, not only a double.

    A cp1252 TextIOWrapper is what Windows builds around stdout; printing U+2192
    raises UnicodeEncodeError before the call and writes UTF-8 bytes after it.
    """
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    with pytest.raises(UnicodeEncodeError):
        out.write("\u2192")
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", _RecordingStream())

    stdio_encoding.ensure_utf8_stdio()
    out.write("\u2192")
    out.flush()

    assert raw.getvalue() == "\u2192".encode("utf-8")


@pytest.mark.parametrize("override", ["cp1252", "utf-8", "cp1252:replace"])
def test_explicit_pythonioencoding_override_is_respected(
    monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    """An explicit PYTHONIOENCODING decides the encoding and is never overridden.

    A test/user forcing cp1252 (the ASCII-border fallback test) relies on the
    streams staying cp1252, so reconfigure must not run when the variable is set.
    """
    out, err = _RecordingStream(), _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setenv("PYTHONIOENCODING", override)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    assert out.calls == []
    assert err.calls == []


def test_empty_pythonioencoding_does_not_disable_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, err = _RecordingStream(), _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setenv("PYTHONIOENCODING", "")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    assert out.calls == [{"encoding": "utf-8", "errors": "replace"}]
    assert err.calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_is_a_noop_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    out, err = _RecordingStream(), _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "posix")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    assert out.calls == []
    assert err.calls == []


@pytest.mark.parametrize("error", [OSError("closed"), ValueError("detached")])
def test_reconfigure_errors_are_ignored_and_the_other_stream_still_runs(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    out = _RecordingStream(error=error)
    err = _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    assert len(out.calls) == 1
    assert err.calls == [{"encoding": "utf-8", "errors": "replace"}]


@pytest.mark.parametrize("bad_stdout", [_NoReconfigure(), _NonCallableReconfigure()])
def test_streams_without_a_callable_reconfigure_are_skipped(
    monkeypatch: pytest.MonkeyPatch, bad_stdout: object
) -> None:
    err = _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setattr(sys, "stdout", bad_stdout)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    # The stream with no callable reconfigure is skipped (no AttributeError or
    # TypeError escapes) and the other one is still reconfigured.
    assert err.calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_absent_stream_object_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    err = _RecordingStream()
    monkeypatch.setattr(stdio_encoding.os, "name", "nt")
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", err)

    stdio_encoding.ensure_utf8_stdio()

    assert err.calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_exec_worker_main_reconfigures_stdio_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import exec_worker

    order: list[str] = []

    class _Parser:
        def parse_args(self) -> Any:
            order.append("parse")
            raise RuntimeError("stop after parse")

    monkeypatch.setattr(exec_worker, "ensure_utf8_stdio", lambda: order.append("stdio"))
    monkeypatch.setattr(exec_worker, "build_parser", _Parser)

    with pytest.raises(RuntimeError, match="stop after parse"):
        exec_worker.main()

    assert order == ["stdio", "parse"]


def test_cli_main_reconfigures_stdio_before_naming_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import cli

    order: list[str] = []

    class _Stop(Exception):
        pass

    def stop() -> None:
        order.append("stdio")
        raise _Stop

    monkeypatch.setattr(cli, "ensure_utf8_stdio", stop)
    monkeypatch.setattr(cli.procname, "set_process_name", lambda: order.append("procname"))

    with pytest.raises(_Stop):
        cli.main()

    assert order == ["stdio"]
