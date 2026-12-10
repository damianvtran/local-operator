"""Exact-byte table rendering, including literal values that cannot go via float."""

from __future__ import annotations

import json

import pytest

from local_operator.tools.result_normalize import (
    normalize_tool_text,
    render_result_text,
)


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_template_round_trip(keyed: bool, window: bool) -> None:
    # Include cases where float re-emission would lose digits or change spelling.
    template = '{ "pep_number" : %s, "source_url" : %s, "exact_values" : %s }'
    records = []
    for i in range(13):
        fields = (
            str(i),
            f'"https://example.org/{i}/"',
            '[false,null,1.200e+34,0.12345678901234567890123456789,"é"]',
        )
        records.append((f'"id-{i}": ' if keyed else "") + template % fields)
    boundary = (
        "},\n" if window else "{\n" if keyed else "[\n",
        (',\n"id-' if keyed else ',\n{ "pep') if window else "\n}" if keyed else "\n]",
    )
    source = boundary[0] + ",\n".join(records) + boundary[1]
    page = {
        "url": "https://example.org/data.json",
        "offset": 17,
        "total_chars": len(source) + 55,
        "content": source,
    }
    text = json.dumps(page) if window else source
    result = normalize_tool_text(text, text_rendering=True)
    assert normalize_tool_text(result, text_rendering=True) == result
    table = result.split("\n\n", 1)[1] if window else result
    assert len(table.encode()) < len(source.encode()) and len(table) < len(source)
    assert _expand(table) == source


def _expand(table: str) -> str:
    """Independent inverse: the displayed bytes alone describe both cuts and all slots."""
    prefix, inner = table.split(
        "JSON records (first object defines columns; following arrays are rows):\n"
    )
    inner, window, suffix = inner.partition("\nEnd JSON records.\n")
    decoder = json.JSONDecoder()

    def skip(pos: int) -> int:
        while pos < len(inner) and inner[pos] in " \r\n\t":
            pos += 1
        return pos

    pos = skip(0)
    keyed = inner[pos] == ('"' if window else "{")
    if not window:
        pos = skip(pos + 1)
    skeleton: list[str] = []
    pieces = [prefix]
    literal = 0
    while pos < len(inner) and inner[pos] not in "}]":
        if keyed:
            _, pos = decoder.raw_decode(inner, pos)
            pos = skip(skip(pos) + 1)
        if not skeleton:
            assert inner[pos] == "{"
            start = pos
            pos = skip(pos + 1)
            while True:
                _, pos = decoder.raw_decode(inner, pos)
                pos = skip(skip(pos) + 1)
                skeleton.append(inner[start:pos])
                _, start = decoder.raw_decode(inner, pos)
                pos = skip(start)
                if inner[pos] == "}":
                    pos += 1
                    skeleton.append(inner[start:pos])
                    break
                pos = skip(pos + 1)
        else:
            assert inner[pos] == "["
            pieces.append(inner[literal:pos])
            pos += 1
            for part in skeleton[:-1]:
                pieces.append(part)
                _, end = decoder.raw_decode(inner, pos)
                pieces.append(inner[pos:end])
                pos = end + 1
            pieces.append(skeleton[-1])
            literal = pos
        pos = skip(pos)
        if pos < len(inner) and inner[pos] == ",":
            pos = skip(pos + 1)
    return "".join([*pieces, inner[literal:], suffix])


@pytest.mark.parametrize(
    "row", [r'{"a":1,"\u0061":2}', '{"key":{"x":0,"x":1}}', '{"key":NaN}', '{"a":1}, {"b":2}']
)
def test_ambiguous_or_nonuniform_declines(row: str) -> None:
    text = "[" + ",".join([row] * 80) + "]"
    assert render_result_text(text) == text


def test_non_tables_and_marker_collisions_are_literal() -> None:
    rows = json.dumps([{"lengthy_column_name": i} for i in range(20)])
    for text in (
        f"```json\n{rows}\n```",
        "let data = " + rows + ";",
        "Prose.\n" + rows,
        '{"lengthy_column_name": 4}',
        "{" + ",".join(['"id": {"column":1}'] * 30) + "}",
    ):
        assert render_result_text(text) == text


def test_opaque_boundaries_and_large_inputs_are_not_searched_for_rows() -> None:
    rows = ",".join(f'{{"lengthy_column_name":{i}}}' for i in range(50))
    for source in (
        "prose}," + rows + ',{"foo',
        "}," + rows + ",code()",
        "}," + rows + ',{"lengthy',
    ):
        page = {
            "content": source,
            "url": "https://example.org/slice.json",
            "offset": 100,
            "total_chars": 99999,
        }
        result = render_result_text(json.dumps(page)).split("\n\n", 1)[1]
        if source.startswith("},") and source.endswith('{"lengthy'):
            assert result != source and _expand(result) == source
        else:
            assert result == source
    huge = "[" + ",".join([rows] * 100) + "]"
    assert render_result_text(huge) == huge


@pytest.mark.parametrize("indent", ["    ", "\t", " \t", "  \t", "   \t"])
@pytest.mark.parametrize("keyed", [True, False])
def test_blank_lines_before_indented_json_are_literal(indent: str, keyed: bool) -> None:
    rows = [{"lengthy_column_name": i} for i in range(30)]
    data = {str(i): row for i, row in enumerate(rows)} if keyed else rows
    source = json.dumps(data, indent=2)
    assert render_result_text(source) != source  # otherwise preservation tests nothing
    text = "\n \t\n" + indent + source.replace("\n", "\n" + indent)
    assert render_result_text(text) == text


def test_clean_terminal_output_strips_ansi_and_collapses_cr_progress_bars() -> None:
    from local_operator.tools.result_normalize import clean_terminal_output

    plain = "line 1\nline 2\tindented\n"
    assert clean_terminal_output(plain) == plain

    # Ordinary CRLF line endings stay byte-identical.
    crlf = "row 1\r\nrow 2\r\n"
    assert clean_terminal_output(crlf) == crlf

    # ANSI CSI/OSC/8-bit C1 sequences and CR progress overwrites collapse cleanly.
    noisy = (
        "\x1b]0;Build Title\x07"
        "\x1b[32mDownloading\x1b[0m\n"
        "  10% |###       |\r  55% |#####     |\r 100% |##########|\n"
        "\x9b31mERROR\x9b0m: done\r\n"
        "spinner |\rspinner /\rspinner -\rready!\r"
    )
    cleaned = clean_terminal_output(noisy)
    assert cleaned == "Downloading\n 100% |##########|\nERROR: done\r\nready!"
    # Strictly idempotent.
    assert clean_terminal_output(cleaned) == cleaned


def test_clean_terminal_output_preserves_lines_after_unterminated_osc_or_c1() -> None:
    """Truncated OSC/DCS/APC sequences or stray C1 bytes must never swallow later lines."""
    from local_operator.tools.result_normalize import clean_terminal_output

    truncated_osc = (
        "ok line 1\n"
        "\x1b]8;;https://example.com/path truncated\n"
        "ERROR: build failed on line 42\n"
    )
    cleaned_osc = clean_terminal_output(truncated_osc)
    assert "ok line 1\n" in cleaned_osc
    assert "ERROR: build failed on line 42\n" in cleaned_osc
    assert "\x1b" not in cleaned_osc

    stray_c1 = "ok line 1\n\x9dstray c1 byte\nERROR: must survive\n"
    cleaned_c1 = clean_terminal_output(stray_c1)
    assert "ok line 1\n" in cleaned_c1
    assert "ERROR: must survive\n" in cleaned_c1

    # Linear-time safety on pathological unclosed ESC] and C1 runs (no backtracking ReDoS).
    import time

    t0 = time.perf_counter()
    assert clean_terminal_output("\x1b]" * 50_000) == ""
    assert clean_terminal_output("\x9d" * 50_000) == "\x9d" * 50_000
    assert (time.perf_counter() - t0) < 1.0


@pytest.mark.asyncio
async def test_execute_bash_cleans_terminal_noise_after_credential_redaction(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness.types import ToolContext
    from local_operator.tools.builtin import execute_bash
    from local_operator.variables import VariableStore

    secret = "sk-ant-bash-ansi-canary-9876543210"
    monkeypatch.setenv("TEST_BASH_ANSI_SECRET", secret)
    store = VariableStore(cwd=str(tmp_path))
    store.register_redaction(secret)
    ctx = ToolContext(cwd=str(tmp_path), session_id="ansi-clean-test", variables=store)
    # Secret appears inside an ANSI-colored progress bar; redaction must run BEFORE
    # ANSI/CR stripping so neither the raw secret nor ANSI noise leaks into output.
    cmd = (
        'python3 -c \'import os, sys; s=os.environ["TEST_BASH_ANSI_SECRET"]; '
        'sys.stdout.write("\\x1b[32m10%\\r\\x1b[32m100% done " + s + "\\x1b[0m\\n")\''
    )
    res = await execute_bash("tc-ansi", {"command": cmd}, None, None, ctx)
    assert "\x1b" not in res.text
    assert "10%" not in res.text
    assert "100% done" in res.text
    assert secret not in res.text


@pytest.mark.asyncio
async def test_execute_bash_re_redacts_ansi_adjacent_and_ansi_split_credentials(
    tmp_path,
) -> None:
    """Regression for PR #4998 MAJOR-2: ANSI-adjacent or ANSI-split shape credentials
    must be redacted after terminal cleaning in both inline output and spill files."""
    from local_operator.harness.types import ToolContext
    from local_operator.tools.builtin import execute_bash
    from local_operator.tools.spill import get_store
    from local_operator.variables import VariableStore

    store = VariableStore(cwd=str(tmp_path))
    ctx = ToolContext(cwd=str(tmp_path), session_id="ansi-split-redact-test", variables=store)
    ghp_tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    akia_tok = "AKIA" + "IOSFODNN7EXAMPLE"
    # Construct ANSI-adjacent (`\x1b[32mghp_...`) and ANSI-split (`grep --color=always` style)
    # tokens, plus enough filler to also exercise the oversized spill-file path.
    cmd = (
        "python3 -c '"
        "import sys; "
        'a = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"; '
        'b = "AKIA" + "IOSFODNN7EXAMPLE"; '
        'sys.stdout.write("\\x1b[32m" + a + "\\x1b[0m\\n"); '
        'sys.stdout.write(a[:4] + "\\x1b[31m" + a[4:12] + "\\x1b[0m" + a[12:] + "\\n"); '
        'sys.stdout.write("\\x1b[33m" + b + "\\x1b[0m\\n"); '
        'sys.stdout.write("".join(f"line-{i:04d}-" + "x" * 90 + "\\n" for i in range(120)))'
        "'"
    )
    res = await execute_bash("tc-ansi-split", {"command": cmd}, None, None, ctx)
    assert "\x1b" not in res.text
    assert ghp_tok not in res.text
    assert akia_tok not in res.text
    # Read back the actual oversized spill handle and verify no credential leaked to disk.
    spill = (res.details or {}).get("spill")
    assert isinstance(spill, dict) and isinstance(spill.get("handle"), str)
    spill_result = get_store().read_lines(spill["handle"], 1, 20)
    assert spill_result is not None
    spill_lines, _ = spill_result
    spill_text = "\n".join(spill_lines)
    assert ghp_tok not in spill_text
    assert akia_tok not in spill_text


def test_clean_terminal_output_collapses_repeated_runs_idempotently() -> None:
    """Runs of 4+ consecutive identical non-empty lines collapse cleanly and
    idempotently while 1-3 repeats and blank lines stay byte-identical."""
    from local_operator.tools.result_normalize import clean_terminal_output

    three_repeats = "warn: same\nwarn: same\nwarn: same\ndone"
    assert clean_terminal_output(three_repeats) == three_repeats

    blanks = "a\n\n\n\n\nb"
    assert clean_terminal_output(blanks) == blanks

    noisy = "start\n" + ("GTK-WARNING: noisy\n" * 6) + "end"
    cleaned = clean_terminal_output(noisy)
    assert cleaned == "start\nGTK-WARNING: noisy\n[... 5 repeated lines omitted ...]\nend"
    # Strictly idempotent.
    assert clean_terminal_output(cleaned) == cleaned
