#!/usr/bin/env python3
"""Strip ``#`` comments from every module and ``/* */`` comments from every Textual
stylesheet of a built pure wheel, in place, verified, and drop the phone UI's web build
inputs when the wheel already carries the built bundle.

WHY THIS EXISTS. PyPI caps a project's storage (10 GB then; 30 GiB since 2026-11-04,
pypi/support#12882), and local-operator ships several
releases a day. Measured on the published 0.90.17, one release cost ~59 MB: the pure
wheel 19.98 MB, the ``macosx_11_0_universal2`` wheel 20.14 MB and the sdist 18.85 MB.
The cap was reached and v0.90.18/v0.90.19 failed with ``400 Project size too large``.
``.py`` files were 16.9 of the wheel's 19.7 MB, and this codebase's convention is long
WHY comments — valuable in the repository, dead weight in ``site-packages``. Stripping
them takes the wheel to ~14.7 MB; the sdist moved off PyPI to the GitHub Release (see
``publish.yml``), so a release drops from ~59 MB to ~29 MB.

WHAT IS KEPT, AND WHY:

* **every line, including its newline.** A comment-only line becomes an empty line,
  never a deleted one, so every traceback line number, ``inspect`` lookup and
  ``linecache`` read in an installed module still points at the same line as the
  repository's source. That is the property that keeps a user's traceback debuggable
  against the tagged commit.
* **code before an inline comment**, minus the whitespace that separated them.
* **docstrings**: they are not comments, they are runtime values (``__doc__``, ``help``,
  argparse/Typer help text), so they are never touched — ``tokenize`` sees them as
  ``STRING`` tokens.
* **the shebang** (line 1, ``#!``) and **PEP 263 coding lines** (lines 1-2): both are
  read by something other than the compiler's comment-skipping path.
* **pragma comments** — ``# type:``, ``# noqa``, ``# pragma``, ``# pyright:``,
  ``# fmt:`` — because a type checker or linter run against the INSTALLED package
  (a downstream project, an auditor) reads them, and they are a few bytes each.

THE SAFETY NET, and why it fails closed. Each rewritten module is checked against its
original: ``ast.dump(..., include_attributes=True)`` must be identical (so every node,
and every node's line AND column, is unchanged — the code is the same code at the same
positions) and the ``\\n`` count must be equal. A file that ``tokenize`` or
``ast.parse`` rejects, or that fails either comparison, aborts the whole run with a
non-zero exit naming the file and leaves the wheel untouched: a half-slimmed or
unverified wheel must never reach PyPI, where an upload is irreversible.

THE WHEEL STAYS A VALID WHEEL. Non-``.py`` members keep their bytes, except the i18n
message catalogues and the ``.tcss`` stylesheets below; every entry keeps its
``date_time`` and ``external_attr`` (an executable bit lost here is a helper that
cannot run); ``.dist-info/RECORD`` is rebuilt from the bytes actually written, exactly
as ``packaging/macos/make_macos_wheel.py`` does, so its sha256/size rows agree with the
contents and RECORD's own row stays empty. The new wheel is written to a temporary file
in the same directory and moved over the original, so an interrupted run leaves the
original wheel, never a truncated one.

THE PHONE UI'S BUILD INPUTS ARE DROPPED WHEN THE BUILT BUNDLE IS PRESENT. A release
wheel carries ``local_operator/mobile/web/dist/`` (``publish.yml`` builds it before
``python -m build`` and fails a wheel without ``dist/index.html``), and that ``dist/`` is
the only part of ``mobile/web/`` the daemon serves (``mobile/daemon.py``). The rest of
``mobile/web/`` — ``src/**``, the generated i18n ``.gen.ts``, ``pnpm-lock.yaml``,
``scripts/``, ``public/``, the vite/tsconfig/package manifests — is ~1.0 MB compressed
(measured on 0.106.2, 2026-11-16) of inputs only ``mobile/install.py`` reads, and only
to REBUILD a missing or rejected ``dist/``. Against the per-release budget that PyPI's
project cap forces (``scripts/check_dist_size.py``) that is dead weight, so it goes:

* only when ``dist/index.html`` AND at least one ``dist/assets/`` file are in the wheel.
  An index with no assets is a broken build; stripping the sources then would leave an
  install with a UI it cannot serve and nothing to rebuild it from, so the run refuses
  (:class:`SlimError`) instead.
* a wheel WITHOUT ``dist/`` (a source-built wheel, a CI shape that skipped the bundle)
  keeps its sources untouched, so ``lop mobile install`` can still build the bundle on
  a host with Node — that repair path is unchanged.
* ``local_operator/mobile/static/`` is not under ``web/`` and is never touched.
* an installed wheel without sources reads as "built" in ``install._bundle_state``, and
  ``install._verify_bundle`` skips when ``scripts/check-bundle.mjs`` is absent, so a
  shipped ``dist/`` is never discarded with nothing to rebuild it from.

THE I18N MESSAGE CATALOGUES ARE MINIFIED LOSSLESSLY. ``local_operator/i18n/catalogues/**.json``
is committed pretty-printed (indent 2) so a reviewer reads a readable diff, and is read
back with ``json.loads`` (``i18n/catalogues.py``), which never looks at whitespace.
Measured on the 0.130.24 wheel, its 1,904 catalogue files are therefore dead
indentation: minifying them saves ~19 KB compressed, enough to keep the PR CI budget at
23.39 MiB without a product change. ``ensure_ascii=False`` keeps the non-ASCII messages
(Urdu, Chinese, ...) as UTF-8 rather than ``\\uXXXX`` escapes that would make the files
LARGER, and ``json.loads``/``json.dumps`` preserve key order. Each rewritten file is
verified (the parsed value before and after must be equal, and a duplicate key —
which ``json.loads`` would silently collapse — aborts) or the run raises
:class:`SlimError` with the wheel untouched. No other ``.json`` is touched.

THE TUI STYLESHEET'S CSS COMMENTS ARE STRIPPED. ``local_operator/tui/local_operator.tcss``
is ~179 KB uncompressed and ~150 KB of that is ``/* ... */`` CSS comments, which
Textual's CSS tokenizer skips (``textual.css.tokenize``: it jumps from ``/*`` to the
first ``*/``), so they change no rule — yet they still cost ~50 KB of the compressed
wheel. Every ``.tcss`` entry is rewritten with each ``/* ... */`` replaced by as many
``\n`` as the comment contained: the stylesheet keeps its line count and the text left
on a comment's line only moves left, so a Textual parse error still names the same
line of the repository source. A ``.tcss`` with an unbalanced ``/*`` or ``*/`` fails
the run (:class:`SlimError`) with the wheel untouched, rather than risk dropping live
CSS as if it were a comment.

IDEMPOTENT: a second run finds only kept comments, already-minified catalogues,
comment-free stylesheets and rewrites identical bytes, and finds no web inputs left to
drop.

Usage::

    slim_wheel.py dist/local_operator-<v>-py3-none-any.whl

Prints the wheel's size before and after.
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import pickle
import re
import sys
import tempfile
import tokenize
import zipfile
from pathlib import Path
from typing import Any

# Spend build CPU, not the fixed PyPI storage budget: level 9 changes only ZIP
# framing, never runtime bytes/docstrings. Pass it on each ZipInfo write as well;
# those entries do not inherit ZipFile's default compression level.
_COMPRESSION_LEVEL = 9

#: Comments a tool other than the compiler reads from installed code. Matched against
#: the comment token's text, so ``#noqa`` and ``#  type: ignore`` both count.
_PRAGMA = re.compile(r"#\s*(type:|noqa|pragma|pyright:|fmt:)")

#: PEP 263's own regular expression, applied only on lines 1-2 as the PEP specifies.
_CODING = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")


#: The phone UI's web tree inside the wheel, and the built bundle the daemon serves.
_WEB_PREFIX = "local_operator/mobile/web/"
_DIST_PREFIX = _WEB_PREFIX + "dist/"

#: The i18n message catalogues: the only ``.json`` the slimmer rewrites (by minifying).
_CATALOGUE_PREFIX = "local_operator/i18n/catalogues/"

#: Textual stylesheets whose ``/* ... */`` comments the slimmer strips.
_TCSS_SUFFIX = ".tcss"


class SlimError(Exception):
    """A module could not be slimmed AND verified; the wheel must not be rewritten."""


def _kept(text: str, row: int) -> bool:
    if row == 1 and text.startswith("#!"):
        return True
    if row <= 2 and _CODING.match(text):
        return True
    return bool(_PRAGMA.match(text))


def strip_comments(source: str) -> str:
    """``source`` with every non-kept comment removed and every line preserved.

    A comment always runs to the end of its physical line, so removing it is a cut at
    the comment's column; the whitespace before the cut goes too, and the line's own
    ending (``\\n`` or ``\\r\\n``) is re-attached unchanged.
    """
    # Split exactly as tokenize's readline does (on "\n" only), so a token's row indexes
    # the same line; str.splitlines would also break on \f, \x1c or \u2028 and shift
    # every later row.
    lines = io.StringIO(source).readlines()
    cuts: dict[int, int] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and not _kept(token.string, token.start[0]):
            cuts[token.start[0]] = token.start[1]
    for row, col in cuts.items():
        line = lines[row - 1]
        body = line.rstrip("\r\n")
        lines[row - 1] = body[:col].rstrip() + line[len(body) :]
    return "".join(lines)


def slim_module(name: str, data: bytes) -> bytes:
    """The slimmed bytes of one module, verified against the original or raising."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        # `utf-8-sig` round-trips its BOM through decode/encode, so the file's first
        # bytes are preserved along with everything else.
        source = data.decode(encoding)
        out = strip_comments(source).encode(encoding)
        # BOTH SIDES ARE PARSED FROM BYTES, and the "after" side from the exact bytes
        # that get written: the compiler then does its own PEP 263/BOM detection, so a
        # lost or altered coding cookie, or an encode round trip that changed a byte,
        # fails here instead of at import time on a user's machine. Parsing the decoded
        # text would skip that path entirely (str input ignores the cookie).
        before = ast.dump(ast.parse(data, filename=name), include_attributes=True)
        after = ast.dump(ast.parse(out, filename=name), include_attributes=True)
    except (SyntaxError, tokenize.TokenError, UnicodeError, ValueError) as exc:
        raise SlimError(f"{name}: cannot be tokenized/parsed: {exc}") from exc
    if before != after:
        raise SlimError(f"{name}: the stripped module's AST differs from the original")
    # Byte-level count is exact: PEP 263 encodings are ASCII-compatible, so b"\n" is
    # the newline in every encoding tokenize accepts.
    if data.count(b"\n") != out.count(b"\n"):
        raise SlimError(f"{name}: the stripped module's line count differs")
    return out


def strip_tcss_comments(text: str) -> str:
    """``text`` with every ``/* ... */`` comment removed and every line preserved.

    Textual's CSS tokenizer skips from ``/*`` to the first ``*/``, so the text of a
    comment is never read as CSS. Each comment is replaced by one ``\\n`` per newline
    it contained: the stylesheet keeps its line count and whatever shares the
    comment's line only moves left, so a parse error still names the same line.

    Raises :class:`SlimError` when a ``/*`` has no ``*/`` or a ``*/`` has no ``/*``:
    the input is malformed, and guessing where a comment ended could drop live CSS.
    """
    parts: list[str] = []
    pos = 0
    while True:
        opening = text.find("/*", pos)
        stray_close = text.find("*/", pos)
        if stray_close != -1 and (opening == -1 or stray_close < opening):
            raise SlimError("unbalanced '*/' with no opening '/*'")
        if opening == -1:
            parts.append(text[pos:])
            break
        closing = text.find("*/", opening + 2)
        if closing == -1:
            raise SlimError("unbalanced '/*' with no closing '*/'")
        parts.append(text[pos:opening])
        # Same newlines as the comment, nothing else: line numbers are preserved.
        parts.append("\n" * text.count("\n", opening, closing + 2))
        pos = closing + 2
    return "".join(parts)


def is_stylesheet(name: str) -> bool:
    """Whether ``name`` is a Textual stylesheet the slimmer may strip comments from."""
    return name.endswith(_TCSS_SUFFIX)


def slim_tcss(name: str, data: bytes) -> bytes:
    """The comment-stripped bytes of one stylesheet, verified against the original or raising."""
    try:
        text = data.decode("utf-8")
    except UnicodeError as exc:
        raise SlimError(f"{name}: cannot be decoded as UTF-8: {exc}") from exc
    try:
        stripped = strip_tcss_comments(text)
    except SlimError as exc:
        raise SlimError(f"{name}: {exc}") from exc
    out = stripped.encode("utf-8")
    # The replacement above is exact for ASCII newlines; verify rather than assume, as
    # for modules, so a stylesheet whose line count moved can never be written.
    if data.count(b"\n") != out.count(b"\n"):
        raise SlimError(f"{name}: the comment-stripped stylesheet's line count differs")
    return out


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``json.loads`` hook that refuses duplicate keys, which a load would silently collapse.

    Minifying must be lossless: dropping the earlier member of a repeated key would
    change the catalogue's parsed value while producing equal objects on both sides of
    the check below, so a repeated key fails closed instead.
    """
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def is_catalogue(name: str) -> bool:
    """Whether ``name`` is an i18n message catalogue the slimmer may minify."""
    return name.startswith(_CATALOGUE_PREFIX) and name.endswith(".json")


def minify_catalogue(name: str, data: bytes) -> bytes:
    """The minified bytes of one catalogue, verified against the original or raising.

    JSON has no whitespace sensitivity, so dropping the indentation from a pretty-printed
    catalogue changes no value; the parsed object is compared before and after to prove
    it. ``ensure_ascii=False`` keeps non-ASCII messages as UTF-8 instead of ``\\uXXXX``
    escapes (which would grow the file), and both ``json.loads`` and ``json.dumps`` keep
    dict insertion order, so key order is unchanged. ``allow_nan=False`` keeps the output
    strict JSON. The dump is a pure function of the parsed value, so minifying a
    minified catalogue rewrites identical bytes.
    """
    try:
        original = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
        text = json.dumps(original, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        out = text.encode("utf-8")
        after = json.loads(text, object_pairs_hook=_unique_keys)
    except (UnicodeError, ValueError) as exc:
        raise SlimError(f"{name}: cannot be parsed as JSON: {exc}") from exc
    if after != original:
        raise SlimError(f"{name}: the minified catalogue's value differs from the original")
    return out


def web_inputs_to_drop(infos: list[zipfile.ZipInfo]) -> list[zipfile.ZipInfo]:
    """The ``mobile/web/`` build inputs a wheel can shed, or ``[]``; raises if unsafe.

    Empty when the wheel has no built bundle: those sources are then the only way an
    install can produce one (see the module docstring).
    """
    files = [i for i in infos if not i.is_dir()]
    names = {i.filename for i in files}
    if _DIST_PREFIX + "index.html" not in names:
        return []
    if not any(name.startswith(_DIST_PREFIX + "assets/") for name in names):
        # Fail closed: an index.html without its JS/CSS renders nothing, and with the
        # sources gone the install could not rebuild it.
        raise SlimError(
            f"{_DIST_PREFIX}index.html is present but {_DIST_PREFIX}assets/ is empty; "
            "refusing to drop the web sources a broken bundle would need to rebuild"
        )
    return [
        i
        for i in files
        if i.filename.startswith(_WEB_PREFIX) and not i.filename.startswith(_DIST_PREFIX)
    ]


def _record_row(path: str, data: bytes) -> tuple[str, str, str]:
    # Same row shape as packaging/macos/make_macos_wheel.py: urlsafe base64 sha256
    # without padding, then the byte size.
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return path, f"sha256={digest}", str(len(data))


#: Minimum transformable member count before spawning a worker pool; small
#: wheels (including unit-test fixtures) stay strictly in-process.
_PARALLEL_MIN_ITEMS = 32


def _slim_member(task: tuple[str, str, bytes]) -> bytes:
    """Transform one wheel member in a worker process or sequentially."""
    kind, name, data = task
    if kind == "py":
        return slim_module(name, data)
    if kind == "cat":
        return minify_catalogue(name, data)
    if kind == "tcss":
        return slim_tcss(name, data)
    return data


def _transform_members(tasks: list[tuple[str, str, bytes]]) -> list[bytes]:
    """Run member transforms in parallel across CPU cores, preserving order.

    Falls back cleanly to sequential execution for small wheels, single-core
    hosts, ``runpy.run_path`` invocations (not picklable under ``spawn``), or
    restricted multiprocessing environments.
    """
    workers = os.cpu_count() or 1
    if len(tasks) < _PARALLEL_MIN_ITEMS or workers <= 1 or __name__ == "<run_path>":
        return [_slim_member(task) for task in tasks]
    chunksize = max(1, len(tasks) // (workers * 4))
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_slim_member, tasks, chunksize=chunksize))
    except (OSError, RuntimeError, pickle.PicklingError, AttributeError):
        return [_slim_member(task) for task in tasks]


def slim_wheel(wheel: Path) -> tuple[int, int]:
    """Rewrite ``wheel`` in place; return its (before, after) size in bytes.

    Every module is slimmed and verified BEFORE anything is written, so a failure
    raises :class:`SlimError` with the original wheel untouched.
    """
    if not wheel.name.endswith("-py3-none-any.whl"):
        raise SlimError(f"{wheel.name} is not a py3-none-any wheel")
    before = wheel.stat().st_size
    with zipfile.ZipFile(wheel) as src:
        infos = src.infolist()
        record_name = next(
            (i.filename for i in infos if i.filename.endswith(".dist-info/RECORD")), None
        )
        if record_name is None:
            raise SlimError(f"{wheel.name} has no .dist-info/RECORD")
        dropped = {i.filename for i in web_inputs_to_drop(infos)}
        dropped_bytes = sum(i.compress_size for i in infos if i.filename in dropped)
        kept: list[tuple[zipfile.ZipInfo, bytes]] = []
        work_positions: list[int] = []
        work_tasks: list[tuple[str, str, bytes]] = []
        for info in infos:
            if info.filename == record_name or info.is_dir() or info.filename in dropped:
                continue
            data = src.read(info)
            kind = ""
            if info.filename.endswith(".py"):
                kind = "py"
            elif is_catalogue(info.filename):
                kind = "cat"
            elif is_stylesheet(info.filename):
                kind = "tcss"
            if kind:
                work_positions.append(len(kept))
                work_tasks.append((kind, info.filename, data))
            kept.append((info, data))

    if work_tasks:
        transformed = _transform_members(work_tasks)
        for pos, new_data in zip(work_positions, transformed):
            kept[pos] = (kept[pos][0], new_data)
    written = kept

    if dropped:
        print(
            f"{wheel.name}: dropped {len(dropped)} phone web build input(s) "
            f"({dropped_bytes:,} compressed bytes); the built mobile/web/dist/ is kept"
        )
    record = "".join(",".join(_record_row(info.filename, data)) + "\n" for info, data in written)
    record += f"{record_name},,\n"

    fd, tmp_name = tempfile.mkstemp(dir=wheel.parent, prefix=".slim-", suffix=".whl")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
            for info, data in written:
                out = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                out.external_attr = info.external_attr
                out.compress_type = zipfile.ZIP_DEFLATED
                dst.writestr(out, data, compresslevel=_COMPRESSION_LEVEL)
            # RECORD last, as wheel builders write it, with the source entry's metadata.
            source_record = next(i for i in infos if i.filename == record_name)
            out = zipfile.ZipInfo(record_name, date_time=source_record.date_time)
            out.external_attr = source_record.external_attr
            out.compress_type = zipfile.ZIP_DEFLATED
            dst.writestr(out, record, compresslevel=_COMPRESSION_LEVEL)
        # mkstemp creates 0600 and os.replace keeps the temp file's mode, so without
        # this a slimmed wheel would be owner-only (measured: -rw------- after vs
        # -rw-r--r-- before). Keep the source wheel's permission bits.
        os.chmod(tmp, wheel.stat().st_mode & 0o777)
        os.replace(tmp, wheel)
    finally:
        tmp.unlink(missing_ok=True)
    return before, wheel.stat().st_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strip comments from a built py3-none-any wheel's modules and Textual "
            "stylesheets, minify its i18n catalogues losslessly and drop the phone UI's "
            "web build inputs when its built bundle is present, in place, verified"
        )
    )
    parser.add_argument("wheels", nargs="+", type=Path, help="py3-none-any wheel(s)")
    args = parser.parse_args(argv)
    for wheel in args.wheels:
        try:
            before, after = slim_wheel(wheel)
        except SlimError as exc:
            print(f"::error::slim_wheel: {exc}", file=sys.stderr)
            return 1
        saved = before - after
        print(f"{wheel.name}: {before:,} -> {after:,} bytes (-{saved:,}, {saved / before:.1%})")
    return 0


if __name__ == "__main__":  # pragma: no cover — a build tool, exercised by its test
    sys.exit(main())
