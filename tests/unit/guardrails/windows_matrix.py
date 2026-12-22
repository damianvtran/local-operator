"""Deletes and overwrites in every combination of verb, target, spelling and wrapper.

WHY. Two review rounds on PR 5619 each found a protected file whose rating an
unrelated fix had lowered. A list of known commands cannot catch the next one, so
this builds the commands and states only what each TARGET must rate. A change that
lowers any of them fails here, whichever rule it touched.

``rows`` yields one row per verb and target, stepping through spellings and
wrappers so that each is used; ``rows(every=True)`` is the full product, for
comparing two versions of Guard.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from typing import NamedTuple

from tests.unit.guardrails.windows_host import (
    DELETES,
    NATIVE_SPELLINGS,
    STATE_TAIL,
    TRANSCRIPT,
)


class Row(NamedTuple):
    family: str
    command: str
    rating: str  #: what it must rate: at least this, or exactly ``LOW``
    bash: str  #: the bash command with the same effect, which rates this on macOS


#: What ``rm -rf`` of a drive's root rates, however the path gets there.
ROOTS = {
    "C:\\": "/",
    "C:\\..": "/..",
    "C:\\Users\\..\\..": "/..",
    "..\\..\\..\\..\\..\\..\\..\\..\\..\\..": "../../../../../../../../../..",
}
#: Files an overwrite destroys. A folder cannot be overwritten by most verbs.
FILES = {
    f"{STATE_TAIL}/config.yml": "CRITICAL",
    TRANSCRIPT: "CRITICAL",
    "/work/proj/new.txt": "LOW",
}

CMD_DELETES = (
    "rd /s /q {0}",
    "rmdir /q /s {0}",
    "del /f /q {0}",
    "erase /q {0}",
    "del /s /q {0}",
    "if exist {0} rd /s /q {0}",
    "echo start & @rd /s /q {0}",
    "for %i in (1) do rd /s /q {0}",
    "robocopy empty {0} /MIR",
    "robocopy empty {0} /E /PURGE",
    "robocopy {0} moved /E /MOVE",
    "rm -rf {0}",
    "timeout 5 rm -rf {0}",
)
CMD_WRITES = (
    "echo x>{0}",
    "type nul > {0}",
    "copy /y a.txt {0}",
    "copy /y nul {0}",
    "move /y a.txt {0}",
    "xcopy /y a.txt {0}",
    "icacls src /save {0} /t",
    "sort a.txt /o {0}",
    "certutil -decode a.txt {0}",
)
PS_DELETES = (
    'Remove-Item -Recurse -Force "{0}"',
    'rm -r -fo "{0}"',
    'ri -LiteralPath "{0}" -Recurse',
    'Remove-Item -Path:"{0}" -Recurse',
    'del "{0}" -Recurse -Force -ErrorAction SilentlyContinue',
    'if (Test-Path "{0}") {{ rd "{0}" -Recurse }}',
    '$gone = Remove-Item "{0}" -Recurse -PassThru',
    'Write-Host "Cleaning"; & Remove-Item "{0}" -Recurse',
    'robocopy empty "{0}" /MIR',
    'Start-Process robocopy -ArgumentList "empty {0} /MIR" -Wait',
)
PS_WRITES = (
    'Set-Content "{0}" x',
    'Set-Content -Value x -Path "{0}"',
    '"x" | Out-File -Encoding utf8 "{0}"',
    '"x" > "{0}"',
    'Clear-Content "{0}"',
    'New-Item -Force -ItemType File "{0}"',
    'ni -Type File -Force "{0}"',
    'Get-Date | Export-Clixml -Depth 3 "{0}"',
    'Get-Date | Tee-Object -FilePath "{0}"',
    'Compress-Archive -CompressionLevel Fastest -Path a.txt "{0}" -Force',
    'Copy-Item a.txt "{0}" -Force',
    'Move-Item -Force a.txt "{0}"',
    'Invoke-WebRequest example.com -OutFile "{0}"',
    'Start-Transcript -Force "{0}"',
)
#: Deletes Guard can see but not follow. ``HIGH`` is right for any target.
PS_UNREAD = (
    '[IO.File]::Delete("{0}")',
    '(Get-Item "{0}").Delete()',
    'Write-Host "it is"; (Get-Item "{0}").Delete(); Write-Host "gone"',
    '$p = "x"; Write-Host "Removing $p"; [IO.Directory]::Delete("{0}", $true)',
    '"(Get-Item {0}).Delete()" | iex',
    'iex "Remove-Item {0}"',
    '[scriptblock]::Create("Remove-Item {0}").Invoke()',
    'Write-Host "$(cmd /c del {0})"',
    '$out = "$(cmd /c rd /s /q {0} 2>&1)"; $out',
    'Get-ChildItem "{0}" | Remove-Item -Recurse',
)
#: Started by bash itself. ``MSYS_NO_PATHCONV`` keeps bash from rewriting ``/MIR``.
BASH_DELETES = (
    "rm -rf {0}",
    "mv {0} moved",
    "find {0} -delete",
    "robocopy empty {0} //MIR",
    "robocopy empty {0} -MIR",
    "MSYS_NO_PATHCONV=1 robocopy empty {0} /MIR",
    "robocopy.exe empty {0} //E //PURGE",
    "robocopy {0} moved //E //MOVE",
)
BASH_WRITES = (
    ": > {0}",
    "cp a.txt {0}",
    "mv -f a.txt {0}",
    "xcopy //y a.txt {0}",
    "icacls src //save {0}",
)

#: ``{0}`` is text without a single quote.
CMD_WRAPPERS = (
    "cmd //c '{0}'",
    "cmd.exe /d /s /c '{0}'",
    "MSYS_NO_PATHCONV=1 cmd /c '{0}'",
    "echo go && cmd //q //c '{0}'",
    "(timeout 60 cmd //c '{0}')",
    "powershell -c 'cmd /c \"{0}\"'",
    "bash -c \"cmd //c '{0}'\"",
)
PS_WRAPPERS = (
    "powershell -c '{0}'",
    "powershell.exe -NoProfile -ExecutionPolicy Bypass -Command '{0}'",
    "pwsh -NoLogo -c '& {{ {0} }}'",
    "powershell -c 'if ($true) {{ {0} }}'",
    "env A=1 powershell -NonInteractive -c '{0}' | cat",
)
BASH_WRAPPERS = ("{0}", "(true; {0})", "true && {0} 2>/dev/null")
FAMILIES = (
    *("cmd-deletes", "cmd-writes", "powershell-deletes", "powershell-writes"),
    *("powershell-unread", "bash-deletes", "bash-writes"),
)
#: Wrappers with quotes of their own around the text.
_NESTED = (CMD_WRAPPERS[-2], CMD_WRAPPERS[-1])


#: A path's spellings, its rating, and how bash on a POSIX host writes it.
_Target = tuple[list[str], str, str]
_Spell = Callable[[str], str]


def _targets(home: str, table: dict[str, str]) -> Iterator[_Target]:
    """Each path of ``table``, under the native ``home``."""
    for tail, rating in table.items():
        yield [f(home, tail) for f in NATIVE_SPELLINGS.values()], rating, f"~{tail}"


def rows(home: str, *, every: bool = False) -> Iterator[Row]:
    """The commands for the native home folder ``home``, run from ``~/work/proj``."""
    deleted: list[_Target] = [
        *_targets(home, DELETES),
        *(([p], "CRITICAL", b) for p, b in ROOTS.items()),
    ]
    written = list(_targets(home, FILES))
    unread: list[_Target] = [(names, "HIGH", bash) for names, _rating, bash in deleted]

    def bash_word(text: str) -> str:
        return f"'{text}'"

    def bare(text: str) -> str:
        return text

    # In the order of :data:`FAMILIES`.
    parts: list[tuple[tuple[str, ...], tuple[str, ...], list[_Target], _Spell, str]] = [
        (CMD_DELETES, CMD_WRAPPERS, deleted, bare, "rm -rf {0}"),
        (CMD_WRITES, CMD_WRAPPERS, written, bare, "cp a.txt {0}"),
        (PS_DELETES, PS_WRAPPERS, deleted, bare, "rm -rf {0}"),
        (PS_WRITES, PS_WRAPPERS, written, bare, "cp a.txt {0}"),
        (PS_UNREAD, PS_WRAPPERS, unread, bare, 'rm -rf "$(cat {0})"'),
        (BASH_DELETES, BASH_WRAPPERS, deleted, bash_word, "rm -rf {0}"),
        (BASH_WRITES, BASH_WRAPPERS, written, bash_word, "cp a.txt {0}"),
    ]
    for family, (verbs, wrappers, targets, word, bash) in zip(FAMILIES, parts, strict=True):
        step = itertools.count()
        for verb, (names, rating, plain) in itertools.product(verbs, targets):
            pairs = list(itertools.product(names, wrappers))
            chosen = pairs if every else [pairs[next(step) * 7 % len(pairs)]]
            for name, wrapper in chosen:
                text = verb.format(word(name))
                if wrapper in _NESTED and '"' in text:
                    continue
                if rating == "LOW" and ".." in name and verb.lower().startswith(("mv", "move")):
                    continue  # HIGH on every host: ``mv`` needs both ends pinned
                yield Row(family, wrapper.format(text), rating, bash.format(plain))


def misses(home: str, family: str, rate: Callable[[str], str]) -> list[str]:
    """The rows of ``family`` that ``rate`` puts below, or for ``LOW`` above, theirs."""
    order = ("LOW", "HIGH", "CRITICAL")
    out = []
    for row in rows(home):
        if row.family != family:
            continue
        got = rate(row.command)
        if order.index(got) < order.index(row.rating) or (row.rating == "LOW" != got):
            out.append(f"{row.rating} -> {got}: {row.command}")
    return out
