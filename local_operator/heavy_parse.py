"""Parse resident commands without building the whole ``lop`` parser.

``serve`` rebuilds the parser on every reload, including each interpreter restart
before the server can accept requests. ``services heavy`` stays
resident while it queues and while its payload runs, often for hours and twenty at
a time, so whatever its start-up loads is held that long. The full parser (every
command's help, plus the modules those registrations import) is about 15 MB of it.

Both commands use the SAME registrations as the full parser, and this parser
only ever answers "parsed". Help, a usage error, a missing verb or any flag
before the command makes it decline
without printing, and the caller builds the full parser, which then produces the
text and the exit code.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

from local_operator.i18n.cli_failures import LocalizedArgumentParser

_PATH = ("services", "heavy")


class _Declined(Exception):
    """This command line needs the full parser."""


class _SilentParser(LocalizedArgumentParser):
    """Raises wherever argparse would print or exit; children inherit the type."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # No long-option abbreviations here. argparse resolves a prefix within
        # ONE parser, and this parser lacks the propagated global flags the
        # full one carries: ``--re`` is unambiguous for ``--require-scope``
        # here but also matches ``--resume`` there, and ``--run`` matches
        # ``--run-in``. Declining every abbreviation sends that line to the
        # full parser, the only authority on whether it is a usage error.
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> Any:
        raise _Declined

    def exit(self, status: int = 0, message: str | None = None) -> Any:
        raise _Declined

    def print_help(self, file: Any = None) -> None:
        raise _Declined


def parse_quick(
    argv: Sequence[str],
    common_parser: Callable[[str | None], argparse.ArgumentParser],
    add_heavy: Callable[[Any, argparse.ArgumentParser, str | None], None],
    add_serve: Callable[[Any, argparse.ArgumentParser, str | None], None],
) -> tuple[LocalizedArgumentParser, argparse.Namespace] | None:
    """The parsed command, or ``None`` when the full parser must answer."""
    serve = bool(argv) and argv[0] == "serve"
    if not serve and tuple(argv[:2]) != _PATH:
        return None
    from local_operator.i18n.cli_help import help_locale as resolve_help_locale

    help_locale = resolve_help_locale()
    common = common_parser(help_locale)
    parser = _SilentParser(parents=[common])
    # The full parser's top-level flags. This short path does not accept them
    # (any line that uses one is declined and answered by the full parser),
    # but their defaults are part of the namespace the dispatch reads,
    # so both parsers produce the same answer.
    parser.set_defaults(
        resume=None,
        temporary=False,
        yolo=False,
        hosting=None,
        model=None,
        run_in=None,
        tui=False,
        no_tui=False,
    )
    # ``Any``: the stubs tie ``parents`` to this parser's own class, but a parent
    # only lends its actions.
    commands: argparse._SubParsersAction[Any] = parser.add_subparsers(dest="subcommand")
    if serve:
        add_serve(commands, common, help_locale)
    else:
        services = commands.add_parser(_PATH[0], parents=[common])
        add_heavy(services.add_subparsers(dest="services_command"), common, help_locale)
    try:
        args = parser.parse_args(argv)
    except _Declined:
        return None
    return (parser, args) if serve or args.heavy_command else None
