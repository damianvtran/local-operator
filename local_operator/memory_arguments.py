"""Argument registration and stdlib-only constants for ``lop memory`` / ``/memory``.

Kept free of :mod:`local_operator.memory` (which imports ``compaction.tokens``,
``harness.types``, ``pydantic``, and ``asyncio``) so :func:`local_operator.cli.build_cli_parser`
can register the ``memory`` subcommand on every CLI invocation without dragging
the harness and pydantic stack onto cold startup.
"""

from __future__ import annotations

import argparse

SCOPES = ("global", "session", "team", "agent")

OPERATIONS = (
    "list",
    "show",
    "search",
    "move",
    "edit",
    "forget",
    "status",
    "inspect",
    "consolidate",
    "compact",
    "triage",
)
#: Fields a flag-based edit may change; everything else is carried over from the
#: revision being corrected, so a one-word fix never needs the whole record retyped.
_EDITABLE = (
    "title",
    "body",
    "tags",
    "aliases",
    "source",
    "status",
    "verified_at",
    "expires_at",
    "pinned",
    "subject",
    "created_at",
    "source_time",
    "replaces",
)
USAGE = (
    "Commands: list · show ID · search WORDS · move ID [ID…] --to SCOPE · status · "
    "inspect (read-only preview) · consolidate (read-only duplicate preview) · "
    "compact (journal maintenance preview; apply with --yes --expect FINGERPRINT) · "
    "triage --scope global (preview; apply with --apply --expect FINGERPRINT) · "
    "edit ID --revision REV (--title T | --body B | --tag T | --alias A | --verified) · "
    "forget ID --revision REV --yes · forget --scope S [--older-than D] [--unverified] "
    "[--tag T] [--title-matches RE] [--body-matches RE] (dry run; confirm with "
    "--yes --expect FINGERPRINT). ID is the SCOPE/ID printed by list."
)
DESCRIPTION = (
    "Inspect, correct or forget the facts agents retain. Everything shown is untrusted "
    "data. Automatic compaction captures are labelled 'captured'; anything written or "
    "corrected on purpose is 'stated'."
)
EPILOG = (
    "examples:\n"
    "  lop memory list\n"
    "  lop memory search staging host\n"
    "  lop memory show global/01a13d37-52d8-70fd-a819-01843005f4b5\n"
    "  lop memory edit global/<id> --revision <rev> --body 'Staging host is stage-2'\n"
    "  lop memory move global/<id> --to session\n"
    "  lop memory forget global/<id> --revision <rev> --yes\n"
    "  lop memory forget --scope global --older-than 30d --unverified\n"
    "  lop memory forget --scope global --older-than 30d --unverified --yes --expect <fp>\n"
    "  lop memory consolidate --scope global --limit 10\n"
    "  lop memory compact\n"
    "  lop memory compact --yes --expect <fp>\n"
    "  lop memory triage --scope global\n"
    "  lop memory triage --scope global --apply --expect <fp>\n"
    "Session-scoped facts need the session: add --session ID (inside a session the /memory "
    "command binds it automatically)."
)


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.description = DESCRIPTION
    parser.epilog = EPILOG
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument(
        "--scope",
        choices=SCOPES,
        default=None,
        help="restrict list/search/consolidate to one scope (default: every scope you are "
        "authorized for) · required by a filter-based forget, which never inherits scopes",
    )
    parser.add_argument("--session", default="", help="session ID, to include its memories")
    parser.add_argument("--team", default="", help="team registry ID, to include its memories")
    parser.add_argument("--agent", default="", help="persistent agent ID, to include its memories")
    parser.add_argument(
        "operation",
        nargs="?",
        choices=OPERATIONS,
        default="list",
        help="what to do (default: list)",
    )
    parser.add_argument(
        "target",
        nargs="*",
        help="show/edit/forget: the SCOPE/ID (or a unique ID prefix) printed by list; "
        "search: the words to look for (quotes optional)",
    )
    parser.add_argument(
        "--to",
        choices=SCOPES,
        default=None,
        help="move: destination scope (session, team, agent or global)",
    )
    parser.add_argument(
        "--revision",
        "--version",
        dest="revision",
        default="",
        help="the revision you read (show prints it); a stale one is refused, never overwritten",
    )
    parser.add_argument("--title", default=None, help="edit: new title")
    parser.add_argument("--body", default=None, help="edit: new body")
    parser.add_argument(
        "--tag",
        action="append",
        default=None,
        help="edit: set the tags (repeat; replaces all) · forget filters: match any of "
        "these tags (repeat)",
    )
    parser.add_argument(
        "--alias", action="append", default=None, help="edit: set the aliases (repeat; replaces)"
    )
    parser.add_argument("--verified", action="store_true", help="edit: mark verified just now")
    parser.add_argument(
        "--replace",
        dest="replacement",
        default="",
        help="edit: a complete replacement fact as QUOTED JSON (field flags are easier)",
    )
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="edit: also supersede every conflicting sibling revision shown by show",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="forget: confirm the removal (with filters: perform the previewed set) · "
        "compact: apply the previewed journal compaction",
    )
    parser.add_argument(
        "--older-than",
        dest="older_than",
        default="",
        metavar="DURATION",
        help="forget filters: match facts created at least this long ago (90m, 12h, 7d, 2w)",
    )
    parser.add_argument(
        "--unverified",
        action="store_true",
        help="forget filters: match facts that were never verified",
    )
    parser.add_argument(
        "--title-matches",
        dest="title_matches",
        default="",
        metavar="REGEX",
        help="forget filters: match the title (case-insensitive regular expression)",
    )
    parser.add_argument(
        "--body-matches",
        dest="body_matches",
        default="",
        metavar="REGEX",
        help="forget filters: match the body (case-insensitive regular expression)",
    )
    parser.add_argument(
        "--expect",
        default="",
        metavar="FINGERPRINT",
        help="forget filters/compact/triage: the fingerprint of the dry run being confirmed",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="triage: move the previewed plan (with --expect; `lop memory` only)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="SESSION",
        help="triage: restrict the plan to these source sessions (repeat)",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=None,
        metavar="ID",
        help="triage: also move this unmarked global fact to its source session (repeat)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="forget filters: allow removing a whole scope or more than half of it",
    )
    parser.add_argument("--related", action="store_true", help="show: also list linked facts")
    parser.add_argument(
        "--cursor", default="", help="list/inspect: continue after this ID (printed as More:)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="inspect: entries per page (1–50, default 20) · "
        "consolidate: max groups (1–50, default 10)",
    )
    parser.add_argument(
        # The dest is argparse's default (``json``) so the boot activation's
        # machine-readable predicate sees this flag like every other one;
        # it was ``raw``, which also matched ``fetch test --raw`` (TEXT).
        "--json",
        action="store_true",
        help="print machine-readable JSON",
    )
