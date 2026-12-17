"""``lop secret`` — argument registration for the encrypted store (design §5.1).

`AGENTS.md`'s tool-surface footprint ladder makes a skill plus ``bash`` rung 2
and a new core tool rung 5, so the CLI carries the full verb set and the agent
tool (PR 3) stays deliberately thin.

This module is the STDLIB-ONLY half: ``cli.py`` imports it on every ``lop``
invocation to build the parser, so nothing here may reach for the crypto stack
or sqlite3. The verbs live in :mod:`local_operator.secrets.handlers`, which
:func:`main` imports once a ``secret`` verb has actually been dispatched.

**The hard requirement of that half is stdout purity on ``get``.** The whole
point of the store is that an agent writes

.. code-block:: bash

    curl -H "Authorization: Bearer $(lop secret get GITHUB_TOKEN)" ...

and the value crosses a pipe into the child's argv without ever entering the
transcript. ``$( )`` strips trailing newlines but nothing else: one banner
line, one ANSI colour code, one progress note on stdout and every consumer
silently receives a corrupted credential — which fails as a confusing 401 from
a remote service, not as an error anyone traces back to here. So ``get``
writes the exact stored bytes to the stdout BUFFER and nothing else, every
other verb writes its human output to stdout only in non-value form, and every
diagnostic goes to stderr. ``tests/unit/secrets/test_cli.py`` asserts the
exact bytes.

The same holds for ``get --reveal``, which is a separate, additive path: it
writes the same exact bytes, with the same absence of a trailing newline,
after asking a human at a terminal — and refuses with a distinct exit code and
an empty stdout when there is no terminal to ask at. ``describe --length
--fingerprint`` is the value-free inspection surface: it identifies a secret
and prints neither its bytes nor anything reversible from them.

``set`` reads the value from STDIN and there is deliberately no ``--value``
flag: argv is readable by any same-uid process through ``ps`` and
``KERN_PROCARGS2`` (design §2.2, spike 2), so a value on the command line is a
value already leaked.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from local_operator.i18n.cli_help import help_text
from local_operator.i18n.keys import cli_group_help as _gg
from local_operator.secrets.errors import KINDS
from local_operator.secrets.inspect import INSPECT_FORMATS

#: Default variable name exported by ``lop secret file``. Named for the
#: overwhelmingly common case — a Google service-account JSON, of which the
#: operator has nine — while ``--env-var`` covers everything else.
DEFAULT_FILE_ENV_VAR = "GOOGLE_APPLICATION_CREDENTIALS"


def add_parser(subparsers: Any, *, help_locale: str | None = None) -> None:
    """Register ``lop secret`` and its verbs.

    Stdlib-only and importable without touching the crypto stack: this runs on
    every ``lop`` invocation including ``--version``, and
    ``tests/unit/test_import_graph.py`` pins that the CLI's import graph stays
    free of heavy dependencies. That is why ``KINDS`` comes from ``errors``
    rather than from ``store``, and why the verbs themselves live in
    :mod:`local_operator.secrets.handlers`, which :func:`main` imports only
    once a verb has actually been dispatched.
    """
    # ``help_locale`` is the ONE snapshot ``build_cli_parser`` resolved; ``None`` (a
    # standalone caller) makes ``help_text`` resolve fresh.
    parser = subparsers.add_parser(
        "secret",
        help=help_text(_gg.secret(), help_locale),
    )
    actions = parser.add_subparsers(dest="secret_command")

    get_parser = actions.add_parser(
        "get", help="Write a secret's value to stdout with no trailing newline"
    )
    get_parser.add_argument("name")
    # Additive and off by default. The unqualified `get` keeps its documented
    # contract (exact bytes, no newline, exit 2 with empty stdout on failure);
    # `--reveal` is the audited, prompt-gated path to the same bytes for a human
    # at a terminal, and refuses with `REVEAL_REFUSED` when nobody can be asked.
    get_parser.add_argument(
        "--reveal",
        action="store_true",
        help=(
            "Ask at the terminal, then print the value; audited as a reveal. Refused "
            "unless stdin and stdout are both a terminal"
        ),
    )

    set_parser = actions.add_parser("set", help="Store a NEW secret; the value is read from stdin")
    set_parser.add_argument("name")
    set_parser.add_argument("--description", default="", help="Human note shown by list")
    set_parser.add_argument("--kind", choices=KINDS, default="string")
    set_parser.add_argument(
        "--from-file",
        type=Path,
        help="Read the value from this file instead of stdin (the file is not removed)",
    )

    update_parser = actions.add_parser(
        "update", help="Replace an existing secret's value; read from stdin"
    )
    update_parser.add_argument("name")
    update_parser.add_argument("--description", default=None)
    update_parser.add_argument("--from-file", type=Path)

    list_parser = actions.add_parser("list", help="Names and descriptions; never values")
    list_parser.add_argument("--json", action="store_true")

    migrate_parser = actions.add_parser(
        "migrate-env",
        help="Move a plaintext credentials.env into the encrypted store (name-reporting only)",
    )
    # `--dry-run` is the DEFAULT-SAFE way to run this: the plaintext file is the
    # only copy of most of these values until the store has them, so an operator
    # should be able to see exactly which names would be created, and where, as
    # many times as they like before committing to it. The flag writes nothing.
    migrate_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the names and destinations without writing anything",
    )

    describe_parser = actions.add_parser("describe", help="Metadata for one secret; never a value")
    describe_parser.add_argument("name")
    describe_parser.add_argument("--json", action="store_true")
    # The value-free identity flags. Neither prints the value, and there is no
    # flag on this verb that does: what they add is a byte length and a keyed
    # digest, both derived from the value and neither reversible into it.
    describe_parser.add_argument(
        "--length",
        action="store_true",
        help="Include the value's length in bytes (never the value)",
    )
    describe_parser.add_argument(
        "--fingerprint",
        action="store_true",
        # The caveat is the product's own (``crypto.value_fingerprint``): the digest
        # is keyed on the store's master key, so it identifies a value WITHIN one
        # store and key generation and not across them. "stable" said the opposite,
        # and a `rotate` or a second store would then be misread as "the secret
        # changed".
        help=(
            "Include a fingerprint of the value for comparison (never the value). "
            "It matches only within one store and key generation, and changes after "
            "lop secret rotate"
        ),
    )

    inspect_parser = actions.add_parser(
        "inspect", help="Inspect a secret's structure without printing its value"
    )
    inspect_parser.add_argument("name", nargs="?", default=None)
    inspect_parser.add_argument("--format", choices=INSPECT_FORMATS, default="auto")
    inspect_parser.add_argument("--json", action="store_true")
    inspect_parser.add_argument(
        "--fingerprint",
        action="store_true",
        help="Include keyed HMAC-SHA256 fingerprint (stored secrets only)",
    )

    for name in ("rm", "delete"):
        remove_parser = actions.add_parser(name, help="Remove a secret permanently")
        # Optional because `--id` is the alternative way to name the target. A
        # record whose ciphertext will not open has no readable name and no
        # valid blind index, so `--id` is the only way to remove one — without
        # it a single damaged row is unremovable short of editing SQLite by
        # hand. `list` prints the id of every such row.
        remove_parser.add_argument("name", nargs="?")
        remove_parser.add_argument(
            "--id", help="Remove by record id; the way to remove an undecryptable record"
        )
        remove_parser.add_argument(
            "--yes", action="store_true", help="Do not prompt for confirmation"
        )

    actions.add_parser("rotate", help="Re-seal every record under a new master key")

    status_parser = actions.add_parser("status", help="Where the store is and what mode it is in")
    status_parser.add_argument("--json", action="store_true")

    audit_parser = actions.add_parser("audit", help="Show or verify the audit chain")
    audit_parser.add_argument(
        "--verify", action="store_true", help="Check the hash chain and report the first break"
    )
    audit_parser.add_argument("--limit", type=int, default=20)
    audit_parser.add_argument("--json", action="store_true")

    file_parser = actions.add_parser(
        "file", help="Materialise a file secret at a private path for one command"
    )
    file_parser.add_argument("name")
    file_parser.add_argument("--env-var", default=DEFAULT_FILE_ENV_VAR)
    # nargs="*" rather than argparse.REMAINDER: REMAINDER starts consuming at
    # the first token after the positional, so `file NAME --env-var VAR -- cmd`
    # swallowed `--env-var` into the command list and silently used the default
    # variable name. With "*", argparse still stops option parsing at the `--`
    # separator, so flags belonging to the CHILD command (`-- curl -H ...`)
    # arrive intact while our own options are parsed before it.
    file_parser.add_argument("command", nargs="*")

    run_parser = actions.add_parser("run", help="Run a command with named secrets in its env")
    run_parser.add_argument(
        "--secret",
        action="append",
        default=[],
        metavar="NAME[=VAR]",
        help="Secret to export; repeatable. NAME=VAR exports it under a different variable",
    )
    # Same reason as `file` above: REMAINDER would swallow `--secret`.
    run_parser.add_argument("command", nargs="*")

    # The two passphrase-tier verbs. Opt-in by design: the operator rejected
    # admin-gated and per-access-prompting stores, so the no-prompt keyfile
    # default ships as the default and `harden` is an upgrade the operator
    # chooses. Neither reads its passphrase from argv, for the same reason
    # `set` does not read a value there.
    actions.add_parser(
        "harden",
        help="Wrap the master key with a passphrase; unlock once per boot afterwards",
    )
    actions.add_parser(
        "unlock",
        help=(
            "Unlock a hardened store for this boot; authorizes THIS terminal to read "
            "secrets until the shell exits"
        ),
    )

    broker_parser = actions.add_parser("broker", help="Inspect or control the secret broker")
    broker_actions = broker_parser.add_subparsers(dest="broker_command")
    broker_actions.add_parser("status", help="Is a broker running, and what does it hold?")
    broker_actions.add_parser("start", help="Start a broker if one is not already running")
    broker_actions.add_parser("stop", help="Stop the running broker")
    broker_actions.add_parser(
        "restart",
        # QA minor: this is a roll now, not stop-then-start, and it can refuse.
        help=(
            "Replace the running broker with one from this build without dropping "
            "sessions; refuses when a session could not re-register"
        ),
    )
    broker_actions.add_parser(
        "run", help="Run a broker in the foreground (for debugging; normally started on demand)"
    )


def main(args: argparse.Namespace) -> int:
    """Entry point for ``lop secret``; see :mod:`local_operator.secrets.handlers`.

    A deliberately thin shim. The import is function-local because this module
    is imported during argument registration on every ``lop`` invocation, and
    the handlers pull in the crypto stack and sqlite3 — a cost that belongs to
    the run that actually uses a secret, not to ``lop --version``.

    Stdin ``lop secret inspect`` short-circuits here as well: inspecting piped
    bytes needs neither the crypto stack nor SQLite, so it works offline and
    with zero store startup overhead.
    """
    if getattr(args, "secret_command", None) == "inspect" and not getattr(args, "name", None):
        from local_operator.secrets.inspect import inspect_stdin_cli

        return inspect_stdin_cli(args)

    from local_operator.secrets.handlers import dispatch

    return dispatch(args)
