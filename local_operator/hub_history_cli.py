"""Hub version history, rollback and archive verbs for agents, teams and skills.

One module, one rule: every verb speaks the hub's history/archive routes
(agent-server hub-history-archive §2/§7) through the signed-in person's
``RadientClient`` -- the same resolver the org publish commands use. The
registration helpers live here so ``cli.py`` grows call sites instead of another
few hundred lines; the handlers are plain functions tests drive directly.

Refusals carry the hub's own machine codes (``archive_required``,
``item_archived``, ``precondition_required``, ``remote-revision-changed``, ...)
and each code gets one actionable hint, because every one of them names a
different next step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

#: One hint per hub refusal code: what the person does next. Unlisted codes
#: print the hub's own message unchanged.
_REFUSAL_HINTS = {
    "archive_required": "archive it first (drop --permanent to archive), then delete again",
    "item_archived": "the item is archived; restore it first",
    "precondition_required": (
        "a current If-Match revision is required; pass --if-match <etag> or let the CLI read it"
    ),
    "remote-revision-changed": "the item changed since it was read; re-run `revisions` and retry",
    "already_current_revision": "that revision is already the current revision",
    "revision_not_found": "that revision is not retained on the hub",
    "revision_bundle_unavailable": "that revision's skill bundle is no longer available",
    "unsupported-precondition": "the hub refused the If-Match revision format",
    "not_owner": "only the publisher can do this",
    "not_a_member": "you are not a member of this organization",
    "insufficient_role": "your organization role does not allow this action",
    "team_plan_required": "this organization needs an active team plan",
    "name_taken": "the restored name is already in use",
    "name_reserved_builtin": "the restored name is reserved",
}


def _err(message: str) -> None:
    print(f"\n\033[1;31mError: {message}\033[0m")


def _ok(message: str) -> None:
    print(f"\n\033[1;32m{message}\033[0m")


def _fail(family: str, action: str, error: BaseException) -> int:
    """One refused hub call: hub code + message + the matching next step."""
    code = getattr(error, "code", None)
    detail = str(error).strip() or str(code or type(error).__name__)
    hint = _REFUSAL_HINTS.get(code or "")
    line = f"{code}: {detail}" if code and code not in detail else detail
    if hint:
        line = f"{line} — {hint}"
    _err(f"could not {action} {family}: {line}")
    return 1


def _client(base_dir: Path) -> Any | None:
    from local_operator.cli import _resolve_org_client

    return _resolve_org_client(base_dir)


def _target(args: argparse.Namespace) -> tuple[str, Optional[str]]:
    org = str(getattr(args, "org", None) or "").strip()
    return ("org", org) if org else ("public", None)


def _hub_id(args: argparse.Namespace, family: str) -> str:
    value = getattr(args, "hub_id", None)
    if value is None and family == "agent":
        value = getattr(args, "agent_id", None)
    return str(value or "").strip()


def _emit(args: argparse.Namespace, payload: Any, message: str) -> int:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        _ok(message)
    return 0


def _print_revisions(family: str, hub_id: str, result: Any) -> None:
    if not isinstance(result, dict):
        _ok(f"revisions for {family} {hub_id}")
        return
    current = result.get("content_revision")
    etag = result.get("revision") or ""
    archived = result.get("archived_at")
    header = f"\n\033[1;36m{family.capitalize()} {hub_id}\033[0m — current revision {current}"
    if archived:
        header += f", archived at {archived}"
    print(header)
    if etag:
        print(f"If-Match: {etag}")
    rows = result.get("revisions")
    if not isinstance(rows, list) or not rows:
        print("\033[1;33mNo retained revisions.\033[0m")
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        mark = "*" if row.get("current") else " "
        actor = f" by {row.get('actor_account_id')}" if row.get("actor_account_id") else ""
        print(
            f"  {mark} {str(row.get('content_revision', '?')):>4}  "
            f"{str(row.get('operation', '?')):<10}  "
            f"{row.get('created_at', '')}{actor}"
        )


def _revisions(
    client: Any,
    family: str,
    hub_id: str,
    visibility: Optional[str],
    tenant: Optional[str],
    args: argparse.Namespace,
) -> int:
    try:
        result = getattr(client, f"list_{family}_revisions")(
            hub_id,
            visibility=visibility,
            tenant_id=tenant,
            page=getattr(args, "page", None),
            per_page=getattr(args, "perpage", None),
        )
    except Exception as error:  # noqa: BLE001 - hub refusals render the same way
        return _fail(family, "list revisions for", error)
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0
    _print_revisions(family, hub_id, result)
    return 0


def _rollback(
    client: Any,
    family: str,
    hub_id: str,
    visibility: Optional[str],
    tenant: Optional[str],
    args: argparse.Namespace,
) -> int:
    content_revision = getattr(args, "content_revision", None)
    if not isinstance(content_revision, int) or content_revision < 1:
        _err("content_revision must be a positive integer")
        return 1
    if_match = getattr(args, "if_match", None)
    if not if_match:
        # The rollback's If-Match is REQUIRED and must be the CURRENT strong
        # ETag; reading it from the revisions list is the one honest default.
        try:
            current = getattr(client, f"list_{family}_revisions")(
                hub_id, visibility=visibility, tenant_id=tenant
            )
        except Exception as error:  # noqa: BLE001
            return _fail(family, "read the current revision of", error)
        if_match = current.get("revision") if isinstance(current, dict) else None
        if not isinstance(if_match, str) or not if_match:
            _err(f"could not read the current revision of {family} {hub_id}")
            return 1
    try:
        result = getattr(client, f"rollback_{family}")(
            hub_id,
            content_revision=content_revision,
            visibility=visibility,
            tenant_id=tenant,
            if_match=if_match,
        )
    except Exception as error:  # noqa: BLE001
        return _fail(family, "roll back", error)
    if isinstance(result, dict):
        target = result.get("rolled_back_to", content_revision)
        now = result.get("content_revision", "?")
    else:
        target = content_revision
        now = "?"
    return _emit(
        args,
        result,
        f"Rolled back {family} {hub_id} to revision {target} (now revision {now})",
    )


def _lifecycle(
    client: Any,
    family: str,
    hub_id: str,
    action: str,
    visibility: Optional[str],
    tenant: Optional[str],
    args: argparse.Namespace,
) -> int:
    try:
        result = getattr(client, f"{action}_{family}")(
            hub_id,
            visibility=visibility,
            tenant_id=tenant,
            if_match=getattr(args, "if_match", None),
        )
    except Exception as error:  # noqa: BLE001
        return _fail(family, action, error)
    past = "Archived" if action == "archive" else "Restored"
    return _emit(args, result, f"{past} {family} {hub_id}")


def _delete(
    client: Any,
    family: str,
    hub_id: str,
    visibility: Optional[str],
    tenant: Optional[str],
    args: argparse.Namespace,
) -> int:
    if not getattr(args, "permanent", False):
        # Archive-first: the default delete is the reversible archive. The hub
        # refuses a permanent delete of an active row with 409 archive_required.
        try:
            result = getattr(client, f"archive_{family}")(
                hub_id,
                visibility=visibility,
                tenant_id=tenant,
                if_match=getattr(args, "if_match", None),
            )
        except Exception as error:  # noqa: BLE001
            return _fail(family, "archive", error)
        return _emit(
            args,
            result,
            f"Archived {family} {hub_id} (reversible; pass --permanent to delete it permanently)",
        )
    try:
        getattr(client, f"delete_{family}")(hub_id, visibility=visibility, tenant_id=tenant)
    except Exception as error:  # noqa: BLE001
        return _fail(family, "delete", error)
    return _emit(
        args,
        {"deleted": True, "family": family, "hub_id": hub_id},
        f"Permanently deleted {family} {hub_id}",
    )


def command(family: str, action: str, args: argparse.Namespace, base_dir: Path) -> int:
    """Run one hub history/archive verb for ``family`` (``agent|team|skill``)."""
    # Validate the id BEFORE resolving the client: a missing id is a usage error,
    # never something that should first demand a sign-in.
    hub_id = _hub_id(args, family)
    if not hub_id:
        _err(f"a hub {family} id is required")
        return 1
    client = _client(base_dir)
    if client is None:
        return 1
    visibility, tenant = _target(args)
    if action == "revisions":
        return _revisions(client, family, hub_id, visibility, tenant, args)
    if action == "rollback":
        return _rollback(client, family, hub_id, visibility, tenant, args)
    if action in ("archive", "restore"):
        return _lifecycle(client, family, hub_id, action, visibility, tenant, args)
    if action == "delete":
        return _delete(client, family, hub_id, visibility, tenant, args)
    _err(f"unknown hub history action: {action}")
    return 2


def agents_delete(args: argparse.Namespace, config_dir: Path) -> int:
    """``lop agents delete --id <hub id> [--permanent]``: archive-first delete."""
    return command("agent", "delete", args, config_dir)


# -- parser registration -------------------------------------------------------------


def _add_history_verbs(sub: Any, family: str, parent_parser: Any) -> None:
    revisions = sub.add_parser(
        "revisions",
        parents=[parent_parser],
        help=f"List the retained hub revisions of a {family}",  # i18n: ignore hub history CLI
    )
    revisions.add_argument("hub_id", help=f"Hub {family} id")
    revisions.add_argument(
        "--org",
        default=None,
        metavar="TENANT",
        help="Organization tenant id (default: public hub)",
    )
    revisions.add_argument("--page", type=int, default=None)
    revisions.add_argument("--perpage", type=int, default=None)
    revisions.add_argument("--json", action="store_true")

    rollback = sub.add_parser(
        "rollback",
        parents=[parent_parser],
        help=f"Roll a {family} back to a retained hub revision",  # i18n: ignore hub history CLI
    )
    rollback.add_argument("hub_id", help=f"Hub {family} id")
    rollback.add_argument("content_revision", type=int, help="The revision number to restore")
    rollback.add_argument(
        "--if-match",
        default=None,
        help="The current ETag (defaults to the hub's current revision)",
    )
    rollback.add_argument(
        "--org",
        default=None,
        metavar="TENANT",
        help="Organization tenant id (default: public hub)",
    )
    rollback.add_argument("--json", action="store_true")

    for verb, label in (("archive", "Hide"), ("restore", "Restore")):
        target = "hidden from lists, frozen" if verb == "archive" else "back to the active list"
        parser = sub.add_parser(
            verb,
            parents=[parent_parser],
            help=f"{label} a hub {family} ({target})",  # i18n: ignore hub history CLI
        )
        parser.add_argument("hub_id", help=f"Hub {family} id")
        parser.add_argument(
            "--org",
            default=None,
            metavar="TENANT",
            help="Organization tenant id (default: public hub)",
        )
        parser.add_argument("--if-match", default=None, help="Optional ETag precondition")
        parser.add_argument("--json", action="store_true")


def add_agent_parsers(subparsers: Any, *, parent_parser: Any) -> None:
    _add_history_verbs(subparsers, "agent", parent_parser)


def add_team_parsers(subparsers: Any, *, parent_parser: Any) -> None:
    _add_history_verbs(subparsers, "team", parent_parser)


def add_skill_parsers(subparsers: Any, *, parent_parser: Any) -> None:
    _add_history_verbs(subparsers, "skill", parent_parser)
    delete = subparsers.add_parser(
        "delete",
        parents=[parent_parser],
        # i18n: ignore hub history CLI
        help=(
            "Archive a hub skill (--permanent deletes it after archiving); "
            "requires Radient sign-in (lop login radient)"
        ),
    )
    delete.add_argument("hub_id", help="Hub skill id")
    delete.add_argument(
        "--org",
        default=None,
        metavar="TENANT",
        help="Organization tenant id (default: public hub)",
    )
    delete.add_argument(
        "--permanent", action="store_true", help="Permanently delete an archived skill"
    )
    delete.add_argument("--if-match", default=None, help="Optional ETag precondition")
    delete.add_argument("--json", action="store_true")
