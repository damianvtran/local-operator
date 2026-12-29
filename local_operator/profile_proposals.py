"""Account profile proposals: changes an agent suggested, reviewed in Agents.

WHY THIS EXISTS. An agent may want to change an account-wide agent or team
profile when the person did not explicitly ask for that edit in their own
words (a wake run tuning itself, a subagent, a Team Bridge or peer message, a
phrasing that does not name the profile). Those writes used to be filed as
SIGNED mesh approvals (``profile_approval``), which surfaced in Mesh → Approvals
— a section about devices — and could only be accepted with a presence-backed
operator key that most machines do not have, so nothing could accept them.

Now they are plain proposals in ``<config>/profile-proposals/pp_*.json``:

* the desktop Agents section lists and accepts / rejects / edit-then-accepts
  them (``server/routes/desktop_profile_proposals.py``) — the bearer-authenticated
  human surface, the same authority the profile editor already has with no
  signature (``desktop_profiles.py`` "THE USER IS THE ACTOR");
* the ``profile_proposal`` tool applies one from the conversation when the
  host-held consent witnesses say the owner agreed (``Session.
  decide_profile_proposal``), or behind the never-auto-approved
  ACCOUNT_PROFILE_GATE card otherwise.

SKILLS (``kind="skill"``) use the same store, states and consent ladder. Their
image is ``{id, name, files: {path: content}}`` (``id`` == the managed skill's
name, its only identity), each changed FILE is one review row, and apply
writes through the skill library's own path (``desktop_skill_writes``), whose
local-edit journal keeps the previous bytes in ``hub/backups`` — skills have no
definition-row backup or ``op=revert``. See :func:`skill_image`.

WHAT IS KEPT from the signed path: CAS on the base commitment, the definition
lock + write-ahead journal (``definition_transaction.transact``), a backup in
the same format the agent/team tools write (so ``op=revert backup_id=…`` keeps
working from the filing conversation) and an append-only audit line.

CONSTRAINTS.
* Filing is idempotent: the id is derived from the content tuple.
* ``stale`` is computed on read (current image ≠ base), never stored, so a
  proposal never silently lands on a row that moved. There is no rebase: a
  stale proposal is refused (409 / "nothing was applied") and the originating
  conversation is asked for a fresh one.
* Only ``accept``/``reject``/``supersede`` write state; ``expired`` is folded on
  read (30 days) like ``network.approvals.presented``.
* Same-uid code can write these files: like the signed path before it, this is
  discipline (an agent cannot press Accept with the desktop bearer, which is
  scrubbed from agent shells), not a sandbox boundary.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
import time
from contextlib import contextmanager as _contextmanager
from itertools import chain
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from local_operator.atomic_files import is_link
from local_operator.definition_transaction import (
    _durable_json,
    commitment,
    definition_lock,
    prepare,
    transact,
)
from local_operator.stat_cache import StatDirCache, clone_json

logger = logging.getLogger(__name__)

PROPOSALS_DIRNAME = "profile-proposals"
AUDIT_FILENAME = "audit.jsonl"
SCHEMA = 1
#: Long on purpose: a proposal waits for a person to look at Agents, and the
#: stale-base check (not the clock) is what protects a late accept.
EXPIRY_SECONDS = 30 * 86400.0

STATE_PENDING = "pending"
STATE_ACCEPTED = "accepted"
STATE_REJECTED = "rejected"
STATE_SUPERSEDED = "superseded"
STATE_EXPIRED = "expired"
STATES = frozenset({STATE_PENDING, STATE_ACCEPTED, STATE_REJECTED, STATE_SUPERSEDED, STATE_EXPIRED})
STORED_TERMINAL_STATES = frozenset({STATE_ACCEPTED, STATE_REJECTED, STATE_SUPERSEDED})

# Process-local memo for `import_legacy`: re-scanning every legacy `ap_*.json` on
# each list/get/apply is wasted disk I/O when neither directory moved. Keyed by
# (approvals mtime_ns, approvals file count, proposals mtime_ns); atomic renames
# into either directory bump its mtime_ns, and local writes clear it explicitly.
_LEGACY_MEMO_LOCK = threading.Lock()
_LEGACY_MEMO: dict[str, tuple[int, int, int]] = {}

Trust = Literal["owner", "agent", "untrusted"]
#: Fields whose value is free text: shown verbatim and editable in Agents.
_TEXT_FIELDS = frozenset({"instructions", "description", "label", "project", "manager", "model"})
_LIST_FIELDS = frozenset({"tags", "categories", "aliases"})
_FIELD_LABELS = {
    "tags": "settings & tags",
    "members": "members",
    "model": "model",
}


class ProposalError(Exception):
    """A refusal with a stable ``code`` the HTTP route and the tool both map.

    ``fields`` names the conflicting fields for ``profile_proposal_stale``.
    """

    def __init__(self, code: str, message: str, *, fields: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fields = tuple(fields)


def proposals_dir(root: Path) -> Path:
    return Path(root) / PROPOSALS_DIRNAME


def _path(root: Path, proposal_id: str) -> Path:
    if (
        not proposal_id.startswith("pp_")
        or len(proposal_id) != 19
        or any(c not in "0123456789abcdef" for c in proposal_id[3:])
    ):
        raise ProposalError("profile_proposal_not_found", f"no proposal {proposal_id!r}")
    return proposals_dir(root) / f"{proposal_id}.json"


class SkillImage(BaseModel):
    """The reviewable image of one managed skill: every file's text, by path.

    WHY whole file set rather than only the changed files: the base commitment
    must notice ANY move of the skill (a file added or edited elsewhere), so a
    proposal never lands on bytes the reviewer did not see. Path/size/name rules
    are not restated here; ``desktop_skill_writes`` enforces them at apply, as it
    does for every other skill write.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    name: str
    files: dict[str, str]

    @model_validator(mode="after")
    def _identity(self) -> "SkillImage":
        if self.id != self.name:
            raise ValueError("a skill image's id is its name")
        if "SKILL.md" not in self.files:
            raise ValueError("a skill image needs SKILL.md")
        return self


def _image_model(kind: str) -> Any:
    from local_operator.profile_approval import AgentImage, TeamImage

    if kind == "agent":
        return AgentImage
    if kind == "team":
        return TeamImage
    if kind == "skill":
        return SkillImage
    raise ProposalError("profile_proposal_invalid", f"unknown profile kind {kind!r}")


def _skill_read(root: Path, name: str) -> tuple[dict[str, Any] | None, str | None]:
    """``(image, fingerprint)`` of the managed skill ``name``, read in ONE lock hold.

    The fingerprint is the skill storage's own CAS token: apply hands it to
    ``author`` so the bytes the commitment check saw are exactly the bytes the
    write replaces (a desktop Skills-tab save does not take the definition lock).
    ``(None, None)`` when the managed folder does not exist (a create's base).
    """
    from local_operator.config_writer import config_write_lock
    from local_operator.hub_sync.skill_document import SkillDocument
    from local_operator.hub_sync.skill_storage import ManagedSkillStorage

    storage = ManagedSkillStorage(Path(root))
    with config_write_lock(Path(root)):
        destination = storage.path(name)
        if not destination.is_dir():
            return None, None
        document = SkillDocument.from_directory(destination)
    files = {item.path: item.content for item in document.files}
    return {"id": name, "name": name, "files": files}, document.fingerprint


def skill_image(root: Path, name: str) -> dict[str, Any] | None:
    """The current :class:`SkillImage` of a managed skill, or ``None``."""
    return _skill_read(root, name)[0]


def _validated(kind: str, image: Any) -> dict[str, Any] | None:
    if image is None:
        return None
    return _image_model(kind).model_validate(image).model_dump(mode="json")


def _changed_fields(
    before: dict[str, Any] | None, after: dict[str, Any], kind: str = ""
) -> list[str]:
    if kind == "skill":
        # A skill: the reviewable unit is a FILE, so ``fields`` lists paths.
        old_files = (before or {}).get("files") or {}
        new_files = after["files"]
        return sorted(p for p in {*old_files, *new_files} if old_files.get(p) != new_files.get(p))
    old = before or {}
    # Canonical agent images omit unset routing fields, including a clear.
    return [
        key
        for key in dict.fromkeys((*after, *old))
        if key not in {"id", "name"} and old.get(key) != after.get(key)
    ]


def _snapshot(root: Path, kind: str, target_id: str) -> dict[str, Any] | None:
    if kind == "skill":
        return skill_image(root, target_id)
    from local_operator.profile_approval import snapshot

    return snapshot(root, kind, target_id)


_PROPOSALS_CACHE: StatDirCache[dict[str, Any]] = StatDirCache(maxsize=2048)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == SCHEMA else None


def _load_proposal_file(path: Path) -> dict[str, Any] | None:
    """StatDirCache loader preserving ``pp_*.json``, schema, and stem-id checks."""
    if not path.name.startswith("pp_"):
        return None
    data = _read(path)
    if data is None or data.get("id") != path.stem:
        return None
    return data


def _audit(root: Path, record: dict[str, Any], action: str, actor: str) -> None:
    """Append one line per state change; the trail outlives the record files."""
    line = {
        "ts": time.time(),
        "id": record["id"],
        "kind": record["kind"],
        "name": record["name"],
        "action": action,
        "actor": actor,
        "fields": record.get("fields") or [],
        "base": record.get("base_commitment"),
        "after": record.get("after_commitment"),
    }
    directory = proposals_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / AUDIT_FILENAME).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(line, sort_keys=True) + "\n")


def file(
    root: Path,
    *,
    profile_kind: str,
    operation: str,
    target_id: str,
    name: str,
    before: Any,
    after: Any,
    session_id: str,
    tool_call_id: str = "",
    trust: Trust = "agent",
    trigger: str = "user",
    legacy_approval_id: str | None = None,
    created_at: float | None = None,
    lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """File (or re-confirm) a pending proposal; changes no profile.

    Idempotent: the id commits to kind, target, both images and the filing
    session, so a retried tool call answers the same record. A NEW pending
    proposal for the same target supersedes older pending ones — the person
    reviews the agent's latest idea, not a queue of drafts.

    An identical re-filing of a record that is already decided (rejected,
    superseded, accepted) or expired returns THAT record with its real state —
    never revived to pending — so the caller's receipt can say what actually
    happened instead of claiming a fresh proposal exists.
    """
    if operation not in {"create", "update", "revert"}:
        raise ProposalError("profile_proposal_invalid", f"cannot propose {operation!r}")
    before_image = _validated(profile_kind, before)
    after_image = _validated(profile_kind, after)
    if after_image is None:
        raise ProposalError("profile_proposal_invalid", "a proposal needs an after image")
    if (before_image is None) != (operation == "create"):
        raise ProposalError("profile_proposal_invalid", "only create has no before image")
    for image in (before_image, after_image):
        if image is not None and (image["id"] != target_id or image["name"] != name):
            raise ProposalError("profile_proposal_invalid", "image does not match its target")
    base, after_c = commitment(before_image), commitment(after_image)
    digest = commitment([profile_kind, target_id, base, after_c, session_id]).split(":")[1]
    proposal_id = "pp_" + digest[:16]
    now = time.time() if created_at is None else float(created_at)
    with definition_lock(root):
        path = _path(root, proposal_id)
        existing = _read(path)
        if existing is not None:
            shown = dict(existing)
            if shown.get("state") == STATE_PENDING and now >= float(shown.get("expires_at") or 0):
                shown["state"] = STATE_EXPIRED
            return shown
        record = {
            "schema": SCHEMA,
            "id": proposal_id,
            "kind": profile_kind,
            "operation": operation,
            "target_id": target_id,
            "name": name,
            "label": str(after_image.get("label") or ""),
            "before": before_image,
            "after": after_image,
            "base_commitment": base,
            "after_commitment": after_c,
            "fields": _changed_fields(before_image, after_image, profile_kind),
            "origin": {
                "session_id": session_id,
                "tool_call_id": tool_call_id,
                "trust": trust,
                "trigger": trigger,
                "legacy_approval_id": legacy_approval_id,
                # Host-stamped filing lineage (source local/child, clean). An
                # ADDITIVE key: readers that predate it ignore it, and a record
                # without it is "legacy" to the apply ladder
                # (``Session.decide_profile_proposal``), never assumed clean.
                **({"lineage": dict(lineage)} if lineage is not None else {}),
            },
            "state": STATE_PENDING,
            "created_at": now,
            "expires_at": now + EXPIRY_SECONDS,
            "decided_at": None,
            "decided_by": None,
            "applied": None,
            "note": None,
        }
        for other in _iter_raw(root):
            if (
                other.get("state") == STATE_PENDING
                and other.get("kind") == profile_kind
                and other.get("target_id") == target_id
            ):
                other.update(state=STATE_SUPERSEDED, decided_at=now, decided_by=proposal_id)
                _durable_json(_path(root, other["id"]), other)
                _audit(root, other, "superseded", proposal_id)
        _durable_json(path, record)
        _audit(root, record, "filed", f"session:{session_id}")
        with _LEGACY_MEMO_LOCK:
            _LEGACY_MEMO.pop(str(Path(root).resolve()), None)
        return record


def _iter_raw(root: Path, *, copy: bool = True) -> Iterable[dict[str, Any]]:
    directory = proposals_dir(root)
    if not directory.is_dir():
        return []
    scanned = _PROPOSALS_CACHE.scan_entries(
        directory,
        _load_proposal_file,
        suffix=".json",
        skip_dotfiles=True,
        copy_fn=clone_json if copy else None,
    )
    return [data for _name, data in scanned]


def _transaction_id(proposal_id: str, after_commitment: str) -> str:
    # Edit-then-accept writes a different image, which must have its own journal.
    return proposal_id + "-" + after_commitment.split(":")[1][:16]


def instruction_receipt_generation(root: Path) -> tuple[int, ...] | None:
    """Cheap invalidation for the local role continuation receipt writers."""
    generation = []
    for directory in (proposals_dir(root), root / "profile-transactions"):
        try:
            info = directory.lstat()
        except OSError:
            continue
        if stat.S_ISDIR(info.st_mode):
            generation.extend((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(generation) if generation else None


def user_editor_prose_binding(
    before: Any, after: Any, *, actor: Literal["desktop", "tui"]
) -> dict[str, Any] | None:
    """Seal only exact prose changes from a trusted user editor."""
    return _agent_prose_binding(before, after, actor=actor)


def account_prose_actor(origin: str | None, session_id: str) -> str | None:
    """Recognize the host's immediate account-edit decisions, not queued proposals."""
    if not origin or not session_id:
        return None
    actor, _, witness = origin.partition(":")
    source, _, clock = witness.rpartition("@")
    if (
        actor in {"local-agent", "owner-prompt"}
        and source == session_id
        and re.fullmatch(r"[0-9]+", clock)
    ):
        return actor
    return None


def account_prose_binding(before: Any, after: Any, *, actor: str) -> dict[str, Any] | None:
    """Seal a host-authorized account save under the canonical writer's lock."""
    if actor not in {"local-agent", "owner-prompt"}:
        return None
    return _agent_prose_binding(before, after, actor=actor)


def _agent_prose_binding(before: Any, after: Any, *, actor: str) -> dict[str, Any] | None:
    # The publisher selects the actor, never a request field. Check the whole
    # raw row, not just the role digest: an edit must not carry policy, identity,
    # provenance or any other metadata along with the prose.
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    prior_row, row = before.get("row"), after.get("row")
    if (
        not isinstance(prior_row, dict)
        or not isinstance(row, dict)
        or not isinstance(row.get("id"), str)
    ):
        return None
    instructions, description = before.get("instructions"), prior_row.get("description")
    if (
        not isinstance(instructions, str)
        or not isinstance(after.get("instructions"), str)
        or not isinstance(description, str)
        or not isinstance(row.get("description"), str)
        or before == after
    ):
        return None
    allowed_before = {
        **after,
        "instructions": instructions,
        "row": {**row, "description": description},
    }
    if before != allowed_before:
        return None
    # Keep legacy receipts usable but never interpret one as approval for a
    # description change: only a writer that knew about prose can attest that.
    kind = "agent-prose" if description != row["description"] else "agent-instructions"
    return {"actor": actor, "kind": kind, "id": row["id"]}


def _regular_receipt(path: Path) -> dict[str, Any] | None:
    if is_link(path) or not path.is_file():
        return None
    row = _read(path)
    return row if row is not None and type(row.get("schema")) is int else None


class LocalRoleProseReceipts:
    """Exact local prose evidence, never authority to replay a profile.

    Build the index once for the restore, even when several roster roles have
    changed. Only edges reachable from each current canonical image are used.
    """

    def __init__(self, root: Path, *, desktop_only: bool = False) -> None:
        self.root = root
        self.transactions = root / "profile-transactions"
        self.incoming: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self._actions: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] | None = None
        self._proposals: dict[str, list[tuple[str, dict[str, Any]]]] | None = None
        if is_link(self.transactions):
            return
        families = (
            ("desktop-instructions",)
            if desktop_only
            else ("desktop-instructions", "tui-prose", "save")
        )
        for family in families:
            for path in self.transactions.glob(f"{family}-*.json"):
                if family == "save" and not re.fullmatch(r"save-[a-f0-9]{32}", path.stem):
                    continue
                row = _regular_receipt(path)
                after = row.get("after") if row is not None else None
                if row is not None and row.get("state") == "complete" and isinstance(after, str):
                    self.incoming.setdefault(after, []).append((family, row))

    def _legacy_account_save(self, before: dict[str, Any], after: dict[str, Any]) -> bool:
        # Older account saves wrote a generic completion row. It proves neither
        # the scope nor the writer by itself. Require the independently registered
        # host action for that exact inverse and its commitment to the CAS backup.
        from local_operator.profile_approval import project_agent_image

        try:
            prior = project_agent_image(before["row"], before["instructions"])
            current = project_agent_image(after["row"], after["instructions"])
        except (KeyError, ValueError):
            return False
        if self._actions is None:
            self._actions = {}
            for path in self.transactions.glob("revert_prv_*.json"):
                receipt = _regular_receipt(path)
                if receipt is None or receipt.get("state") != "prepared":
                    continue
                start, end = receipt.get("before"), receipt.get("after")
                binding = receipt.get("binding")
                if isinstance(start, str) and isinstance(end, str) and isinstance(binding, dict):
                    self._actions.setdefault((start, end), []).append((path.stem, binding))
        return any(
            _legacy_save_backup(self.root, name, binding, before, after)
            for name, binding in self._actions.get((commitment(current), commitment(prior)), ())
        )

    def _save_preimages(self, token: str, image: dict[str, Any]) -> Iterable[dict[str, Any]]:
        for family, row in self.incoming.get(token, ()):
            before = row.get("before_image")
            if not isinstance(before, dict) or row.get("before") != commitment(before):
                continue
            binding = row.get("binding")
            if family in {"desktop-instructions", "tui-prose"}:
                exact = user_editor_prose_binding(
                    before, image, actor="desktop" if family == "desktop-instructions" else "tui"
                )
                if exact is None or exact != binding:
                    continue
            elif "binding" in row:
                actor = binding.get("actor") if isinstance(binding, dict) else None
                if not isinstance(actor, str):
                    continue
                exact = account_prose_binding(before, image, actor=actor)
                if exact is None or exact != binding:
                    continue
            elif account_prose_binding(
                before, image, actor="local-agent"
            ) is None or not self._legacy_account_save(before, image):
                continue
            yield before

    def _proposal_preimages(self, image: dict[str, Any]) -> Iterable[dict[str, Any]]:
        from local_operator.profile_approval import project_agent_image

        if self._proposals is None:
            self._proposals = {}
            directory = proposals_dir(self.root)
            if not is_link(directory) and not is_link(self.transactions):
                for path in directory.glob("pp_*.json"):
                    if is_link(path) or not path.is_file():
                        continue
                    row = _read(path)
                    after = row.get("after_commitment") if row else None
                    if (
                        row is not None
                        and row.get("state") == STATE_ACCEPTED
                        and isinstance(after, str)
                    ):
                        self._proposals.setdefault(after, []).append((path.stem, row))
        if not self._proposals:
            return
        try:
            projected = project_agent_image(image["row"], image["instructions"])
        except ValidationError:
            # The proposal schema is narrower than the registry. An ineligible
            # image has no proposal edge; its exact save edges still count.
            return
        token = commitment(projected)
        for instructions in _approved_instruction_preimages(
            self.root, projected, token, self._proposals.get(token, ())
        ):
            # The approved projection differs ONLY in instructions. Lift that
            # one field onto this exact raw row, never onto another store read.
            yield {**image, "instructions": instructions}

    def preimages(
        self, current: dict[str, Any] | None, *, include_proposals: bool = False
    ) -> Iterable[tuple[str, str]]:
        """Walk exact saves, optionally allowing one human approval on each path."""
        if current is None:
            return
        current_token = commitment(current)
        # Text can recur. The same image may have two routes back to it, of
        # which only the one not already using a proposal can take another.
        pending = [(current_token, current, include_proposals)]
        seen = {(current_token, include_proposals)}
        while pending:
            token, image, can_use_proposal = pending.pop()
            edges: Iterable[tuple[dict[str, Any], bool]] = (
                (before, can_use_proposal) for before in self._save_preimages(token, image)
            )
            if can_use_proposal:
                edges = chain(
                    edges, ((before, False) for before in self._proposal_preimages(image))
                )
            for before, budget in edges:
                predecessor = commitment(before)
                state = (predecessor, budget)
                if state in seen:
                    continue
                seen.add(state)
                pending.append((predecessor, before, budget))
                yield before["instructions"], before["row"]["description"]


def _legacy_save_backup(
    root: Path,
    action_name: str,
    binding: dict[str, Any],
    before: dict[str, Any],
    after: dict[str, Any],
) -> bool:
    from local_operator.hub_sync.definition import definition_revision
    from local_operator.network.store import safe_component
    from local_operator.network.types import MeshRefusal
    from local_operator.profile_actions import ProfileAction
    from local_operator.profile_scope import PROFILE_BACKUPS_DIRNAME

    target_id, name = before["row"]["id"], before["row"]["name"]
    try:
        session_id = safe_component(binding.get("session_id"))
        action = ProfileAction.model_validate(binding.get("action"))
        if (
            action_name != "revert_" + action.action_id
            or action.model_dump(by_alias=True) != binding["action"]
            or action.profile_kind != "agent"
            or action.profile_name != name
            or binding.get("target_id") != target_id
            or not isinstance(binding.get("tool_call_id"), str)
            or not binding["tool_call_id"]
            or not re.fullmatch(r"[0-9]{14}-[a-f0-9]{8}", action.receipt_id)
        ):
            return False
        sessions = root / "sessions"
        session = sessions / session_id
        directory = session / PROFILE_BACKUPS_DIRNAME
        path = directory / (action.receipt_id + ".json")
        if any(is_link(p) for p in (sessions, session, directory, path)) or not path.is_file():
            return False
        backup = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(backup, dict)
            or commitment(backup) != binding.get("backup_commitment")
            or backup.get("backup_id") != action.receipt_id
            or backup.get("kind") != "agent"
            or backup.get("scope") != "global"
            or backup.get("id") != target_id
            or backup.get("name") != name
            or backup.get("row") != before["row"]
            or backup.get("instructions") != before["instructions"]
            or not isinstance(backup.get("authorized_by"), str)
            or account_prose_actor(backup["authorized_by"], session_id) is None
        ):
            return False
        fields = backup.get("definition_fields")
        if (
            not isinstance(fields, dict)
            or fields.get("kind") != "role"
            or fields.get("name") != name
            or fields.get("instructions") != before["instructions"]
            or fields.get("description") != before["row"]["description"]
        ):
            return False
        changed = {
            **fields,
            "instructions": after["instructions"],
            "description": after["row"]["description"],
        }
        return definition_revision("agent", target_id, fields) == backup.get(
            "base_revision"
        ) and definition_revision("agent", target_id, changed) == backup.get("saved_revision")
    except (KeyError, MeshRefusal, OSError, ValueError):
        return False


def desktop_prose_preimages(
    root: Path, current: dict[str, Any] | None
) -> Iterable[tuple[str, str]]:
    """Walk only Desktop saves (including pre-description-proof receipts)."""
    return LocalRoleProseReceipts(root, desktop_only=True).preimages(current)


def _approved_instruction_preimages(
    root: Path,
    current: dict[str, Any],
    current_token: str,
    candidates: Iterable[tuple[str, dict[str, Any]]],
) -> Iterable[str]:
    """Read direct, human-approved local instruction edges ending at this image.

    Do not use ``get``/``list_proposals`` here: those can import legacy records.
    The proposal supplies the images and attribution; the completed transaction
    independently ties both commitments to that decision on this device. This
    is evidence for continuation, never permission to write or replay a profile.
    """
    transactions = root / "profile-transactions"
    for stem, row in candidates:
        if (
            row.get("kind") != "agent"
            or row.get("operation") != "update"
            or row.get("target_id") != current["id"]
            or row.get("name") != current["name"]
            or row.get("fields") != ["instructions"]
            or row.get("after") != current
        ):
            continue
        actor, applied, before = row.get("decided_by"), row.get("applied"), row.get("before")
        if not isinstance(actor, str) or not (
            actor == "desktop" or (actor.startswith("conversation:") and actor != "conversation:")
        ):
            continue  # An autonomous agent acceptance is not an operator decision.
        if (
            not isinstance(applied, dict)
            or applied.get("rebased") is not False
            or applied.get("after_commitment") != current_token
            or not isinstance(before, dict)
        ):
            continue
        instructions = before.get("instructions")
        if (
            not isinstance(instructions, str)
            or instructions == current["instructions"]
            or before != {**current, "instructions": instructions}
        ):
            continue
        before_token = commitment(before)
        proposal_id = row.get("id")
        if (
            not isinstance(proposal_id, str)
            or row.get("base_commitment") != before_token
            or proposal_id != stem
        ):
            continue
        try:
            _path(root, proposal_id)  # Validate the id before composing a journal path.
        except ProposalError:
            continue
        journal = transactions / f"{_transaction_id(proposal_id, current_token)}.json"
        if is_link(journal) or not journal.is_file():
            continue
        completed = _read(journal)
        if (
            completed is not None
            and completed.get("state") == "complete"
            and completed.get("before") == before_token
            and completed.get("after") == current_token
            and completed.get("binding") == {"proposal_id": proposal_id, "actor": actor}
        ):
            yield instructions


#: ``decided_by`` values that are a HUMAN OPERATOR deciding on an operator
#: surface. ``agent:<sid>`` is an autonomous acceptance and ``conversation:<sid>``
#: an approval routed through a conversation's card; :func:`apply` already
#: refuses both for provider-authority fields (routing suggestions), and team
#: authority (roster, slots) is the same class, so neither counts here.
OPERATOR_SURFACE_ACTORS: frozenset[str] = frozenset({"desktop"})


def applied_team_edges(root: Path, team_id: str) -> list[dict[str, Any]]:
    """Every ACCEPTED, actually-applied update of team ``team_id``, oldest first.

    Evidence for a local team binding that follows an operator-approved roster
    change (``network/move_team.py``, "Operator-approved roster changes"),
    never permission to write. The same proof ``_approved_instruction_preimages``
    uses: the proposal names both images and the actor, its commitments match
    the images, and the completed transaction journal ties both commitments to
    that very decision on this device. Raw records only (``get``/
    ``list_proposals`` can import legacy rows). Each edge is
    ``{"id", "before", "after", "decided_by", "decided_at"}``; the caller
    judges ``decided_by`` (see :data:`OPERATOR_SURFACE_ACTORS`).
    """
    transactions = root / "profile-transactions"
    edges = []
    for row in _iter_raw(root, copy=False):
        proposal_id, actor = row.get("id"), row.get("decided_by")
        before, after, applied = row.get("before"), row.get("after"), row.get("applied")
        if (
            row.get("kind") != "team"
            or row.get("operation") != "update"
            or row.get("state") != STATE_ACCEPTED
            or row.get("target_id") != team_id
            or not isinstance(proposal_id, str)
            or not isinstance(actor, str)
            or not isinstance(before, dict)
            or not isinstance(after, dict)
            or not isinstance(applied, dict)
            or applied.get("rebased") is not False
        ):
            continue
        before_token, after_token = commitment(before), commitment(after)
        if (
            row.get("base_commitment") != before_token
            or applied.get("after_commitment") != after_token
        ):
            continue
        try:
            _path(root, proposal_id)  # Validate the id before composing a journal path.
        except ProposalError:
            continue
        journal = transactions / f"{_transaction_id(proposal_id, after_token)}.json"
        if is_link(journal) or not journal.is_file():
            continue
        completed = _read(journal)
        if (
            completed is None
            or completed.get("state") != "complete"
            or completed.get("before") != before_token
            or completed.get("after") != after_token
            or completed.get("binding") != {"proposal_id": proposal_id, "actor": actor}
        ):
            continue
        decided_at = row.get("decided_at")
        edges.append(
            {
                "id": proposal_id,
                "before": clone_json(before),
                "after": clone_json(after),
                "decided_by": actor,
                "decided_at": decided_at if isinstance(decided_at, (int, float)) else 0.0,
            }
        )
    edges.sort(key=lambda edge: (edge["decided_at"], edge["id"]))
    return edges


def definition_changes_since(root: Path, target_id: str, since: float) -> list[str]:
    """Recorded changes to definition ``target_id`` made AFTER ``since``.

    Evidence that a role an operator-approved team change added
    (``network/move_team.py``, "Operator-approved roster changes") is no longer
    the definition the operator saw. Returns the ids of:

    - every proposal for ``target_id`` (any kind) decided after ``since`` that
      took effect (``accepted`` or carrying an ``applied`` block), whoever
      decided it -- an agent's autonomous acceptance included;
    - every ``profile-transactions`` journal written after ``since`` (mtime or
      ctime) that names ``target_id`` -- directly (receipt/revert ``target_id``,
      an edit's ``before_image``) or through the proposal it is bound to. A
      newer journal that cannot be read is named too: unreadable is not proof
      of "unrelated".

    Fail-closed by construction: an over-match only refuses a re-derivation
    (the operator re-attaches with ``/team``); it never grants anything.
    """
    found: list[str] = []
    targets: dict[str, Any] = {}
    for row in _iter_raw(root, copy=False):
        proposal_id = row.get("id")
        if not isinstance(proposal_id, str):
            continue
        targets[proposal_id] = row.get("target_id")
        decided_at = row.get("decided_at")
        if (
            row.get("target_id") == target_id
            and isinstance(decided_at, (int, float))
            and decided_at > since
            and (row.get("state") == STATE_ACCEPTED or isinstance(row.get("applied"), dict))
        ):
            found.append(proposal_id)
    transactions = root / "profile-transactions"
    try:
        journals = sorted(transactions.iterdir()) if transactions.is_dir() else []
    except OSError:
        return [*found, "profile-transactions (unreadable)"]
    # A journal of a proposal already named adds nothing for the reader
    # (review round 3, S3-3): cite the proposal id only.
    named = set(found)
    for path in journals:
        if path.suffix != ".json" or path.stem.rpartition("-")[0] in named:
            continue
        try:
            info = path.lstat()
            if max(info.st_mtime, info.st_ctime) <= since:
                continue
            text = path.read_text(encoding="utf-8")
        except OSError:
            found.append(path.stem)
            continue
        if target_id in text:
            found.append(path.stem)
            continue
        try:
            data = json.loads(text)
        except ValueError:
            found.append(path.stem)
            continue
        binding = data.get("binding") if isinstance(data, dict) else None
        bound = binding.get("proposal_id") if isinstance(binding, dict) else None
        if isinstance(bound, str) and targets.get(bound) == target_id:
            found.append(path.stem)
    return list(dict.fromkeys(found))


def _fold(root: Path, record: dict[str, Any], now: float) -> dict[str, Any]:
    """Presentation fold: expiry by clock, ``stale`` by the live image."""
    folded = dict(record)
    if folded.get("state") == STATE_PENDING and now >= float(folded.get("expires_at") or 0):
        folded["state"] = STATE_EXPIRED
    folded["stale"] = False
    if folded["state"] == STATE_PENDING:
        try:
            current = _snapshot(root, folded["kind"], folded["target_id"])
        except Exception:  # noqa: BLE001 — an unreadable row is stale, never applicable
            logger.debug("profile proposal snapshot failed", exc_info=True)
            folded["stale"] = True
        else:
            folded["stale"] = commitment(current) != folded["base_commitment"]
    return folded


def list_proposals(
    root: Path,
    *,
    state: str | None = STATE_PENDING,
    name: str | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Folded proposals, newest first; imports legacy mesh records lazily."""
    import_legacy(root)
    moment = time.time() if now is None else now
    rows = []
    for row in _iter_raw(root, copy=False):
        # Filter on stored state + clock expiry BEFORE ``_fold`` (which reads the
        # live profile under ``config_write_lock`` per pending row): already
        # decided rows and rows expiring out of the requested window never pay a
        # live profile snapshot.
        stored = row.get("state")
        if stored == STATE_PENDING and moment >= float(row.get("expires_at") or 0):
            folded_state = STATE_EXPIRED
        else:
            folded_state = stored
        if state and folded_state != state:
            continue
        if name and row.get("name") != name:
            continue
        rows.append(_fold(root, clone_json(row), moment))
    rows.sort(key=lambda row: float(row.get("created_at") or 0), reverse=True)
    return rows


def get(root: Path, proposal_id: str, *, now: float | None = None) -> dict[str, Any] | None:
    import_legacy(root)
    record = _read(_path(root, proposal_id))
    if record is None:
        return None
    return _fold(root, record, time.time() if now is None else now)


def stored_record(
    root: Path, proposal_id: str, *, now: float | None = None
) -> dict[str, Any] | None:
    """Raw stored record (clock-expiry only, NO ``_snapshot`` or ``import_legacy``).

    Read-only: for tool/reconcile state checks after a decision, where reading
    the live profile for every id would turn a cheap check into N snapshots.
    """
    try:
        path = _path(root, proposal_id)
    except ProposalError:
        return None
    record = _read(path)
    if record is None:
        return None
    out = dict(record)
    moment = time.time() if now is None else now
    if out.get("state") == STATE_PENDING and moment >= float(out.get("expires_at") or 0):
        out["state"] = STATE_EXPIRED
    return out


def stored_states(
    root: Path, proposal_ids: Iterable[str], *, now: float | None = None
) -> dict[str, str | None]:
    """Map id -> stored state (``None`` when absent) via cheap JSON reads only."""
    moment = time.time() if now is None else now
    states: dict[str, str | None] = {}
    for pid in dict.fromkeys(proposal_ids):
        record = stored_record(root, pid, now=moment)
        states[pid] = str(record["state"]) if record is not None else None
    return states


# --- presentation (the §4 Summary / Detail shapes) -------------------------


def summary(record: dict[str, Any]) -> dict[str, Any]:
    origin = record.get("origin") or {}
    return {
        "id": record["id"],
        "kind": record["kind"],
        "name": record["name"],
        "label": record.get("label") or "",
        "operation": record["operation"],
        "fields": list(record.get("fields") or []),
        "state": record["state"],
        "stale": bool(record.get("stale")),
        "origin": {
            "trust": origin.get("trust") or "agent",
            "session_id": origin.get("session_id") or "",
            "trigger": origin.get("trigger") or "",
        },
        "created_at": record.get("created_at"),
        "expires_at": record.get("expires_at"),
    }


def _display(field: str, value: Any) -> tuple[str, str]:
    if value is None:
        return "", "text"
    if field in _LIST_FIELDS:
        return "\n".join(str(item) for item in value), "list"
    if isinstance(value, str):
        return value, "text"
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False), "json"


def changes(
    before: dict[str, Any] | None,
    after: dict[str, Any],
    fields: Iterable[str],
    kind: str = "",
) -> list[dict[str, Any]]:
    """One display row per changed field; ``after_text`` is what Accept writes.

    For a skill a "field" is a file path and both sides are that file's text
    (``""`` when the file is new), the shape the Agents diff viewer already
    renders for agent/team text fields.
    """
    from local_operator.profile_scope import profile_field_label

    if kind == "skill":
        old_files = (before or {}).get("files") or {}
        new_files = after.get("files") or {}
        return [
            {
                "field": path,
                "label": path,
                "before_text": old_files.get(path, ""),
                "after_text": new_files.get(path, ""),
                "format": "text",
                "after": new_files.get(path),
            }
            for path in fields
        ]
    rows = []
    for field in fields:
        before_text, fmt = _display(field, (before or {}).get(field))
        after_text, fmt_after = _display(field, after.get(field))
        rows.append(
            {
                "field": field,
                "label": _FIELD_LABELS.get(field, profile_field_label(field)),
                "before_text": before_text,
                "after_text": after_text,
                "format": fmt_after if after.get(field) is not None else fmt,
                "after": after.get(field),
            }
        )
    return rows


def detail(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Summary and display rows; a refresh never resets the proposal's base."""
    data = summary(record)
    data["changes"] = changes(
        record.get("before"), record["after"], record.get("fields") or [], record["kind"]
    )
    data["base_commitment"] = record["base_commitment"]
    data["after_commitment"] = record["after_commitment"]
    return data


#: Hard cap on the approval card body. WHY: the card used to carry every
#: changed field's full before → after text, so a team brief of a few KB made
#: the "The agent is asking" card fill the conversation and hide its own
#: answer options. The full diff lives in Agents → <name>; the card only has to
#: say what changes and where to review it.
APPROVAL_CARD_MAX_CHARS = 600
#: Per summary line cap (contract: "truncated to ~80 chars").
_SUMMARY_LINE_MAX_CHARS = 80


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _item_counts(before: list[str], after: list[str]) -> tuple[int, int]:
    """Added/removed counts of an ordered sequence, via a difflib opcode walk."""
    import difflib

    added = removed = 0
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            removed += i2 - i1
        if tag in {"replace", "insert"}:
            added += j2 - j1
    return added, removed


def _json_items(text: str) -> list[str] | None:
    """A JSON list field's items as canonical strings, or ``None`` if not a list.

    WHY: a pretty-printed JSON list re-flows its brackets and trailing commas,
    so adding one tool to ``["a"]`` diffs as ``+3 −1 lines``. Counting items
    says what actually changed.
    """
    if not text:
        return []
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, list):
        return None
    return [json.dumps(item, sort_keys=True, ensure_ascii=False) for item in value]


def summarize_changes(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count what changed per field from :func:`changes` rows.

    ``status`` says how to read ``added``/``removed``:

    - ``lines``: multi-line free text (and newline-joined list fields), counted
      over ``splitlines()`` — the lines the Agents diff viewer shows.
    - ``items``: a JSON list field, counted in list items (see
      :func:`_json_items`).
    - ``whitespace``/``reordered``: both counts are 0 yet the text differs;
      "+0 −0" would read as "nothing changed" on an apply card.
    - ``set``/``cleared``/``changed``: a single-line value on both sides, where
      "+1 −1 lines" says nothing useful about a model or label switch.

    Pure: no I/O, safe to call from any surface.
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        before_lines, after_lines = before.splitlines(), after.splitlines()
        before_items = _json_items(before) if row.get("format") == "json" else None
        after_items = _json_items(after) if before_items is not None else None
        if before_items is not None and after_items is not None:
            added, removed = _item_counts(before_items, after_items)
            status = "items" if added or removed else "reordered"
        else:
            added, removed = _item_counts(before_lines, after_lines)
            scalar = len(before_lines) <= 1 and len(after_lines) <= 1
            if scalar:
                status = "set" if not before else "cleared" if not after else "changed"
            elif added or removed:
                status = "lines"
            else:
                status = "whitespace"
        out.append(
            {
                "field": row.get("field") or "",
                "label": row.get("label") or row.get("field") or "",
                "added": added,
                "removed": removed,
                "status": status,
            }
        )
    return out


_STATUS_TEXT = {"whitespace": "whitespace only", "reordered": "order changed"}


def _counts_text(item: dict[str, Any]) -> str:
    # ``status`` is always one of the str literals set above; typing it as
    # ``str`` (not ``Any``) lets ``.get(status, status)`` resolve to the
    # ``str`` overload instead of ``str | None``.
    status: str = str(item["status"])
    if status in {"lines", "items"}:
        return f"+{item['added']} −{item['removed']} {status}"
    return _STATUS_TEXT.get(status, status)


def summary_line(item: dict[str, Any]) -> str:
    """One ``<label>: +N −M lines`` (or ``<label>: changed``) receipt line."""
    return _clip(f"{item['label']}: {_counts_text(item)}", _SUMMARY_LINE_MAX_CHARS)


#: Cap on the card's ``Changes:`` line (contract line 2).
CHANGES_LINE_MAX_CHARS = 160


def changes_line(items: list[dict[str, Any]]) -> str:
    """Contract line 2: ``Changes: <label> +A −R lines; <label> changed; …``.

    One line, at most :data:`CHANGES_LINE_MAX_CHARS`; fields that do not fit
    collapse into a trailing ``… N more``. local-operator-ui parses this line
    (``Changes: `` prefix, ``; `` separator) to render its own compact
    summary, so keep the shape stable.
    """
    prefix = "Changes: "
    if not items:
        return prefix + "none listed"
    phrases = [_clip(f"{i['label']} {_counts_text(i)}", _SUMMARY_LINE_MAX_CHARS) for i in items]
    kept: list[str] = []
    for index, phrase in enumerate(phrases):
        remaining = len(phrases) - index - 1
        reserve = len(f"; … {remaining} more") if remaining else 0
        candidate = "; ".join([*kept, phrase])
        if len(prefix) + len(candidate) + reserve > CHANGES_LINE_MAX_CHARS:
            kept.append(f"… {len(phrases) - index} more")
            break
        kept.append(phrase)
    return prefix + "; ".join(kept)


def save_changes_line(labels: Iterable[str]) -> str:
    """Line 2 of a DIRECT (non-proposal) save card: ``Changes: a, b, … N more``.

    WHY names only, no ``+N −M`` counts: a direct save carries no before/after
    images — :class:`~local_operator.harness.types.DurableWriteIntent` exposes
    only the changed field/path names and ``summary``, a human-readable prose
    with several producer formats (a unified instructions diff, a replaced
    body, a whole new skill file, ``path: old → new`` edits, ``Remove:``
    lines). Every heuristic that recovered counts from that prose mis-counted
    some shape (PR #3777 R2-1, R2-3, R3-1: bullets read as removals, a ``→``
    inside a new file split into fake old/new halves). The card shows the
    clipped content below this line (:func:`clip_save_detail`), so the
    approver reads the change itself; this line only says what it touches.
    Proposal cards, which do have structured images, keep
    :func:`changes_line`'s counts.

    Same bound as :data:`CHANGES_LINE_MAX_CHARS`; names that do not fit
    collapse into ``… N more``. Duplicate names are listed once, in order.
    """
    prefix = "Changes: "
    names = list(dict.fromkeys(str(label) for label in labels if label))
    if not names:
        return prefix + "(no fields named)"
    phrases = [_clip(name, _SUMMARY_LINE_MAX_CHARS) for name in names]
    kept: list[str] = []
    for index, phrase in enumerate(phrases):
        remaining = len(phrases) - index - 1
        reserve = len(f", … {remaining} more") if remaining else 0
        candidate = ", ".join([*kept, phrase])
        if len(prefix) + len(candidate) + reserve > CHANGES_LINE_MAX_CHARS:
            kept.append(f"… {len(phrases) - index} more")
            break
        kept.append(phrase)
    return prefix + ", ".join(kept)


#: Cap on the change content a DIRECT (non-proposal) save card carries below
#: its summary. WHY it is shown at all: a direct save has no review page —
#: no Agents diff exists for it — so the card is the only
#: place the approver can read what they approve (R2-2); skill create/update
#: from an untrusted run is a proposal now, so this card is mostly a skill
#: DELETE (``remove_paths``) or a host with no proposal store. WHY a cap: an
#: unbounded body was the original "card fills the conversation" report; ask
#: cards are now height-bounded and scroll on every surface, so ~4 KB reads
#: as a scrollable excerpt rather than a layout hazard.
SAVE_DETAIL_MAX_CHARS = 4000


def clip_save_detail(text: str, limit: int = SAVE_DETAIL_MAX_CHARS) -> str:
    """``text`` cut at a line boundary within ``limit`` chars, plus a tail line.

    The tail ``… N more lines not shown`` says how much was dropped, so a
    clipped excerpt is never mistaken for the whole change. A single first
    line longer than ``limit`` is clipped mid-line rather than dropped.
    """
    lines = text.splitlines()
    kept: list[str] = []
    used = 0
    for line in lines:
        cost = len(line) + (1 if kept else 0)
        if used + cost > limit:
            break
        kept.append(line)
        used += cost
    if not kept and lines:
        kept = [_clip(lines[0], limit)]
    hidden = len(lines) - len(kept)
    if hidden:
        kept.append(f"… {hidden} more line{'s' if hidden != 1 else ''} not shown")
    return "\n".join(kept)


def approval_card_text(record: dict[str, Any], rows: Iterable[dict[str, Any]]) -> str:
    """The ACCOUNT_PROFILE_GATE card for one proposal: exactly three lines.

    CONTRACT (shared with local-operator-ui, which parses it; TUI and mobile
    show it raw):

    1. ``Apply proposal <pp_id> to <kind> <name-repr>?`` — the name is
       Python-repr quoted (``'name'``, or ``"name"`` when it holds an
       apostrophe), so the UI links ``/agents?kind=…&name=…&proposal=…`` from
       the text alone and the proposal id stays visible: a spoken
       "apply pp_…" in chat binds by ``proposal_id in text``.
    2. :func:`changes_line` — per-field counts, never before/after text.
    3. ``Origin: <trust>. Review changes in Agents → <name>.``

    The full diff lives in Agents → <name>; the card stays under
    :data:`APPROVAL_CARD_MAX_CHARS` (names are capped at 128 chars).
    """
    head = f"Apply proposal {record['id']} to {record['kind']} {record['name']!r}?"
    origin = (record.get("origin") or {}).get("trust") or "agent"
    tail = _clip(f"Origin: {origin}. Review changes in Agents → {record['name']}.", 200)
    return "\n".join([head, changes_line(summarize_changes(rows)), tail])


def counts(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {"agent": {}, "team": {}, "skill": {}}
    for row in rows:
        bucket = out.setdefault(row["kind"], {})
        bucket[row["name"]] = bucket.get(row["name"], 0) + 1
    return out


# --- decisions -------------------------------------------------------------


def _backup(
    root: Path, record: dict[str, Any], before_image: dict[str, Any], actor: str
) -> tuple[str | None, Path | None]:
    """Write the prior row in the agent/team tool backup format.

    Lands in the FILING session's ``profile-backups`` so ``agent|team
    op=revert backup_id=…`` works from that conversation; falls back to the
    proposals dir when retention already collected the session directory.
    """
    from local_operator.profile_scope import (
        definition_backup_payload,
        save_profile_backup,
    )

    session_id = str((record.get("origin") or {}).get("session_id") or "")
    session_dir = Path(root) / "sessions" / session_id if session_id else None
    if session_dir is None or not session_dir.is_dir():
        session_dir = proposals_dir(root)
    payload = definition_backup_payload(
        root,
        record["kind"],
        record["target_id"],
        authorized_by=f"profile-proposal:{record['id']}:{actor}",
    )
    payload["proposal_id"] = record["id"]
    backup_id = save_profile_backup(str(session_dir), payload)
    return backup_id, session_dir


def _saved_revision(root: Path, kind: str, target_id: str) -> str:
    from local_operator.profile_scope import definition_revision_on_disk

    return definition_revision_on_disk(root, kind, target_id)


def _pending(root: Path, proposal_id: str) -> dict[str, Any]:
    """Pending raw record under the caller's lock (clock expiry only, no snapshot).

    ``apply`` snapshots the live profile itself for CAS right after this, and
    ``reject`` never needs one: folding ``stale`` here paid a second snapshot per
    item on batch applies.
    """
    record = _read(_path(root, proposal_id))
    if record is None:
        raise ProposalError("profile_proposal_not_found", f"no proposal {proposal_id!r}")
    if record.get("state") == STATE_PENDING and time.time() >= float(record.get("expires_at") or 0):
        state = STATE_EXPIRED
    else:
        state = record["state"]
    if state != STATE_PENDING:
        raise ProposalError(
            "profile_proposal_not_pending",
            f"{proposal_id} is {state}; nothing was applied.",
        )
    return record


def apply(
    root: Path,
    proposal_id: str,
    *,
    actor: str,
    edited_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a pending proposal. The CALLER owns the consent decision.

    ``edited_after`` (edit-then-accept) may only replace values of fields the
    proposal already changes. A moved base always refuses: the originating
    conversation must file a fresh proposal. Returns ``{proposal, backup_id,
    backup_path}``; raises :class:`ProposalError` with ``profile_proposal_stale``
    / ``profile_proposal_not_pending`` / ``profile_proposal_invalid``.
    """
    import_legacy(root)
    with definition_lock(root):
        return _apply_locked(root, proposal_id, actor=actor, edited_after=edited_after)


def _apply_locked(
    root: Path,
    proposal_id: str,
    *,
    actor: str,
    edited_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lock-held body of :func:`apply` (caller holds ``definition_lock``)."""
    record = _pending(root, proposal_id)
    kind, target_id = record["kind"], record["target_id"]
    fields = list(record.get("fields") or [])
    fingerprint: str | None = None
    if kind == "skill":
        # Image AND storage CAS token from one read: see ``_skill_read``.
        current, fingerprint = _skill_read(root, target_id)
    else:
        current = _snapshot(root, kind, target_id)
    base = record.get("before")
    after = dict(record["after"])
    if commitment(current) != record["base_commitment"]:
        raise ProposalError(
            "profile_proposal_stale",
            f"{record['name']} changed since this was proposed; nothing was applied. "
            "Ask the originating conversation for a fresh proposal.",
        )
    if edited_after:
        extra = sorted(set(edited_after) - set(fields))
        if extra:
            raise ProposalError(
                "profile_proposal_invalid",
                f"only proposed fields can be edited (not {', '.join(extra)}).",
            )
        if kind == "skill":
            # An edited value replaces that FILE's text; type errors are the
            # image model's (strict str) below, so a non-text edit is a 422.
            after["files"] = {**after["files"], **edited_after}
        else:
            for field, value in edited_after.items():
                after[field] = value
    try:
        after = _validated(kind, after) or {}
    except Exception as exc:  # noqa: BLE001 — pydantic detail is the reason
        raise ProposalError("profile_proposal_invalid", f"invalid edit: {exc}") from exc
    if kind == "skill":
        return _apply_skill(
            root, record, after, fingerprint, actor=actor, edited=bool(edited_after)
        )
    if kind == "agent" and actor.startswith(("agent:", "conversation:")):
        from local_operator.model.suggestion import ROLE_SUGGESTION_FIELDS

        if any((base or {}).get(key) != after.get(key) for key in ROLE_SUGGESTION_FIELDS):
            raise ProposalError(
                "profile_proposal_invalid", "Only the operator can change a routing suggestion."
            )
    if record["operation"] == "create":
        from local_operator.agents import AgentRegistry
        from local_operator.teams import TeamRegistry

        existing = (
            AgentRegistry(root, migrate=False).get_agent_by_name(record["name"])
            if kind == "agent"
            else TeamRegistry(root).get_team_by_name(record["name"])
        )
        if existing is not None and str(existing.id) != target_id:
            raise ProposalError(
                "profile_proposal_stale", f"the name {record['name']!r} is now in use."
            )
    from local_operator.profile_approval import write_image

    backup: dict[str, Any] = {}

    def take_backup(image: Any) -> None:
        if image is not None:
            backup["id"], backup["dir"] = _backup(root, record, image, actor)

    transaction_id = _transaction_id(proposal_id, commitment(after))
    binding = {"proposal_id": proposal_id, "actor": actor}
    # Prepared and executed under the SAME lock hold: the authority for this
    # write is the caller's consent decision (desktop bearer or the session
    # seam), not the journal; the journal only gives crash bookkeeping.
    prepare(
        root,
        transaction_id=transaction_id,
        before=base,
        after=after,
        read=lambda: _snapshot(root, kind, target_id),
        binding=binding,
    )
    transact(
        root,
        transaction_id=transaction_id,
        before=base,
        after=after,
        read=lambda: _snapshot(root, kind, target_id),
        write=lambda image: write_image(root, kind, target_id, image),
        backup=take_backup,
        binding=binding,
    )
    backup_path = None
    if backup.get("id"):
        from local_operator.profile_scope import update_profile_backup

        revision = _saved_revision(root, kind, target_id)
        update_profile_backup(str(backup["dir"]), backup["id"], saved_revision=revision)
        backup_path = str(Path(backup["dir"]) / "profile-backups" / f"{backup['id']}.json")
    revision = _saved_revision(root, kind, target_id)
    now = time.time()
    record.update(
        after=after,
        after_commitment=commitment(after),
        state=STATE_ACCEPTED,
        decided_at=now,
        decided_by=actor,
        applied={
            "backup_id": backup.get("id"),
            "backup_path": backup_path,
            "after_commitment": commitment(after),
            "after_revision": revision,
            "edited": bool(edited_after),
            "rebased": False,
        },
    )
    _durable_json(_path(root, proposal_id), record)
    _audit(root, record, "accepted", actor)
    return {
        "proposal": _fold(root, record, now),
        "backup_id": backup.get("id"),
        "backup_path": backup_path,
    }


def reject(root: Path, proposal_id: str, *, actor: str, note: str | None = None) -> dict[str, Any]:
    """Reject a pending proposal; the profile is untouched (the safe direction)."""
    import_legacy(root)
    with definition_lock(root):
        return _reject_locked(root, proposal_id, actor=actor, note=note)


def _apply_skill(
    root: Path,
    record: dict[str, Any],
    after: dict[str, Any],
    fingerprint: str | None,
    *,
    actor: str,
    edited: bool,
) -> dict[str, Any]:
    """Write an accepted skill proposal through the skill library's ONE write path.

    Called by :func:`apply` under the definition lock after the stale check.
    WHY ``desktop_skill_writes`` and not the definition journal: that module owns
    every skill rule (read-only roots, hub-link baselines, path/size validators)
    and ``ManagedSkillStorage.author`` already journals the swap and keeps the
    previous bytes in ``hub/backups`` — the same backup a direct ``skill`` tool
    edit leaves. ``fingerprint`` (read with the base image) is author's CAS, so a
    Skills-tab save racing this accept is refused, never overwritten.
    """
    from local_operator.hub_sync.identity import LinkError
    from local_operator.hub_sync.skill_document import SkillValidationError
    from local_operator.hub_sync.transactions import TransactionError
    from local_operator.server.utils import desktop_skill_writes as writes

    name = record["target_id"]
    files = [{"path": path, "content": text} for path, text in sorted(after["files"].items())]
    try:
        if fingerprint is None:
            # A create: a read-only root (built-in, external, project) supplying
            # the name would be shadowed for every later session; refuse as the
            # tool's own create does.
            writes.require_unshadowed(root, name)
            result = writes.create(root, name, files=files)
        else:
            result = writes.update(root, name, files, fingerprint)
    except LinkError as exc:
        code = getattr(exc, "code", "")
        if code in {"local-concurrent-edit", "alias-occupied"}:
            raise ProposalError(
                "profile_proposal_stale",
                f"{name} changed since this was proposed; nothing was applied. "
                "Ask the originating conversation for a fresh proposal.",
            ) from exc
        raise ProposalError("profile_proposal_invalid", f"{code}: {exc}") from exc
    except (SkillValidationError, TransactionError) as exc:
        code = getattr(exc, "code", "")
        raise ProposalError("profile_proposal_invalid", f"{code}: {exc}") from exc
    now = time.time()
    record.update(
        after=after,
        after_commitment=commitment(after),
        state=STATE_ACCEPTED,
        decided_at=now,
        decided_by=actor,
        applied={
            # No definition-row backup: the previous bytes are in hub/backups.
            "backup_id": None,
            "backup_path": None,
            "after_commitment": commitment(after),
            "after_revision": result.get("fingerprint"),
            "edited": edited,
            "rebased": False,
        },
    )
    _durable_json(_path(root, record["id"]), record)
    _audit(root, record, "accepted", actor)
    return {
        "proposal": _fold(root, record, now),
        "backup_id": None,
        "backup_path": None,
        "profile": result,
    }


def _reject_locked(
    root: Path, proposal_id: str, *, actor: str, note: str | None = None
) -> dict[str, Any]:
    """Lock-held body of :func:`reject` (caller holds ``definition_lock``)."""
    record = _pending(root, proposal_id)
    record.update(
        state=STATE_REJECTED,
        decided_at=time.time(),
        decided_by=actor,
        note=(note or None) and str(note)[:2000],
    )
    _durable_json(_path(root, proposal_id), record)
    _audit(root, record, "rejected", actor)
    return _fold(root, record, time.time())


def proposal_error_status(code: str) -> int:
    """HTTP status for a ``ProposalError`` code (shared by single and batch routes)."""
    return (
        404
        if code == "profile_proposal_not_found"
        else 409 if code in {"profile_proposal_stale", "profile_proposal_not_pending"} else 422
    )


def mutate_many(
    root: Path,
    decisions: Iterable[Mapping[str, Any]],
    *,
    actor: str,
) -> list[dict[str, Any]]:
    """Apply/reject a batch under ONE ``import_legacy`` and ONE ``definition_lock`` hold.

    Per-item CAS (``base_commitment``), ``_pending`` and field rules are identical
    to :func:`apply` / :func:`reject` — never rebases and never skips staleness.
    Per-item ``ProposalError`` becomes an ``ok: False`` entry so one stale or
    already-decided item never aborts its siblings.
    """
    items = list(decisions)
    results: list[dict[str, Any]] = []
    with _legacy_memo_invalidate(root):
        import_legacy(root)
        with definition_lock(root):
            for item in items:
                pid = str(item["proposal_id"])
                action = str(item["action"])
                try:
                    if action == "accept":
                        applied = _apply_locked(
                            root, pid, actor=actor, edited_after=item.get("after")
                        )
                        record = applied["proposal"]
                        results.append(
                            {
                                "proposal_id": pid,
                                "ok": True,
                                "action": action,
                                "state": record["state"],
                                "proposal": record,
                                "backup_id": applied.get("backup_id"),
                                "backup_path": applied.get("backup_path"),
                            }
                        )
                    elif action == "reject":
                        record = _reject_locked(root, pid, actor=actor, note=item.get("note"))
                        results.append(
                            {
                                "proposal_id": pid,
                                "ok": True,
                                "action": action,
                                "state": record["state"],
                                "proposal": record,
                            }
                        )
                    else:
                        raise ProposalError(
                            "profile_proposal_invalid", f"unknown action {action!r}"
                        )
                except ProposalError as exc:
                    current = stored_record(root, pid)
                    state = str(current["state"]) if current is not None else STATE_PENDING
                    results.append(
                        {
                            "proposal_id": pid,
                            "ok": False,
                            "action": action,
                            "state": state,
                            "error": {
                                "code": exc.code,
                                "message": str(exc),
                                "status": proposal_error_status(exc.code),
                                "fields": list(exc.fields),
                            },
                        }
                    )
    return results


@_contextmanager
def _legacy_memo_invalidate(root: Path):
    yield
    with _LEGACY_MEMO_LOCK:
        _LEGACY_MEMO.pop(str(Path(root).resolve()), None)


# --- legacy mesh records ---------------------------------------------------


def _legacy_fingerprint(root: Path, directory: Path) -> tuple[int, int, int] | None:
    try:
        st = directory.stat()
        count = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith("ap_") and entry.name.endswith(".json"):
                    count += 1
    except OSError:
        return None
    try:
        p_mtime = proposals_dir(root).stat().st_mtime_ns
    except OSError:
        p_mtime = 0
    return (st.st_mtime_ns, count, p_mtime)


def import_legacy(root: Path) -> int:
    """Copy PENDING legacy mesh ``profile_save`` requests into this store.

    Lazy (runs on every list/get) and idempotent, with no one-shot marker on
    purpose: a runtime from the previous generation keeps filing into the mesh
    store until it restarts. Only records still ``requested`` AS A READER SEES
    THEM are imported: mesh expiry is folded on read (``A.presented``), so the
    stored field of a lapsed request still says ``requested`` and reading it raw
    would resurrect an expired request as pending; denied,
    expired, connected and withdrawn records are explicit outcomes and are NEVER
    revived. The mesh record itself is not touched — the mesh listing hides
    the kind (``network.approvals.NON_MESH_KINDS``) and retention prunes it.

    Skips unchanged directories via a process-local fingerprint memo and checks
    already-imported legacy ids against ONE precomputed set (never ``_iter_raw``
    inside the per-candidate loop).
    """
    from local_operator.network import approvals as A

    directory = A.approvals_dir(root)
    if not directory.is_dir():
        return 0
    memo_key = str(Path(root).resolve())
    fingerprint = _legacy_fingerprint(root, directory)
    if fingerprint is not None:
        with _LEGACY_MEMO_LOCK:
            if _LEGACY_MEMO.get(memo_key) == fingerprint:
                return 0
    existing_legacy_ids = {
        legacy_id
        for row in _iter_raw(root, copy=False)
        if (legacy_id := (row.get("origin") or {}).get("legacy_approval_id"))
    }
    imported = 0
    for path in sorted(directory.glob("ap_*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict) or raw.get("kind") != A.KIND_PROFILE_SAVE:
            continue
        if A.presented(raw)["state"] != A.STATE_REQUESTED:
            continue
        legacy_id = raw.get("approval_id")
        if legacy_id and legacy_id in existing_legacy_ids:
            continue
        try:
            what = raw["what"][A.KIND_PROFILE_SAVE]
            from local_operator.profile_approval import ProfileProposal

            # Validates images/commitments; the signature is not required here
            # because a proposal grants nothing until a person accepts it.
            legacy = ProfileProposal.model_validate(what)
        except Exception:  # noqa: BLE001 — leave an invalid record alone, hidden
            logger.warning("legacy profile approval %s is not a valid proposal", path.stem)
            continue
        try:
            file(
                root,
                profile_kind=legacy.profile_kind,
                operation=legacy.operation,
                target_id=legacy.target_id,
                name=legacy.name,
                before=legacy.before,
                after=legacy.after,
                session_id=legacy.session_id,
                tool_call_id=legacy.tool_call_id,
                trust="agent",
                trigger="legacy",
                legacy_approval_id=str(legacy_id or ""),
                created_at=legacy.created_at,
            )
        except ProposalError:
            logger.warning("legacy profile approval %s could not be imported", path.stem)
            continue
        if legacy_id:
            existing_legacy_ids.add(legacy_id)
        imported += 1
    if fingerprint is not None:
        with _LEGACY_MEMO_LOCK:
            if len(_LEGACY_MEMO) > 64:
                _LEGACY_MEMO.clear()
            after_fp = _legacy_fingerprint(root, directory)
            if after_fp is not None:
                _LEGACY_MEMO[memo_key] = after_fp
    return imported


def batch_approval_card_text(records: Iterable[Mapping[str, Any]]) -> str:
    """Multi-proposal ``ACCOUNT_PROFILE_GATE`` card body (one review card for N).

    Line 0 deliberately does NOT match ``approval_card_text``'s single-proposal
    ``Apply proposal <id> to ...`` header (the desktop parses that as one
    proposal). Every bound id still appears verbatim on its own summary line and
    on the gate's ``profile_proposal_ids`` field. Plain text only — model-authored
    strings never go into the header.
    """
    rows = list(records)
    ids = [str(r["id"]) for r in rows]
    head = f"Apply {len(rows)} proposals ({', '.join(ids)})?"
    lines = [head]
    for record in rows:
        change_rows = changes(
            record.get("before"),
            record["after"],
            record.get("fields") or [],
            str(record["kind"]),
        )
        summary_text = changes_line(summarize_changes(change_rows))
        line = f"- {record['id']} {record['kind']} {record['name']!r}: {summary_text}"
        lines.append(_clip(line, 240))
    lines.append(
        "Review in Agents → Waiting for your approval (Approve all / Deny all syncs here)."
    )
    return "\n".join(lines)
