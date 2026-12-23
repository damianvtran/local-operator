"""The human sentences for a move's working set (design §11.2, §12), rendered from keys.

WHY A MODULE OF ITS OWN: the CLI prompt, the CLI receipt and the TUI confirmation
screen show the SAME summary, and the core ``working_set`` block deliberately carries
no English beyond paths and commands (design §3.4) — every sentence is a catalogue key
in ``cli.sessions_move_workset``. One renderer keeps the three surfaces from drifting.

Rendering uses ``render_resolved`` (the language the config resolves at call time),
because the CLI is a one-shot process whose active locale is never moved, and the TUI
calls this from its worker thread with the same resolution.

``carries_files`` decides the wording, never the caller: PR A's owner answers
``False`` ("the move does not bring them yet; they stay on this device"), the transfer
half flips it to ``True`` ("sends its working files there"). A surface that hardcoded
either sentence would lie in one of the two builds.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from local_operator.i18n.keys import cli_sessions_move_workset as _ws
from local_operator.i18n.messages import Msg, render_resolved

#: Reason code → message builder. A code this build does not know renders as the code
#: itself (an older client reading a newer owner's block), never as a blank.
_REASONS = {
    "contended": _ws.reason_contended,
    "outside_home": _ws.reason_outside_home,
    "unmerged": _ws.reason_unmerged,
    "in_progress_operation": _ws.reason_in_progress_operation,
    "submodule": _ws.reason_submodule,
    "lfs": _ws.reason_lfs,
    "history_secret": _ws.reason_history_secret,
    "history_unscannable": _ws.reason_history_unscannable,
    "over_cap": _ws.reason_over_cap,
    "destination_conflict": _ws.reason_destination_conflict,
    "destination_cannot_clone": _ws.reason_destination_cannot_clone,
    "unsupported_by_peer": _ws.reason_unsupported_by_peer,
    "not_transferred": _ws.reason_not_transferred,
    "unsafe_path": _ws.reason_unsafe_path,
    "insufficient_space": _ws.reason_insufficient_space,
    # The transfer half's restore/snapshot outcomes (PR B).
    "primary_absent": _ws.reason_primary_absent,
    "restore_failed": _ws.reason_restore_failed,
    "snapshot_failed": _ws.reason_snapshot_failed,
    # The destination's own policy (security review #4245 S1, S2, S8).
    "restore_path_refused": _ws.reason_restore_path_refused,
    "url_refused": _ws.reason_url_refused,
    "destination_declined": _ws.reason_destination_declined,
    # The destination's import authority and offer bounds (#4245 round 2).
    "import_not_granted": _ws.reason_import_not_granted,
    "too_many_worktrees": _ws.reason_too_many_worktrees,
    "clone_parent_refused": _ws.reason_clone_parent_refused,
    "kept_as_confirmed": _ws.reason_kept_as_confirmed,
    # Decided by the owner before the move (``workset.compute_manifest``).
    "left_by_choice": _ws.reason_left_by_choice,
    "already_merged": _ws.reason_already_merged,
    "ownership_unknown": _ws.reason_ownership_unknown,
}

#: Engine reason codes that share one sentence: the user-facing distinction is "the
#: source could not capture it", "the destination has no repository", or "it arrived
#: but is not restored yet"; the precise code stays in the block for a support read.
_REASON_ALIASES = {
    "unborn_head": "snapshot_failed",
    "bare_repository": "snapshot_failed",
    "artifact_missing": "restore_failed",
    "artifact_corrupt": "restore_failed",
    "invalid_digest": "restore_failed",
    "bundle_unverifiable": "restore_failed",
}

#: How many withheld / left-behind rows a summary prints before it stops listing. The
#: block itself is complete; this only bounds a terminal (a repo with hundreds of
#: secret-shaped fixtures would otherwise scroll the prompt off screen).
_LIST_LIMIT = 20


def _member(block: Mapping[str, Any], key: str) -> dict[str, Any]:
    """``block[key]`` when it is an object, else ``{}`` — a block from an older or
    newer owner may omit or reshape any member, and a summary must still render."""
    value = block.get(key)
    return value if isinstance(value, dict) else {}


#: C0/C1 control characters, DEL and ESC sequences. Stripped from EVERY rendered
#: line (security S3, round 1): paths, remotes, device names and branch names are
#: interpolated from the owner's tree and the mesh, and a ``\x1b[2K\r\x1b[1A``
#: inside one rewrote the lines above the CLI's y/N prompt.
_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b.?|[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean(text: str) -> str:
    """``text`` without terminal control characters or escape sequences."""
    return _CONTROL.sub("", str(text))


def _t(message: Msg) -> str:
    return clean(render_resolved(message))


#: ``workset.GIT_FAILURE_CAUSES`` -> the sentence naming git's error class (U6).
_CAUSES = {
    "not_a_repository": _ws.cause_not_a_repository,
    "dubious_ownership": _ws.cause_dubious_ownership,
    "index_corrupt": _ws.cause_index_corrupt,
    "object_corrupt": _ws.cause_object_corrupt,
    "git_missing": _ws.cause_git_missing,
    "timeout": _ws.cause_timeout,
    "git_error": _ws.cause_git_error,
}


def _size(count: int) -> str:
    from local_operator.i18n import resolve
    from local_operator.i18n.format import format_bytes

    return format_bytes(int(count), resolve.resolve_language())


def reason_text(code: str) -> str:
    builder = _REASONS.get(code) or _REASONS.get(_REASON_ALIASES.get(code, ""))
    return _t(builder()) if builder is not None else code


def known_reason(code: str) -> bool:
    """Is ``code`` one this build renders through its closed table? (a peer's reason
    survives on the source's offload receipt only then — ``workset_move.source_receipt``)"""
    return code in _REASONS or code in _REASON_ALIASES


def device_label(block: Mapping[str, Any], fallback: str = "") -> str:
    destination = _member(block, "destination")
    return str(destination.get("name") or destination.get("device_id") or fallback)


def source_label(block: Mapping[str, Any], fallback: str = "") -> str:
    """The device that KEEPS the files (the owner). Never "this device": a recall's
    surfaces run on the destination, where that phrase names the wrong machine."""
    source = _member(block, "source")
    return str(source.get("name") or source.get("device_id") or fallback)


def _count(value: Any) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _counted(path: str, files: int, commits: int) -> str:
    """``<path>  (uncommitted files: N, commits on no remote: M)``."""
    counts = _t(_ws.unsaved_counts(files=str(files), commits=str(commits)))
    return f"{clean(path)}  ({counts})"


def _row_unsaved(row: Mapping[str, Any]) -> tuple[int, int]:
    files = sum(_count(row.get(k)) for k in ("staged", "unstaged", "untracked"))
    return files, _count(row.get("unpushed_commits"))


def unclear_rows(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The rows a person must take or leave (``workset.Manifest.unclear``)."""
    return [
        row
        for row in block.get("worktrees") or []
        if isinstance(row, dict) and row.get("state") == "unclear"
    ]


def _unclear_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    rows = unclear_rows(block)
    if not rows:
        return []
    # NEVER CUT: the move waits for an answer about every one of these.
    named = ["    " + _counted(str(row.get("path") or ""), *_row_unsaved(row)) for row in rows]
    return ["  " + _t(_ws.unclear_lead(source=source)), *named, "  " + _t(_ws.unclear_how())]


def _mentioned_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """Folders the conversation only mentions: those with unsaved work first, by name."""
    work = [item for item in block.get("mentioned_work") or [] if isinstance(item, dict)]
    out: list[str] = []
    if work:
        out.append("  " + _t(_ws.mentioned_unsaved(source=source)))
        for item in work:
            path = str(item.get("path") or "")
            if item.get("checked") is False:
                out.append("    " + _t(_ws.mentioned_unchecked(path=path)))
            else:
                counts = _count(item.get("dirty_files")), _count(item.get("unpushed_commits"))
                out.append("    " + _counted(path, *counts))
    else:
        out.extend(_named_lines(block, source=source))
        if block.get("mentioned_unsaved") is True:
            # Shown on ANOTHER device: the owner says that there is some, not which.
            out.append("  " + _t(_ws.mentioned_unsaved_elsewhere(source=source)))
    told = {str(item.get("path") or "") for item in work}
    told.update(str(p) for p in block.get("named_unsaved") or [])
    rest = [path for path in _mentioned(block) if path not in told]
    if rest:
        out.append("  " + _t(_ws.mentioned(paths=", ".join(rest[:_LIST_LIMIT]))))
    return out


def _withheld_line(item: Mapping[str, Any]) -> str:
    """One withheld file and why: the preview's list and the receipt's say the same."""
    path, why = str(item.get("path") or ""), str(item.get("why") or "")
    if why.endswith("unscannable"):
        return _t(_ws.withheld_unscannable(path=path))
    if why.startswith("history_"):
        return _t(_ws.withheld_history(path=path))
    return _t(_ws.withheld_secret(path=path))


def _only_here_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """Stashes and side branches of the repositories in this move (``RepoLeftover``)."""
    out: list[str] = []
    for item in block.get("only_here") or []:
        if not isinstance(item, dict):
            continue
        repo, stashes = str(item.get("repo") or ""), _count(item.get("stashes"))
        if stashes:
            out.append("  " + _t(_ws.stashes_stay(repo=repo, source=source, count=str(stashes))))
        branches = [str(b) for b in item.get("branches") or []]
        if branches:
            shown = ", ".join(branches[:_LIST_LIMIT])
            out.append("  " + _t(_ws.branches_stay(repo=repo, source=source, branches=shown)))
        if len(branches) > _LIST_LIMIT:
            out.append("    " + _t(_ws.branches_more(count=str(len(branches) - _LIST_LIMIT))))
    return out


def _named_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """The folders the session's commands name that hold unsaved work, without counts:
    those never leave the device that owns them."""
    named = [str(p) for p in block.get("named_unsaved") or []]
    if not named:
        return []
    head = "  " + _t(_ws.mentioned_unsaved(source=source))
    return [head, *("    " + clean(path) for path in named)]


def withheld_lines(block: Mapping[str, Any]) -> list[str]:
    """Files the move leaves out because they look like secrets, or cannot be checked for
    them, and how many more."""
    excluded = [item for item in block.get("excluded") or [] if isinstance(item, dict)]
    # Files missing from a folder that DOES travel come first: the list is cut, and in a
    # folder that stays here nothing is lost.
    travels = tuple(
        str(row.get("path") or "") + "/"
        for row in block.get("worktrees") or []
        if isinstance(row, dict) and row.get("state") in ("planned", "unclear")
    )
    excluded.sort(key=lambda item: not str(item.get("path") or "").startswith(travels))
    out = []
    out.extend("  " + _withheld_line(item) for item in excluded[:_LIST_LIMIT])
    if len(excluded) > _LIST_LIMIT:
        out.append("  " + _t(_ws.withheld_more(count=str(len(excluded) - _LIST_LIMIT))))
    return out


def _stopped_lines(block: Mapping[str, Any], *, device: str) -> list[str]:
    """What a refusal says when its block is not a manifest but the reason itself."""
    state, source = str(block.get("state") or ""), source_label(block, "?")
    if state == "subagents_stay":
        count = str(_count(block.get("subagents")))
        return [_t(_ws.subagents_stay(source=source, count=count))]
    if state == "owner_outdated":
        return [_t(_ws.owner_outdated(device=source))]
    if state == "still_running":
        session = str(block.get("session_id") or "")
        return [_t(_ws.still_running(device=device, session=session))]
    if state != "cannot_send":
        return []
    # NEVER CUT: these are the folders the preview promised and the move could not send.
    rows = [
        "    "
        + _t(
            _ws.worktree_left(
                path=str(item.get("path") or ""),
                source=source,
                reason=reason_text(str(item.get("reason") or "")),
            )
        )
        for item in block.get("folders") or []
        if isinstance(item, dict)
    ]
    return [
        _t(_ws.cannot_send(device=device, source=source)),
        *rows,
        _t(_ws.cannot_send_how(source=source)),
    ]


def summary_lines(
    block: Mapping[str, Any],
    *,
    session: str,
    device: str = "",
    without_button: str = "",
    advice: bool = True,
) -> list[str]:
    """The confirmation summary: warning, counts, one line per worktree, withheld
    files, what is never copied, and the closing advice (design §11.2 text shape).

    ``without_button`` is the label of a "Move without the working files" control the
    surface shows next to this text (the TUI card). With it, the ``unknown`` and
    ``unsupported`` summaries point at that control instead of telling the user to
    re-run with ``--without-working-set`` (review U12, round 2): a flag is the CLI's
    way forward, and the card has a button for it.
    """
    stopped = _stopped_lines(block, device=device_label(block, device))
    if stopped:
        return stopped
    subagents = _count(block.get("subagents"))
    if subagents:
        # FIRST, and whatever else the block says: the move is refused over these
        # (``mobility._subagents_stay``), so nothing below it can happen yet.
        rest = {key: value for key, value in block.items() if key != "subagents"}
        stay = _ws.subagents_stay(source=source_label(block, "?"), count=str(subagents))
        return [
            _t(stay),
            *summary_lines(
                rest, session=session, device=device, without_button=without_button, advice=advice
            ),
        ]
    state = str(block.get("state") or "")
    label = device_label(block, device)
    keeper = source_label(block, "?")
    if state == "unknown" and _member(block, "failure").get("cause") == "transcript_unreadable":
        # Not a repository problem, so no ``git status`` advice.
        return [_t(_ws.unknown_transcript(source=keeper))]
    if state == "unknown":
        failure = _member(block, "failure")
        repo = str(failure.get("repo") or "?")
        cause = _CAUSES.get(str(failure.get("cause") or ""), _ws.cause_git_error)
        # No internal ``step`` (review U6): git's reason class and the command that
        # shows it are what a person can act on.
        lead = (
            _ws.unknown_card(source=keeper, repo=repo, button=without_button)
            if without_button
            else _ws.unknown(source=keeper, repo=repo)
        )
        return [_t(lead), "  " + _t(_ws.unknown_cause(cause=_t(cause()), repo=repo))]
    if state == "unsupported" and _member(block, "update_device").get("role") == "destination":
        # The DESTINATION dropped the consent on its way (review R3): only updating it
        # helps, so the copy names it and offers no flag.
        peer = _member(block, "update_device")
        return [_t(_ws.unsupported_destination(device=str(peer.get("name") or label)))]
    if state == "unsupported":
        owner = _member(block, "owner")
        who = str(owner.get("name") or owner.get("device_id") or label)
        if without_button:
            return [_t(_ws.unsupported_card(device=who, button=without_button))]
        return [_t(_ws.unsupported(device=who))]
    worktrees = [row for row in block.get("worktrees") or [] if isinstance(row, dict)]
    mentioned = [str(p) for p in block.get("mentioned") or [] if isinstance(p, str)]
    if not worktrees and block.get("cwd_known") is False and mentioned:
        # THE CWD GAP (``workset.Manifest.cwd_gap``): no record says where this
        # conversation worked, so "only mentioned" is not a safe reading of these
        # folders and the move asks. Nothing is planned (the mention rule), so the
        # sentence says they stay, and why, instead of "No working files".
        lines = [_t(_ws.cwd_unknown(source=keeper, paths=", ".join(mentioned[:_LIST_LIMIT])))]
        lines.extend(_only_here_lines(block, source=keeper))
        if advice:
            lines.append(_t(_ws.cwd_unknown_advice(source=keeper, device=label)))
        return lines
    if not worktrees:
        # NEVER "NO WORKING FILES" OVER A FOLDER WITH UNSAVED WORK (live moves,
        # 2026-12-23): that sentence is what let a person move away from it.
        stays = _only_here_lines(block, source=keeper)
        listed = bool(stays or block.get("mentioned_work") or block.get("named_unsaved"))
        unsaved = listed or block.get("mentioned_unsaved") is True
        lines = [_t(_ws.none_of_its_own() if unsaved else _ws.none())]
        if listed:
            lines.append(_t(_ws.check_below()))
        lines.extend(stays)
        lines.extend(_mentioned_lines(block, source=keeper))
        return lines
    sends = bool(block.get("carries_files"))
    totals = _member(block, "totals")
    lines = [
        _t(
            _ws.warning_sends(session=session, device=label)
            if sends
            else _ws.warning_stays(session=session, device=label, source=keeper)
        )
    ]
    # THE COUNTS ARE THE PLANNED ROWS', the same definition as the block's ``totals``
    # that the JSON and the desktop dialog read (QA round 1, Q-1): a row already
    # ``left_behind`` (a history secret, a contended tree) is listed on its own line
    # below with its reason, never folded into the numbers.
    planned = [row for row in worktrees if row.get("state") == "planned"]
    if planned:
        lines.append(
            "  "
            + _t(
                _ws.brings_summary(
                    worktrees=len(planned),
                    commits=sum(int(row.get("unpushed_commits") or 0) for row in planned),
                    files=sum(
                        int(row.get("staged") or 0)
                        + int(row.get("unstaged") or 0)
                        + int(row.get("untracked") or 0)
                        for row in planned
                    ),
                    size=_size(int(totals.get("bytes") or 0)),
                )
            )
        )
    # ONE PROBE ANSWER PER REMOTE (review U7, round 1): three worktrees of one
    # repository printed the same cannot-fetch / HTTPS / remedy triple three times,
    # which was most of what pushed the TUI card's controls off screen. The answer is
    # per remote by construction (``workset_probe.probe_request``), so it is printed
    # under the first worktree that uses that remote.
    probed: set[str] = set()
    for row in worktrees:
        path = str(row.get("path") or "")
        if row.get("state") == "unclear":
            continue  # listed together, with what to do about them, by _unclear_lines
        if row.get("state") == "left_behind":
            lines.append(
                "    "
                + _t(
                    _ws.worktree_left(
                        path=path,
                        source=keeper,
                        reason=reason_text(str(row.get("reason") or "")),
                    )
                )
            )
            files, commits = _row_unsaved(row)
            if files or commits:
                counts = _ws.unsaved_counts(files=str(files), commits=str(commits))
                lines.append("      " + _t(counts))
            continue
        lines.append(
            "    "
            + _t(
                _ws.worktree_line(
                    path=path,
                    branch=str(row.get("branch") or "HEAD"),
                    unpushed=str(int(row.get("unpushed_commits") or 0)),
                    staged=str(int(row.get("staged") or 0)),
                    unstaged=str(int(row.get("unstaged") or 0)),
                    untracked=str(int(row.get("untracked") or 0)),
                )
            )
        )
        remote = str(row.get("remote_url") or "")
        if remote in probed:
            continue
        probed.add(remote)
        lines.extend("      " + text for text in probe_row_lines(row, device=label))
    lines.extend(_unclear_lines(block, source=keeper))
    lines.extend(withheld_lines(block))
    lines.extend(_only_here_lines(block, source=keeper))
    left = [item for item in block.get("left_behind") or [] if isinstance(item, dict)]
    for item in left[:_LIST_LIMIT]:
        recipe = _member(item, "recipe")
        command = str(recipe.get("run") or "")
        if command:
            lines.append(
                "  " + _t(_ws.leaves_behind(path=str(item.get("path") or ""), command=command))
            )
    lines.extend("  " + text for text in probe_block_lines(block, device=label))
    lines.extend(_mentioned_lines(block, source=keeper))
    if not advice:
        # ``advice=False``: the CLI's agent-shell refusal (UX U2, #4380) lists what
        # WOULD be sent for the agent to relay, but "Only continue if…" invites a
        # continuation that is the operator's to make, not the reader's.
        return lines
    lines.append(
        _t(
            _ws.advice_sends(device=label)
            if sends
            else _ws.advice_stays(source=keeper, device=label)
        )
    )
    return lines


#: ``clone_check`` -> the sentence for a row the destination could not use. ``ok``,
#: ``no_remote`` and the unprobed default say nothing; ``unknown_destination`` is said
#: once for the block (``probe_block_lines``), never per row.
_CLONE_CHECKS = {
    "destination_cannot_fetch": _ws.probe_cannot_fetch,
    "destination_cannot_push": _ws.probe_cannot_push,
    "destination_cannot_clone": _ws.probe_cannot_clone,
}


#: ``clone_detail`` codes that mean "refused by the destination's address policy".
_POLICY_DETAILS = frozenset({"host_refused", "url_refused"})


def probe_row_lines(row: Mapping[str, Any], *, device: str) -> list[str]:
    """The destination's answer for one worktree (``workset_probe.apply_probe``):
    what it cannot do with the remote, the offered HTTPS spelling, the exact remedy."""
    out: list[str] = []
    remote = str(row.get("remote_url") or "")
    builder = _CLONE_CHECKS.get(str(row.get("clone_check") or ""))
    if str(row.get("clone_detail") or "") in _POLICY_DETAILS:
        # QA Q6 (#4245): a host the destination's policy refuses is not a missing
        # credential; "cannot fetch with its own access" sent people to share one.
        builder = _ws.probe_refused_by_policy
    if builder is not None:
        out.append(_t(builder(device=device, remote=remote)))
    rewrite = _member(row, "https_rewrite")
    if rewrite.get("url"):
        out.append(_t(_ws.probe_https_rewrite(device=device, url=str(rewrite["url"]))))
    remedy = _member(row, "remedy")
    if remedy.get("command"):
        out.append(_t(_ws.probe_remedy(device=device, command=str(remedy["command"]))))
    return out


def probe_block_lines(block: Mapping[str, Any], *, device: str) -> list[str]:
    """Block-level destination warnings, all warn-only: the probe could not be asked,
    toolchains the destination lacks, Team Bridge enrolment the session needs."""
    probe = _member(block, "destination_probe")
    state = str(probe.get("state") or "")
    # FIRST, because it decides whether anything else here matters: the destination
    # has not granted this device ``workset_import``, so the files stay here. The
    # command was built on THIS device from ids (``mobility._probe_destination``).
    grant = _member(block, "import")
    remedy = str(grant.get("remedy") or "")
    lead = (
        [_t(_ws.import_not_granted(device=device, command=remedy))]
        if grant.get("granted") is False and remedy
        else []
    )
    if state == "unknown_destination":
        return [*lead, _t(_ws.probe_unknown(device=device))]
    out: list[str] = list(lead)
    if state == "answered":
        # WHAT THE DESTINATION WAS TOLD (security S6, round 2): the probe runs during
        # the dry run, before the user has decided to trust the destination, so the
        # summary says that it was asked and what it was sent (``probe_request``).
        out.append(_t(_ws.probe_asked(device=device)))
    tools = [str(tool) for tool in probe.get("missing_tools") or [] if isinstance(tool, str)]
    if tools:
        out.append(_t(_ws.prereq_missing_tools(device=device, tools=", ".join(tools))))
    bridge = _member(probe, "team_bridge")
    if bridge.get("needed") and not bridge.get("enrolled"):
        out.append(_t(_ws.prereq_team_bridge(device=device)))
    return out


def prompt_text(block: Mapping[str, Any], *, session: str, device: str = "") -> str:
    label = device_label(block, device)
    if block.get("carries_files"):
        return _t(_ws.prompt_sends(device=label))
    return _t(_ws.prompt_stays(session=session, device=label, source=source_label(block, "?")))


def cwd_gap(block: Mapping[str, Any]) -> bool:
    """Whether ``block`` is the CWD GAP (``workset.Manifest.cwd_gap`` with nothing
    planned): no record says where the conversation worked, and it mentions folders
    that stay. Read from the block's own fields so every surface agrees."""
    worktrees = [row for row in block.get("worktrees") or [] if isinstance(row, dict)]
    return not worktrees and block.get("cwd_known") is False and bool(_mentioned(block))


def _mentioned(block: Mapping[str, Any]) -> list[str]:
    return [str(p) for p in block.get("mentioned") or [] if isinstance(p, str)]


def receipt_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """What the receipt says about the working set after the move. ``source`` is the
    device the files came from or stayed on (the move's ``from_device`` name).

    THE LIST, NOT ONLY THE COUNT (QA round 1, Q-2): with ``--yes`` or a passed digest
    no prompt was shown, so the receipt is the only place a text-mode user learns
    WHICH worktrees, withheld files and dependency trees stayed. The headline is
    followed by the same row lines the confirmation summary prints."""
    subagents = _count(block.get("subagents"))
    if subagents:
        rest = {key: value for key, value in block.items() if key != "subagents"}
        note = _ws.receipt_subagents_stay(source=source_label(block, source), count=str(subagents))
        return [_t(note), *receipt_lines(rest, source=source)]
    keeper = source_label(block, source)
    stays = [*_only_here_lines(block, source=keeper), *_named_lines(block, source=keeper)]
    if stays:
        # Beside whatever the files did: a receipt is the lasting record of what is not in
        # the new place. With no worktree at all these lines are the whole of it.
        rest = {k: v for k, v in block.items() if k not in ("only_here", "named_unsaved")}
        rows = block.get("worktrees") or cwd_gap(block) or block.get("consent") == "without"
        return [*(receipt_lines(rest, source=source) if rows else []), *stays]
    if block.get("side") == "source":
        # THE OFFLOAD'S INVITER (the source) reports the destination's answer from
        # the source's side: "went to <dest>", never "arrived here".
        return _source_side_lines(block, source=source_label(block, source))
    if block.get("transferred") is True:
        return _transferred_lines(block, source=source_label(block, source))
    if block.get("transferred") is not False:
        return []
    consent = str(block.get("consent") or "")
    keeper = source_label(block, source)
    if cwd_gap(block) and consent != "without":
        # THE RECEIPT NAMES THE FOLDERS THAT STAYED (UX #4403, U2/U8; review R1-m2).
        # In the gap nothing was planned, so the count below would print "0 worktrees
        # stay" and list nothing — in exactly the case this receipt is the lasting
        # record for. ``--without-working-set`` keeps its own line: the user already
        # chose "leave whatever is there".
        paths = ", ".join(_mentioned(block)[:_LIST_LIMIT])
        if block.get("mode") == "keep" or consent == "not_applicable_keep":
            return [
                _t(
                    _ws.receipt_keep_cwd_unknown(
                        device=device_label(block), source=keeper, paths=paths
                    )
                )
            ]
        return [_t(_ws.receipt_cwd_unknown(source=keeper, paths=paths))]
    if consent == "not_applicable_keep":
        head = _t(_ws.receipt_keep(device=device_label(block), source=keeper))
    elif consent == "without":
        head = _t(_ws.receipt_without(device=source))
    else:
        count = sum(
            1
            for row in block.get("worktrees") or []
            if isinstance(row, dict) and row.get("state") == "left_behind"
        )
        head = _t(_ws.receipt_not_transferred(count=count, device=source))
    return [head, *_stayed_lines(block, source=keeper)]


def _stayed_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """One indented line per worktree, withheld file and dependency tree that stayed."""
    out: list[str] = []
    for row in block.get("worktrees") or []:
        if not isinstance(row, dict):
            continue
        out.append(
            "  "
            + _t(
                _ws.worktree_left(
                    path=str(row.get("path") or ""),
                    source=source,
                    reason=reason_text(str(row.get("reason") or "not_transferred")),
                )
            )
        )
    out.extend(withheld_lines(block))
    for item in [i for i in block.get("left_behind") or [] if isinstance(i, dict)][:_LIST_LIMIT]:
        command = str(_member(item, "recipe").get("run") or "")
        if command:
            out.append(
                "  " + _t(_ws.leaves_behind(path=str(item.get("path") or ""), command=command))
            )
    return out


def _source_side_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """The SOURCE's receipt of an offload that carried its working set (#4245): what
    the destination said it received, or — with no answer — that the outcome is
    unknown and where to check. Never "stayed" for a row this device sent: it
    committed, so the files may well be on the destination."""
    device = device_label(block, "?")
    rows = [r for r in block.get("worktrees") or [] if isinstance(r, dict)]
    if block.get("transferred") is not True:
        return [_t(_ws.receipt_sent_unknown(device=device))]
    sent = [r for r in rows if r.get("state") in ("transferred", "restored", "pending_restore")]
    unknown = [r for r in rows if r.get("state") == "outcome_unknown"]
    left = [r for r in rows if r.get("state") == "left_behind"]
    if sent:
        lines = [_t(_ws.receipt_sent(device=device, count=len(sent)))]
    elif unknown:
        # Nothing confirmed received, some rows unanswered: the unknown headline alone.
        lines = []
    else:
        # Review round 3, m1: with nothing sent the "received there" headline read
        # "0 worktrees received there"; every row stayed, so say that (existing copy).
        lines = [_t(_ws.receipt_not_transferred(count=len(left), device=source))]
    for row in sent[:_LIST_LIMIT]:
        path = str(row.get("path") or "")
        lines.append("  " + _t(_ws.receipt_sent_row(path=path, device=device)))
    if unknown:
        lines.append(_t(_ws.receipt_sent_unknown(device=device)))
    for row in left[:_LIST_LIMIT]:
        lines.append(
            "  "
            + _t(
                _ws.receipt_left_row(
                    path=str(row.get("path") or ""),
                    source=source,
                    reason=reason_text(str(row.get("reason") or "")),
                )
            )
        )
    return lines


def _transferred_lines(block: Mapping[str, Any], *, source: str) -> list[str]:
    """The receipt of a move that CARRIED its working set (PR B): what was restored and
    where, what is still waiting, what stayed on the source and why, and the dependency
    recipes to run (listed, never run — design §9). One line per fact, so a user who
    reads only the receipt knows exactly which work is on which device."""
    rows = [r for r in block.get("worktrees") or [] if isinstance(r, dict)]
    restored = [r for r in rows if r.get("state") == "restored"]
    pending = [r for r in rows if r.get("state") == "pending_restore"]
    left = [r for r in rows if r.get("state") == "left_behind"]
    lines = [_t(_ws.receipt_transferred(source=source, count=len(restored)))]
    for row in restored[:_LIST_LIMIT]:
        lines.append(
            _t(
                _ws.receipt_restored_row(
                    path=str(row.get("path") or ""),
                    dest=str(row.get("dest_path") or row.get("path") or ""),
                )
            )
        )
        moved = row.get("branch_moved")
        if isinstance(moved, (list, tuple)) and len(moved) == 3:
            # S3: an existing branch that moved is always said, from -> to.
            lines.append(
                _t(
                    _ws.receipt_branch_moved(
                        branch=str(moved[0]), old=str(moved[1])[:12], new=str(moved[2])[:12]
                    )
                )
            )
        for recipe in (row.get("recipes") or [])[:_LIST_LIMIT]:
            if isinstance(recipe, dict) and recipe.get("run"):
                lines.append(
                    _t(_ws.receipt_recipe(cwd=str(recipe.get("cwd") or ""), run=str(recipe["run"])))
                )
    if pending:
        lines.append(_t(_ws.receipt_pending(count=len(pending), source=source)))
    for row in left[:_LIST_LIMIT]:
        lines.append(
            _t(
                _ws.receipt_left_row(
                    path=str(row.get("path") or ""),
                    source=source,
                    reason=reason_text(str(row.get("reason") or "")),
                )
            )
        )
    for note in (block.get("notes") or [])[:_LIST_LIMIT]:
        lines.append(_t(_ws.receipt_rewrite(detail=str(note))))
    return lines
