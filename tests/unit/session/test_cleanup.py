"""The session cleanup policy: OFF does nothing, ON obeys every hard guard,
and every removal is recorded.

These are mostly NEGATIVE controls, because the asymmetry is total: a kept
directory costs disk, a removed one costs somebody their conversation. The
first test is the one the incident demands — every limit set to its most
aggressive value, fifty sessions, ``enabled: false``, fifty remain.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.config import ConfigManager
from local_operator.session import cleanup
from local_operator.session.cleanup import (
    CLEANUP_LOG_NAME,
    STORE_MARKER_NAME,
    CleanupPolicy,
    cleanup_from_config,
    mark_store,
    policy_from_config,
    remove_session_dir,
    run_cleanup,
)
from local_operator.session.retention import LIVE_MARKER_NAME, session_activity

DAY = 86400.0
NOW = time.time()


def _session(
    root: Path,
    name: str,
    *,
    transcript: bool = True,
    age_days: float = 30.0,
    size: int = 100,
) -> Path:
    directory = root / "sessions" / name
    directory.mkdir(parents=True, exist_ok=True)
    stamp = NOW - age_days * DAY
    if transcript:
        (directory / "transcript.jsonl").write_text("x" * size, encoding="utf-8")
        os.utime(directory / "transcript.jsonl", (stamp, stamp))
    os.utime(directory, (stamp, stamp))
    return directory


def _store(
    root: Path,
    count: int,
    *,
    transcript: bool = True,
    size: int = 100,
    age_days: float | None = None,
) -> list[Path]:
    """``count`` marked sessions, ``s000`` oldest. With ``age_days`` unset the
    ages are distinct (``count+1`` .. ``2`` days) so activity order is total."""
    mark_store(root / "sessions")
    made = []
    for index in range(count):
        age = age_days if age_days is not None else count - index + 1
        made.append(_session(root, f"s{index:03d}", transcript=transcript, age_days=age, size=size))
    return made


def _names(root: Path) -> set[str]:
    return {p.name for p in (root / "sessions").iterdir() if p.is_dir()}


AGGRESSIVE = CleanupPolicy(
    enabled=False,
    max_sessions=1,
    max_inactive_days=1,
    max_total_bytes=1,
    remove_empty=True,
)


# ---------------------------------------------------------------------------
# OFF means off
# ---------------------------------------------------------------------------


def test_disabled_policy_removes_nothing_whatever_the_limits(tmp_path: Path) -> None:
    _store(tmp_path, 25, transcript=True)
    for index in range(25):
        _session(tmp_path, f"empty{index:02d}", transcript=False, age_days=400)
    assert len(_names(tmp_path)) == 50

    result = run_cleanup(tmp_path, AGGRESSIVE, now=NOW)

    assert result.skipped == "disabled"
    assert result.removed == [] and result.chosen == []
    assert len(_names(tmp_path)) == 50
    assert not (tmp_path / "sessions" / CLEANUP_LOG_NAME).exists()


def test_cleanup_from_config_with_default_config_does_nothing(tmp_path: Path) -> None:
    """The startup entry point on a fresh config: five reads, no listing."""
    _store(tmp_path, 50, transcript=False, age_days=400)
    manager = ConfigManager(tmp_path)
    result = cleanup_from_config(manager, tmp_path)
    assert result.skipped == "disabled"
    assert result.scanned == 0
    assert len(_names(tmp_path)) == 50


def test_cleanup_from_config_ignores_limits_when_enabled_is_false(tmp_path: Path) -> None:
    _store(tmp_path, 50, transcript=False, age_days=400)
    manager = ConfigManager(tmp_path)
    manager.update_config(
        {
            "session": {
                "cleanup": {
                    "enabled": False,
                    "max_sessions": 1,
                    "max_inactive_days": 1,
                    "max_total_bytes": 1,
                    "remove_empty": True,
                }
            }
        }
    )
    assert cleanup_from_config(ConfigManager(tmp_path), tmp_path).skipped == "disabled"
    assert len(_names(tmp_path)) == 50


def test_enabled_with_no_limits_removes_nothing(tmp_path: Path) -> None:
    _store(tmp_path, 20, transcript=False, age_days=400)
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True), now=NOW)
    assert result.skipped == "no limits configured"
    assert len(_names(tmp_path)) == 20


# ---------------------------------------------------------------------------
# Reading the policy through the SAME path settings_io writes
# ---------------------------------------------------------------------------


def test_policy_is_read_through_the_nested_path(tmp_path: Path) -> None:
    """The #576 bug: the toggle was written nested and read flat. The policy
    reader walks the nested path, so a value written by ``settings_io`` is
    the value the consumer sees."""
    from local_operator import settings_io

    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["session.cleanup.enabled"], True)
    settings_io.write_setting(manager, settings_io.BY_KEY["session.cleanup.max_sessions"], 7)
    policy = policy_from_config(ConfigManager(tmp_path))
    assert policy.enabled is True
    assert policy.max_sessions == 7


def test_a_flat_dotted_key_is_not_honoured(tmp_path: Path) -> None:
    """A stray ``"session.cleanup.enabled": true`` at the top level (the shape
    of the old bug) must not enable anything.

    Seeded straight into the mapping rather than through ``update_config``, which
    now REFUSES a dotted key: it is the second whole-snapshot writer, and the
    inert literal it used to accept was #1920 verbatim. The stray key this
    asserts about is one that arrives from a hand-edited ``config.yml`` or a file
    written by an older build, so seeding the mapping is the way the reader
    really meets it — and it keeps the property under test (the READER ignores a
    flat key) pinned rather than the writer's tolerance of one.
    """
    manager = ConfigManager(tmp_path)
    manager.config.set_value("session.cleanup.enabled", True)
    manager.config.set_value("session.cleanup.remove_empty", True)
    manager._write_config(vars(manager.config))
    assert policy_from_config(ConfigManager(tmp_path)).enabled is False


def test_garbage_values_fall_back_to_defaults(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path)
    manager.update_config({"session": {"cleanup": {"enabled": True, "max_sessions": "lots"}}})
    policy = policy_from_config(ConfigManager(tmp_path))
    assert policy.enabled is True
    assert policy.max_sessions == 0


def test_a_manager_without_the_nested_reader_yields_the_disabled_default() -> None:
    class Old:
        def get_config_value(self, key: str, default: object = None) -> object:
            return True  # would have enabled everything under the old accessor

    # Disabled on EVERY class: the delegated switch and the temporary-chat pass
    # both default to ON, so a stub that cannot be read must not inherit either
    # bare default (the temporary pass DELETES, so it fails closed too).
    assert policy_from_config(Old()) == CleanupPolicy(
        delegated_enabled=False, temporary_enabled=False
    )


# ---------------------------------------------------------------------------
# Enabled: the limits, and the hard guards on each
# ---------------------------------------------------------------------------


def test_remove_empty_takes_only_transcriptless_directories(tmp_path: Path) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    empty = _session(tmp_path, "empty", transcript=False, age_days=5)
    (empty / "attachment.json").write_text("{}", encoding="utf-8")
    zero = _session(tmp_path, "zero", transcript=False, age_days=5)
    (zero / "transcript.jsonl").write_text("", encoding="utf-8")
    # Writing the files above restamped "last activity" to now, which would
    # put both inside the ten-most-recent guard; age them back down.
    for path in (empty, zero):
        for entry in (path, *path.iterdir()):
            os.utime(entry, (NOW - 5 * DAY, NOW - 5 * DAY))

    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW)

    assert {c.session for c in result.removed} == {"empty", "zero"}
    assert all(c.policy == "remove_empty" for c in result.removed)
    assert len(_names(tmp_path)) == 12
    assert not empty.exists() and not zero.exists()


def test_a_hidden_sidecar_directory_is_not_a_removable_session(tmp_path: Path) -> None:
    """Review M1: ``sessions/.cleanup-manifests/`` is a sidecar, not an empty session.

    ``remove_empty`` used to see the manifest directory as a transcriptless
    user session: it deleted every reclaim record whole and logged a phantom
    removal row. A hidden name is never a conversation.
    """
    _store(tmp_path, 12, transcript=True, age_days=1)
    sidecar = tmp_path / "sessions" / ".cleanup-manifests"
    sidecar.mkdir()
    manifest = sidecar / "20260101T000000Z-kid.json"
    manifest.write_text('{"schema": "cleanup.removal.v1"}', encoding="utf-8")
    for entry in (sidecar, manifest):
        os.utime(entry, (NOW - 5 * DAY, NOW - 5 * DAY))

    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW)

    assert result.removed == []
    assert sidecar.is_dir() and manifest.exists()
    assert not (tmp_path / "sessions" / CLEANUP_LOG_NAME).exists(), "no phantom log row"


def test_max_inactive_days_uses_last_activity_not_creation(tmp_path: Path) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    old = _session(tmp_path, "old", age_days=40)
    # A sidecar written yesterday must NOT count as activity.
    (old / ".session.pid").write_text("0", encoding="utf-8")
    touched = _session(tmp_path, "touched", age_days=40)
    (touched / "transcript.jsonl").write_text("x" * 100, encoding="utf-8")  # written now
    # A backfill sentinel written yesterday must NOT count as activity either.
    stale = _session(tmp_path, "stale", age_days=40)
    (stale / "title-scan.json").write_text("{}", encoding="utf-8")
    (stale / "notes.txt").write_text("unknown file, also not activity", encoding="utf-8")

    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_inactive_days=30), now=NOW)

    assert {c.session for c in result.removed} == {"old", "stale"}
    assert all(c.policy == "max_inactive_days" for c in result.removed)
    assert touched.exists()


def test_max_sessions_keeps_the_most_recently_active(tmp_path: Path) -> None:
    made = _store(tmp_path, 30, transcript=True)
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=15), now=NOW)
    survivors = _names(tmp_path)
    assert len(survivors) == 15
    # s000 is the oldest (age 31 d), s029 the newest.
    assert survivors == {p.name for p in made[15:]}
    assert all(c.policy == "max_sessions" for c in result.removed)


def test_max_total_bytes_trims_least_recent_first(tmp_path: Path) -> None:
    _store(tmp_path, 20, transcript=True, size=1000)  # 20 kB
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_total_bytes=12_000), now=NOW)
    assert len(_names(tmp_path)) == 12
    assert {c.session for c in result.removed} == {f"s{i:03d}" for i in range(8)}
    assert all(c.policy == "max_total_bytes" for c in result.removed)


def test_the_ten_most_recent_are_never_candidates(tmp_path: Path) -> None:
    _store(tmp_path, 10, transcript=True, age_days=400)
    result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    assert result.removed == []
    assert len(_names(tmp_path)) == 10
    assert all(guard.startswith("one of the 10") for _, guard in result.protected)


def test_never_active_directories_are_outside_the_ranked_set(tmp_path: Path) -> None:
    """UX round 2, U11 — the reviewer's scenario, with enough conversations
    that BOTH the recent-10 guard and ``max_sessions`` bite. 14
    conversations, ``max_sessions: 5``, then eleven idle open-and-quit
    launches (empty directories, each newer than every conversation). The
    old fallback ranked each launch as the MOST recent session, so eleven
    launches filled the recent-10 with empties and emptied the store of
    conversations. Now: the 10 most recently ACTIVE conversations survive
    (the recent-N guard outranks the cap, as before), and every launch
    directory is untouched unless ``remove_empty`` — it has no activity and
    no rank."""
    from local_operator.resume import recent_sessions

    mark_store(tmp_path / "sessions")
    for index in range(14):
        _session(tmp_path, f"conv{index:02d}", transcript=True, age_days=30 - index)
    for index in range(11):
        directory = tmp_path / "sessions" / f"launch{index:02d}"
        directory.mkdir()
        os.utime(directory, (NOW - index, NOW - index))  # all newer than any conversation
    policy = CleanupPolicy(enabled=True, max_sessions=5)
    result = run_cleanup(tmp_path, policy, now=NOW)
    # conv13 newest. Recent-10 = conv04..conv13 (protected); the cap takes
    # the rest — conv00..conv03 — and NOT a single launch directory.
    assert {c.session for c in result.removed} == {f"conv{i:02d}" for i in range(4)}
    survivors = _names(tmp_path)
    assert {f"conv{i:02d}" for i in range(4, 14)} <= survivors
    assert {f"launch{i:02d}" for i in range(11)} <= survivors
    # The picker and the policy agree: the picker's rows are exactly the
    # ranked set, in the same order, and no launch directory has a row.
    picker = [name for name, _stamp in recent_sessions(tmp_path)]
    assert picker == [f"conv{i:02d}" for i in range(13, 3, -1)]
    # A second wave of launches changes nothing.
    for index in range(11, 22):
        (tmp_path / "sessions" / f"launch{index:02d}").mkdir()
    again = run_cleanup(tmp_path, policy, now=NOW)
    assert again.removed == []
    assert {f"conv{i:02d}" for i in range(4, 14)} <= _names(tmp_path)
    # ``remove_empty`` is the ONLY policy that takes them.
    swept = run_cleanup(tmp_path, dataclasses.replace(policy, remove_empty=True), now=NOW)
    assert {c.session for c in swept.removed} == {f"launch{i:02d}" for i in range(22)}
    assert all(c.policy == "remove_empty" for c in swept.removed)
    assert {f"conv{i:02d}" for i in range(4, 14)} == _names(tmp_path)


def test_the_recent_guard_is_the_pickers_first_page(tmp_path: Path) -> None:
    """QA round 2, Q8 + UX round 3, U15. The 10 newest directories are
    subagent-origin or empty; the 10 rows the user sees on ``/resume`` are
    OLDER user-origin transcripts. ``max_sessions: 12`` must keep every
    picker row — the recent-N guard is ``recent_sessions(limit=10)``
    itself — and, since the cap counts in the picker's unit, must touch
    NO subagent-origin directory at all: 10 conversations is under 12."""
    from local_operator.resume import (
        ORIGIN_SUBAGENT,
        mark_session_origin,
        recent_sessions,
    )

    mark_store(tmp_path / "sessions")
    for index in range(10):  # user-origin, 30..21 d old
        _session(tmp_path, f"user{index:02d}", transcript=True, age_days=30 - index)
    for index in range(7):  # subagent-origin, 7..1 d old — newer than every user row
        directory = _session(tmp_path, f"sub{index:02d}", transcript=True, age_days=7 - index)
        mark_session_origin(directory, ORIGIN_SUBAGENT)
    for index in range(3):  # empty, newest of all
        (tmp_path / "sessions" / f"empty{index:02d}").mkdir()
    picker = [name for name, _stamp in recent_sessions(tmp_path, limit=10)]
    assert picker == [f"user{i:02d}" for i in range(9, -1, -1)]
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=12), now=NOW)
    assert result.removed == []
    assert len(_names(tmp_path)) == 20
    # The guard rows are reported as the picker's, by name — none needed here.
    guarded = {name for name, guard in result.protected if guard.startswith("one of the 10")}
    assert guarded <= set(picker)


def _operator_shaped_store(tmp_path: Path) -> tuple[list[str], list[str]]:
    """UX round 3's store: 210 directories, 31 user conversations, 179
    subagent-origin runs interleaved by age so the subagent runs are mostly
    NEWER than the conversations (as on the operator's real store)."""
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin

    mark_store(tmp_path / "sessions")
    users: list[str] = []
    subs: list[str] = []
    for index in range(31):  # 62..2 d old, every other day
        users.append(_session(tmp_path, f"user{index:02d}", age_days=62 - 2 * index).name)
    for index in range(179):  # 0.1..17.9 d old — the newest 179 directories
        directory = _session(tmp_path, f"sub{index:03d}", age_days=0.1 * (index + 1))
        mark_session_origin(directory, ORIGIN_SUBAGENT)
        subs.append(directory.name)
    return users, subs


def test_max_sessions_counts_in_the_pickers_unit(tmp_path: Path) -> None:
    """UX round 3, U15: ``/resume`` says "31 sessions"; ``max_sessions: 50``
    must therefore remove NOTHING — 31 is under 50 — and no subagent-origin
    directory is a ``max_sessions`` candidate at any N. Before: 159 removed,
    21 of them the user's own conversations, the picker held at 10 only by
    the guard floor."""
    from local_operator.resume import recent_sessions

    users, subs = _operator_shaped_store(tmp_path)
    assert len(recent_sessions(tmp_path)) == 31
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=50), now=NOW)
    assert result.removed == []
    assert len(_names(tmp_path)) == 210

    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=20), now=NOW)
    # The 11 OLDEST conversations go; the 20 newest survive; every subagent
    # run is untouched whatever its age.
    assert {c.session for c in result.removed} == set(users[:11])
    assert all(c.policy == "max_sessions" and c.origin == "user" for c in result.removed)
    survivors = _names(tmp_path)
    assert set(users[11:]) <= survivors
    assert set(subs) <= survivors
    assert [name for name, _ in recent_sessions(tmp_path)] == list(reversed(users[11:]))


def test_age_and_byte_limits_no_longer_see_subagent_runs(tmp_path: Path) -> None:
    """The PARENT class is what the sidebar lists. Delegated sessions used to be
    ranked under ``max_inactive_days`` / ``max_total_bytes`` too, which let a user
    limit evict conversations to make room for machine transcripts (and walked 64 GB
    of them); they have their own class and policy now
    (``session/delegated_retention.py``), so these limits neither take nor count
    them — and the parent class's ``scanned`` is its own population."""
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin

    mark_store(tmp_path / "sessions")
    _session(tmp_path, "conv", age_days=2)
    old = _session(tmp_path, "oldsub", age_days=90)
    mark_session_origin(old, ORIGIN_SUBAGENT)
    for policy in (
        CleanupPolicy(enabled=True, max_inactive_days=30),
        CleanupPolicy(enabled=True, max_total_bytes=1),
        CleanupPolicy(enabled=True, remove_empty=True),
    ):
        result = run_cleanup(tmp_path, policy, now=NOW)
        assert result.removed == [] and result.scanned == 1, policy
    assert old.exists()


def test_equal_stamps_are_stable_across_consecutive_runs(tmp_path: Path) -> None:
    """QA round 2, Q10: consecutive launches must not each shave one more
    equal-stamped session. With a name tie-break the ranked order is a
    property of the store, so a second run over the survivors removes
    nothing and a third run removes nothing."""
    mark_store(tmp_path / "sessions")
    for index in range(15):
        _session(tmp_path, f"t{index:02d}", transcript=True, age_days=30)  # identical stamps
    policy = CleanupPolicy(enabled=True, max_sessions=12)
    first = run_cleanup(tmp_path, policy, now=NOW)
    assert [c.session for c in first.removed] == ["t14", "t13", "t12"]
    for _ in range(3):
        assert run_cleanup(tmp_path, policy, now=NOW).removed == []
    assert len(_names(tmp_path)) == 12


def test_picker_and_policy_share_one_ranking(tmp_path: Path) -> None:
    """The picker's order IS the policy's order, by construction: both call
    ``session_activity``. A sidecar newer than every transcript and an
    inbox spool newer still must move the row on both surfaces or neither."""
    from local_operator.resume import recent_sessions
    from local_operator.session.retention import session_activity

    made = _store(tmp_path, 6, transcript=True)  # s005 newest
    (made[1] / "title-scan.json").write_text("{}")  # bookkeeping: no effect
    (made[0] / "inbox.jsonl").write_text('{"from":"peer"}\n')  # unread mail: activity
    picker = [name for name, _stamp in recent_sessions(tmp_path)]
    by_clock = sorted(
        (p.name for p in made), key=lambda n: -(session_activity(tmp_path / "sessions" / n) or 0)
    )
    assert picker == by_clock == ["s000", "s005", "s004", "s003", "s002", "s001"]


def test_apply_removes_exactly_the_previewed_set(tmp_path: Path) -> None:
    """Review round 2, R2-2 — reproduced: a session created between the
    preview and the confirmation shifted the recent-10 window and a row
    shown as KEPT was removed. ``apply_cleanup(plan)`` removes the plan's
    set and nothing else; only the hard guards are re-checked."""
    from local_operator.session.cleanup import apply_cleanup

    _store(tmp_path, 15, transcript=True)  # s014 newest; recent-10 = s005..s014
    policy = CleanupPolicy(enabled=True, max_sessions=10)
    plan = run_cleanup(tmp_path, policy, now=NOW, dry_run=True)
    assert {c.session for c in plan.removed} == {f"s{i:03d}" for i in range(5)}
    assert ("s005", "one of the 10 most recent") not in plan.protected  # not even a candidate
    # Meanwhile: a brand-new conversation lands, newer than everything.
    _session(tmp_path, "fresh", transcript=True, age_days=0.5)
    # And one planned directory acquires unread mail before the removal.
    (tmp_path / "sessions" / "s004" / "inbox.jsonl").write_text('{"from":"peer"}\n')
    result = apply_cleanup(tmp_path, plan, actor="cli", now=NOW)
    assert {c.session for c in result.removed} == {f"s{i:03d}" for i in range(4)}
    assert ("s004", "has unread spooled mail (since the preview)") in result.protected
    # s005 — shown as kept — is still there, even though a re-scan would
    # now rank it 11th.
    assert (tmp_path / "sessions" / "s005").is_dir()
    assert (tmp_path / "sessions" / "fresh").is_dir()


@pytest.mark.parametrize(
    "shape",
    ["claimed", "leased", "wake", "mail", "live_dir"],
)
def test_hard_guards_hold_when_enabled(tmp_path: Path, shape: str) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    victim = _session(tmp_path, "victim", transcript=False, age_days=400)
    live_dir = None
    if shape == "claimed":
        (victim / LIVE_MARKER_NAME).write_text(str(os.getpid()), encoding="utf-8")
    elif shape == "leased":
        (victim / ".execution-lease").write_text(
            json.dumps({"generation": "g", "pid": os.getpid()}), encoding="utf-8"
        )
    elif shape == "wake":
        from local_operator.wakes.store import wakes_dir

        wakes_dir(tmp_path).mkdir(parents=True, exist_ok=True)
        (wakes_dir(tmp_path) / "victim.json").write_text("{}", encoding="utf-8")
    elif shape == "mail":
        (victim / "inbox.jsonl").write_text('{"from":"peer"}\n', encoding="utf-8")
    elif shape == "live_dir":
        live_dir = victim
    os.utime(victim, (NOW - 400 * DAY, NOW - 400 * DAY))

    policy = CleanupPolicy(enabled=True, remove_empty=True, max_inactive_days=1)
    result = run_cleanup(tmp_path, policy, now=NOW, live_dir=live_dir)

    assert victim.exists(), shape
    assert "victim" not in {c.session for c in result.removed}
    assert any(name == "victim" for name, _ in result.protected), result.protected


def test_a_dead_claim_does_not_protect(tmp_path: Path) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    victim = _session(tmp_path, "victim", transcript=False, age_days=400)
    (victim / LIVE_MARKER_NAME).write_text("999999999", encoding="utf-8")
    os.utime(victim, (NOW - 400 * DAY, NOW - 400 * DAY))
    run_cleanup(tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW)
    assert not victim.exists()


# ---------------------------------------------------------------------------
# Dry run, logging, the record
# ---------------------------------------------------------------------------


def test_dry_run_removes_nothing_and_records_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A rehearsal is reported through the result, never through the log:
    a WARNING per dry-run line doubled the CLI's output (U3) and rehearsals
    in the jsonl made the record of real losses unreadable (U6/R1-12)."""
    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    with caplog.at_level(logging.WARNING, logger="local_operator.session.cleanup"):
        result = run_cleanup(
            tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW, dry_run=True
        )
    assert [c.session for c in result.removed] == ["doomed"]
    assert (tmp_path / "sessions" / "doomed").exists()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not (tmp_path / "sessions" / CLEANUP_LOG_NAME).exists()


def test_dry_run_with_the_switch_off_lists_but_reports_disabled(tmp_path: Path) -> None:
    """The safe, useful half of the old CLI bypass: a dry run may show what
    the config's limits WOULD take while the switch is off, and says so."""
    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    result = run_cleanup(
        tmp_path, CleanupPolicy(enabled=False, remove_empty=True), now=NOW, dry_run=True
    )
    assert [c.session for c in result.removed] == ["doomed"]
    assert result.skipped == "disabled"
    assert (tmp_path / "sessions" / "doomed").exists()


def test_candidates_carry_title_age_and_size(tmp_path: Path) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    old = _session(tmp_path, "old", age_days=40, size=2048)
    row = json.dumps(
        {
            "type": "message",
            "payload": {
                "role": "user",
                "content": [{"type": "text", "text": "Research thread seven"}],
            },
        }
    )
    (old / "transcript.jsonl").write_text(row + "\n" + "x" * 2000, encoding="utf-8")
    os.utime(old / "transcript.jsonl", (NOW - 40 * DAY, NOW - 40 * DAY))
    result = run_cleanup(
        tmp_path, CleanupPolicy(enabled=True, max_inactive_days=30), now=NOW, dry_run=True
    )
    (candidate,) = result.removed
    assert candidate.session == "old"
    assert "Research thread seven" in candidate.title
    assert 39.9 < candidate.idle_days < 40.1
    assert candidate.size_bytes > 2000


def test_every_removal_is_logged_at_warning_with_policy_and_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    with caplog.at_level(logging.WARNING, logger="local_operator.session.cleanup"):
        run_cleanup(tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW)
    lines = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "removing doomed" in m
        and "policy=remove_empty" in m
        and "reason=no transcript" in m
        and "actor=startup" in m
        and CLEANUP_LOG_NAME in m
        for m in lines
    ), lines
    row = json.loads((tmp_path / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()[0])
    assert row["session"] == "doomed"
    assert row["actor"] == "startup" and row["pid"] == os.getpid()
    assert "dry_run" not in row


def test_a_failed_removal_is_annotated_and_never_reads_as_a_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, m-2: the ``removal-failed`` row AND its census exclusion.

    The receipt is written before the ``rmtree``, so a removal that then fails
    leaves a row describing a removal that did not happen; ``_annotate_failed_removal``
    appends the correction as a FOLLOWING row (the log is append-only).

    The POLICY matters as much as the row. The census reads any row naming a
    session as proof its directory left the store, so a failure row carrying the
    original policy would silently explain away a LATER, genuinely unrecorded
    disappearance — the one class the census exists for. Both halves are pinned
    here because that argument is the whole reason the row exists.
    """
    from local_operator.session import census

    _session(tmp_path, "doomed", transcript=True, age_days=1)
    mark_store(tmp_path / "sessions")
    target = tmp_path / "sessions" / "doomed"

    def exploding(_target: Path) -> None:
        raise OSError("simulated failure inside rmtree")

    monkeypatch.setattr(cleanup, "_bounded_rmtree", exploding)

    with pytest.raises(OSError):
        remove_session_dir(
            target, config_dir=tmp_path, policy="p", reason="r", actor="test", title="T"
        )

    assert target.is_dir(), "a failed removal must leave the directory alone"
    rows = [
        json.loads(line)
        for line in (tmp_path / "sessions" / CLEANUP_LOG_NAME)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["policy"] for row in rows] == ["p", cleanup.REMOVAL_FAILED_POLICY]
    receipt, failure = rows
    assert failure["session"] == receipt["session"] == "doomed"
    assert failure["actor"] == receipt["actor"] == "test"
    assert failure["receipt_at"] == receipt["at"]
    assert failure["failed_policy"] == "p" and failure["failed_reason"] == "r"
    assert failure["error"].startswith("OSError: simulated failure inside rmtree")
    # The exclusion the argument depends on, against the real predicate.
    assert census._accounts_for_removal(receipt, "doomed") is True
    assert census._accounts_for_removal(failure, "doomed") is False
    assert cleanup.REMOVAL_FAILED_POLICY in census._NON_REMOVAL_POLICIES


def test_the_switch_governs_every_caller_including_the_cli(tmp_path: Path) -> None:
    """Round 1 let a caller pass ``explicit=True`` to bypass the switch; that
    was the incident's shape (Q1/U2/R1-5). There is no such flag now: with
    ``enabled: false`` a non-dry run removes nothing, whoever calls."""
    import inspect

    from local_operator.session import cleanup as cleanup_mod

    assert "explicit" not in inspect.signature(run_cleanup).parameters
    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    result = run_cleanup(
        tmp_path, CleanupPolicy(enabled=False, remove_empty=True), now=NOW, actor="cli"
    )
    assert result.skipped == "disabled" and result.removed == []
    assert (tmp_path / "sessions" / "doomed").exists()
    assert not (tmp_path / "sessions" / cleanup_mod.CLEANUP_LOG_NAME).exists()


def test_force_overrides_the_switch_and_is_recorded_as_the_actor(tmp_path: Path) -> None:
    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    result = run_cleanup(
        tmp_path,
        CleanupPolicy(enabled=False, remove_empty=True),
        now=NOW,
        force=True,
        actor="cli",
    )
    assert [c.session for c in result.removed] == ["doomed"]
    row = json.loads((tmp_path / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()[0])
    assert row["actor"] == "cli"


def test_a_boot_does_not_move_the_activity_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 1, Q2: the startup backfills write ``title-scan.json`` /
    ``origin-scan.json`` into every transcript directory, and the old clock
    (newest non-sidecar file) read a 40-day session as active NOW after one
    boot. Run the REAL maintenance pass, then assert every session's activity
    is unchanged and ``max_inactive_days`` still finds the old ones."""
    from local_operator import session_factory
    from local_operator.session.retention import _activity_mtime

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    made = _store(tmp_path, 15, transcript=True)  # ages 16d .. 2d
    row = json.dumps({"type": "message", "payload": {"role": "user", "content": "hello"}})
    for path in made:
        (path / "transcript.jsonl").write_text(row + "\n", encoding="utf-8")
        stamp = path.stat().st_mtime
        os.utime(path / "transcript.jsonl", (stamp, stamp))
    before = {p.name: _activity_mtime(p, 0.0) for p in made}
    manager = ConfigManager(tmp_path)

    monkeypatch.setattr(session_factory, "_STORE_MAINTENANCE_IDLE_DELAY_SECONDS", 0)
    session_factory._run_store_maintenance(manager, tmp_path, live_dir=None)

    stamped = [p for p in made if (p / "title-scan.json").exists() or (p / "origin.json").exists()]
    assert stamped, "the backfills did not run; the test proves nothing"
    after = {p.name: _activity_mtime(p, 0.0) for p in made}
    assert after == before
    result = run_cleanup(
        tmp_path, CleanupPolicy(enabled=True, max_inactive_days=10), now=NOW, dry_run=True
    )
    # Ages 16..11 d are older than 10 d: s000..s005; the 10 most recent are
    # s005..s014 by the transcript clock, so s000..s004 are chosen.
    assert {c.session for c in result.removed} == {f"s{i:03d}" for i in range(5)}


def test_ties_break_on_name_so_dry_run_and_real_run_agree(tmp_path: Path) -> None:
    mark_store(tmp_path / "sessions")
    for index in range(15):
        _session(tmp_path, f"t{index:02d}", age_days=30)  # all the same stamp
    dry = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=10), now=NOW, dry_run=True)
    assert [c.session for c in dry.removed] == ["t14", "t13", "t12", "t11", "t10"]
    real = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=10), now=NOW)
    assert [c.session for c in real.removed] == [c.session for c in dry.removed]


@pytest.mark.parametrize(
    "raw,expected",
    [
        (True, True),
        ("false", False),
        ("no", False),
        ("off", False),
        ("yes", True),
        (1, True),
        (0, False),
        ("banana", False),
        ([], False),
        ({"x": 1}, False),
        (2, False),
    ],
)
def test_the_master_switch_is_parsed_strictly(tmp_path: Path, raw: object, expected: bool) -> None:
    """``enabled: "false"`` in a hand-edited YAML must not enable cleanup
    (R1-6): anything that is not a recognisable boolean reads as OFF."""
    manager = ConfigManager(tmp_path)
    manager.update_config({"session": {"cleanup": {"enabled": raw}}})
    assert policy_from_config(ConfigManager(tmp_path)).enabled is expected


# ---------------------------------------------------------------------------
# The remover refuses anything that is not a marked store
# ---------------------------------------------------------------------------


def test_remover_refuses_an_unmarked_store(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    target = tmp_path / "sessions" / "abc"
    target.mkdir(parents=True)
    with caplog.at_level(logging.WARNING, logger="local_operator.session.cleanup"):
        done = remove_session_dir(target, config_dir=tmp_path, policy="p", reason="r", actor="test")
    assert done is False and target.exists()
    assert any("REFUSED" in r.message and STORE_MARKER_NAME in r.message for r in caplog.records)


def test_remover_refuses_a_directory_not_under_sessions(tmp_path: Path) -> None:
    target = tmp_path / "agents" / "abc"
    target.mkdir(parents=True)
    (tmp_path / "agents" / STORE_MARKER_NAME).write_text("x")
    assert (
        remove_session_dir(target, config_dir=tmp_path, policy="p", reason="r", actor="test")
        is False
    )
    assert target.exists()


def test_remover_refuses_another_config_dirs_store(tmp_path: Path) -> None:
    other = tmp_path / "other"
    target = other / "sessions" / "abc"
    target.mkdir(parents=True)
    mark_store(other / "sessions")
    mine = tmp_path / "mine"
    (mine / "sessions").mkdir(parents=True)
    assert (
        remove_session_dir(target, config_dir=mine, policy="p", reason="r", actor="test") is False
    )
    assert target.exists()


def test_remover_refuses_a_symlink_into_a_store(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    victim = real_root / "sessions" / "abc"
    victim.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    mark_store(scratch / "sessions")
    link = scratch / "sessions" / "abc"
    link.symlink_to(victim)
    assert (
        remove_session_dir(link, config_dir=scratch, policy="p", reason="r", actor="test") is False
    )
    assert victim.exists()


def test_remover_refuses_a_symlink_target_before_any_widening(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Review F1 / QA Q1, reproduced on the previous head: a symlink sitting in
    ``sessions/`` as the target passed every guard (resolution had already
    followed the link), ``rmtree`` refused the link itself, and the pre-widen
    walk then widened modes inside the LINKED-TO tree — a session this call was
    never asked to touch. The refusal must fire before any resolve and before
    the walk: no record, no removal, and the pointed-at tree stays
    byte-identical."""
    mark_store(tmp_path / "sessions")
    victim = tmp_path / "sessions" / "foo"
    ro = victim / "scratchpad" / "ro"
    ro.mkdir(parents=True)
    wal = ro / "wal.db"
    wal.write_text("probe\n", encoding="utf-8")
    os.chmod(wal, 0o444)
    os.chmod(ro, 0o555)
    link = tmp_path / "sessions" / "linked"
    link.symlink_to(victim)
    before = (os.lstat(ro).st_mode, os.lstat(wal).st_mode)
    with caplog.at_level(logging.WARNING, logger="local_operator.session.cleanup"):
        removed = remove_session_dir(
            link, config_dir=tmp_path, policy="p", reason="r", actor="test"
        )
    assert removed is False
    assert link.is_symlink()
    assert victim.exists()
    assert (os.lstat(ro).st_mode, os.lstat(wal).st_mode) == before
    assert not any("widened" in r.getMessage() for r in caplog.records)
    assert not (tmp_path / "sessions" / CLEANUP_LOG_NAME).exists()
    # The refusal leaves the read-only victim in place (that is the point);
    # restore its write bits so tmp_path teardown can reap it.
    for leftover in (ro, wal):
        try:
            os.chmod(leftover, 0o755)
        except OSError:
            pass


def test_remover_removes_a_marked_store_entry(tmp_path: Path) -> None:
    mark_store(tmp_path / "sessions")
    target = tmp_path / "sessions" / "abc"
    target.mkdir()
    (target / "transcript.jsonl").write_text("row\n")
    assert (
        remove_session_dir(target, config_dir=tmp_path, policy="p", reason="r", actor="test")
        is True
    )
    assert not target.exists()


def test_remover_clears_a_read_only_leftover_inside_a_scratchpad(tmp_path: Path) -> None:
    """The bounded chmod-and-retry exists for this shape: a rig left a 0555
    directory (holding a 0444 file) inside a session's scratchpad, and a plain
    ``rmtree`` deleted the rest of the session and then died on the entry —
    the measured husks (2026-10-09, live store sessions ``ebf4ed0639c6`` and
    ``30776a2dc9b8``) kept a remainder no later pass could classify, because
    the record files were already gone. The retry must take the whole
    directory."""
    mark_store(tmp_path / "sessions")
    target = tmp_path / "sessions" / "abc"
    ro = target / "scratchpad" / "walprobe-j715hwh8" / "ro"
    ro.mkdir(parents=True)
    db = ro / "wal.db"
    db.write_text("probe\n", encoding="utf-8")
    os.chmod(db, 0o444)
    os.chmod(ro, 0o555)
    try:
        removed = remove_session_dir(
            target, config_dir=tmp_path, policy="p", reason="r", actor="test"
        )
    finally:
        # Without the retry the removal raises and leaves the read-only tree
        # behind; restore the write bits so tmp_path teardown can reap it.
        # (After a successful removal there is nothing left to restore.)
        for leftover in (ro, db):
            try:
                os.chmod(leftover, 0o755)
            except OSError:
                pass
    assert removed is True
    assert not target.exists()


def test_remover_clears_a_no_permission_leftover_inside_a_scratchpad(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The measured second husk (2026-10-09, live store ``30776a2dc9b8``): a
    pytest tmpdir chain whose deepest directory is mode 0000. The fd walk dies
    opening that directory — no per-entry ``onexc`` retry can fix a walk that
    never re-issues its open — and a second 0000 level inside it can only be
    reached by the pre-widen walk: without it the retry dies again there. A
    symlink pointing back out of the session is skipped, never chmod-ed
    through."""
    mark_store(tmp_path / "sessions")
    target = tmp_path / "sessions" / "abc"
    guard = (
        target
        / "scratchpad"
        / "iso-seg-a"
        / "tmp"
        / "pytest-of-damian"
        / "pytest-0"
        / "popen-gw3"
        / "test_the_ladder_reclaims_a_gue0"
        / "guard"
    )
    guard.mkdir(parents=True)
    inner = guard / "inner"
    inner.mkdir()
    deep = inner / "deep.txt"
    deep.write_text("probe\n", encoding="utf-8")
    canary = tmp_path / "canary.txt"
    canary.write_text("safe\n", encoding="utf-8")
    os.chmod(canary, 0o444)
    (guard / "link-to-outside.txt").symlink_to(canary)
    os.chmod(deep, 0o444)
    os.chmod(inner, 0o000)
    os.chmod(guard, 0o000)
    try:
        with caplog.at_level(logging.WARNING, logger="local_operator.session.cleanup"):
            removed = remove_session_dir(
                target, config_dir=tmp_path, policy="p", reason="r", actor="test"
            )
    finally:
        # Without the fix the removal raises and leaves the no-permission
        # chain behind; restore it outer-first (each mode gates the next) so
        # tmp_path teardown can reap it.
        for leftover in (guard, inner, deep):
            try:
                os.chmod(leftover, 0o755)
            except OSError:
                pass
    assert removed is True
    assert not target.exists()
    # The walk must not chmod through the symlink: the canary outside the
    # session keeps its mode and content.
    assert canary.exists() and (os.stat(canary).st_mode & 0o777) == 0o444
    # One WARNING line carries the count — never per entry. Two paths are the
    # walk's own (``inner`` and the file inside it); ``guard`` itself was
    # already widened by the ``onexc`` hook during the first attempt, which is
    # why it is not part of the count.
    widened = [r.getMessage() for r in caplog.records if "widened" in r.getMessage()]
    assert len(widened) == 1 and "widened 2 path(s)" in widened[0]


def test_the_widen_walk_stops_at_its_caps_and_the_removal_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review F3: the caps are load-bearing for the "bounded" claim, so pin
    them. A direct call shows the walk widens up to a patched cap and no
    further — the blocker one level past it keeps mode 0000 — and the removal
    then fails closed: the error reaches the caller and the directory stays.
    Caps are patched small to keep this cheap (QA verified the shipped
    constants by hand: a 0000 at depth 16/17, and a 20,001-entry scan)."""
    mark_store(tmp_path / "sessions")

    # Depth: cap 3, blocker at depth 4 (target=0 .. b=3, guard=4), with one
    # widenable file inside the cap so the direct call also shows the walk ran.
    monkeypatch.setattr(cleanup, "WIDEN_MAX_DEPTH", 3)
    deep = tmp_path / "sessions" / "deep"
    guard = deep / "scratchpad" / "a" / "b" / "guard"
    inner = guard / "inner"
    inner.mkdir(parents=True)
    (inner / "file.txt").write_text("x", encoding="utf-8")
    loose = deep / "scratchpad" / "loose.txt"
    loose.write_text("x", encoding="utf-8")
    os.chmod(loose, 0o444)
    os.chmod(inner, 0o000)
    os.chmod(guard, 0o000)

    assert cleanup._widen_for_removal(deep) == 1
    assert (os.lstat(loose).st_mode & 0o777) == 0o744
    assert (os.lstat(guard).st_mode & 0o777) == 0o000  # one level past the cap
    with pytest.raises(OSError):
        remove_session_dir(deep, config_dir=tmp_path, policy="p", reason="r", actor="test")
    assert deep.exists()
    for leftover in (guard, inner):
        try:
            os.chmod(leftover, 0o755)
        except OSError:
            pass

    # Entries: cap 2: the examined-entry count passes it while scanning the
    # scratchpad, long before the blocker's own directory is reached.
    monkeypatch.setattr(cleanup, "WIDEN_MAX_DEPTH", 16)
    monkeypatch.setattr(cleanup, "WIDEN_MAX_ENTRIES", 2)
    many = tmp_path / "sessions" / "many"
    e_guard = many / "scratchpad" / "p1" / "guard"
    e_inner = e_guard / "inner"
    e_inner.mkdir(parents=True)
    for name in ("p2", "p3"):
        (many / "scratchpad" / name).mkdir()
    os.chmod(e_inner, 0o000)
    os.chmod(e_guard, 0o000)

    assert cleanup._widen_for_removal(many) == 0
    assert (os.lstat(e_guard).st_mode & 0o777) == 0o000  # past the entry cap
    with pytest.raises(OSError):
        remove_session_dir(many, config_dir=tmp_path, policy="p", reason="r", actor="test")
    assert many.exists()
    for leftover in (e_guard, e_inner):
        try:
            os.chmod(leftover, 0o755)
        except OSError:
            pass


def test_remover_fails_closed_when_the_widening_cannot_help(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed: when even the widening cannot run (here ``chmod`` itself
    raises), the retry fails too and an OSError still reaches the caller — the
    error is counted, the directory is kept, and the record written before the
    attempt is the durable evidence. Nothing is suppressed."""
    mark_store(tmp_path / "sessions")
    target = tmp_path / "sessions" / "abc"
    ro = target / "scratchpad" / "ro"
    ro.mkdir(parents=True)
    db = ro / "wal.db"
    db.write_text("probe\n", encoding="utf-8")
    os.chmod(db, 0o444)
    os.chmod(ro, 0o555)

    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chmod", _refuse)
    try:
        with pytest.raises(OSError):
            remove_session_dir(target, config_dir=tmp_path, policy="p", reason="r", actor="test")
    finally:
        monkeypatch.undo()
    for leftover in (ro, db):
        try:
            os.chmod(leftover, 0o755)
        except OSError:
            pass
    assert target.exists()
    assert db.exists()
    log = (tmp_path / "sessions" / CLEANUP_LOG_NAME).read_text(encoding="utf-8")
    assert '"session": "abc"' in log


def test_mark_store_is_idempotent(tmp_path: Path) -> None:
    mark_store(tmp_path / "sessions")
    first = (tmp_path / "sessions" / STORE_MARKER_NAME).read_text()
    mark_store(tmp_path / "sessions")
    assert (tmp_path / "sessions" / STORE_MARKER_NAME).read_text() == first


def test_cleanup_never_marks_a_store_itself(tmp_path: Path) -> None:
    """A store without the marker stays out of reach even when enabled: the
    policy must not be able to authorise its own target."""
    (tmp_path / "sessions").mkdir()
    for index in range(12):
        _session(tmp_path, f"s{index}", transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW)
    assert result.removed == []
    assert (tmp_path / "sessions" / "doomed").exists()
    assert not (tmp_path / "sessions" / STORE_MARKER_NAME).exists()


def test_module_has_exactly_one_rmtree() -> None:
    import inspect

    source = inspect.getsource(cleanup)
    assert source.count("shutil.rmtree(") == 1


# ---------------------------------------------------------------------------
# The launch notice (UX round 1, U1 second half)
# ---------------------------------------------------------------------------


def test_a_removing_startup_pass_leaves_a_last_cleanup_record(tmp_path: Path) -> None:
    from local_operator.session.cleanup import (
        LAST_CLEANUP_NAME,
        cleanup_from_config,
        take_unannounced_cleanup,
    )

    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=True, age_days=400)
    manager = ConfigManager(tmp_path)
    manager.update_config({"session": {"cleanup": {"enabled": True, "max_inactive_days": 30}}})
    result = cleanup_from_config(ConfigManager(tmp_path), tmp_path)
    assert [c.session for c in result.removed] == ["doomed"]
    record = json.loads((tmp_path / "sessions" / LAST_CLEANUP_NAME).read_text())
    assert record["removed"] == 1 and record["policies"] == {"max_inactive_days": 1}
    assert record["origins"] == {"user": 1} and record["quiet"] is None
    assert record["actor"] == "startup" and record["acknowledged"] is False
    # The writer is THIS process, so this viewer takes it; a second reader
    # gets nothing — one announcement.
    taken = take_unannounced_cleanup(tmp_path / "sessions")
    assert taken is not None and taken["removed"] == 1
    assert take_unannounced_cleanup(tmp_path / "sessions") is None
    assert json.loads((tmp_path / "sessions" / LAST_CLEANUP_NAME).read_text())["acknowledged"]


def test_a_never_active_only_pass_is_recorded_but_quiet(tmp_path: Path) -> None:
    """Design round 3, N6: the record is written (the jsonl and the WARNING
    still say what went) but pre-acknowledged, with the reason, so no viewer
    announces an idle open-and-quit directory's removal."""
    from local_operator.session.cleanup import (
        LAST_CLEANUP_NAME,
        cleanup_from_config,
        take_unannounced_cleanup,
    )

    _store(tmp_path, 12, transcript=True, age_days=1)
    _session(tmp_path, "doomed", transcript=False, age_days=400)
    ConfigManager(tmp_path).update_config(
        {"session": {"cleanup": {"enabled": True, "remove_empty": True}}}
    )
    result = cleanup_from_config(ConfigManager(tmp_path), tmp_path)
    assert [(c.session, c.active) for c in result.removed] == [("doomed", False)]
    record = json.loads((tmp_path / "sessions" / LAST_CLEANUP_NAME).read_text())
    assert record["removed"] == 1 and record["acknowledged"] is True
    assert record["quiet"] == "only never-active directories were removed"
    assert take_unannounced_cleanup(tmp_path / "sessions") is None


def test_a_pass_that_removed_nothing_writes_no_record(tmp_path: Path) -> None:
    from local_operator.session.cleanup import LAST_CLEANUP_NAME, cleanup_from_config

    _store(tmp_path, 12, transcript=True, age_days=1)
    ConfigManager(tmp_path).update_config(
        {"session": {"cleanup": {"enabled": True, "remove_empty": True}}}
    )
    result = cleanup_from_config(ConfigManager(tmp_path), tmp_path)
    assert result.removed == []
    assert not (tmp_path / "sessions" / LAST_CLEANUP_NAME).exists()


def test_the_notice_names_count_policy_record_and_preview() -> None:
    from local_operator.session.cleanup import format_cleanup_notice

    text = format_cleanup_notice(
        {
            "removed": 9,
            "policies": {"max_inactive_days": 7, "remove_empty": 2},
            "record": os.path.expanduser("~/.local-operator/sessions/.cleanup-log.jsonl"),
        }
    )
    assert text.startswith("session cleanup removed 9 sessions at launch")
    assert "7 by max_inactive_days" in text and "2 by remove_empty" in text
    assert "~/.local-operator/sessions/.cleanup-log.jsonl" in text
    assert "lop sessions cleanup --dry-run" in text and "/settings" in text


# ---------------------------------------------------------------------------
# Every guard fails CLOSED (review round 3, R3-1)
# ---------------------------------------------------------------------------


def _aggressive_store(tmp_path: Path, count: int = 15) -> None:
    """A store every limit would gut: old, small, transcripted, unguarded."""
    _store(tmp_path, count, transcript=True, age_days=400)


@pytest.mark.parametrize(
    "target",
    [
        "_claimed",
        "_lease_runtime_alive",
        "_has_armed_wake",
        "_has_armed_monitor",
        "_has_spooled_mail",
    ],
)
def test_a_guard_that_raises_keeps_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """Each hard guard, made to raise something it did not anticipate: the
    directory is KEPT, the refusal names the guard, nothing is removed."""
    _aggressive_store(tmp_path)

    def boom(*_args: object, **_kwargs: object) -> bool:
        raise MemoryError("probe exploded")

    monkeypatch.setattr(cleanup, target, boom)
    result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    assert result.removed == []
    assert len(_names(tmp_path)) == 15
    # The 10 picker rows are kept by the recent guard first; the other 5 reach
    # the hard guards and must be kept BY the failure, named.
    failed = {name for name, guard in result.protected if guard == "guard failed: MemoryError"}
    assert failed == {f"s{i:03d}" for i in range(10, 15)}  # s000..s009 tie-break as recent


def test_an_unreadable_claim_marker_keeps_the_directory(tmp_path: Path) -> None:
    """A PRESENT marker that cannot be read is "claimed", not "unclaimed":
    ``retention._is_claimed`` answers False to EACCES because it serves
    liveness questions where "assume dead" is right; the cleanup wrapper
    must not inherit that default."""
    import stat

    _aggressive_store(tmp_path, 12)  # s010/s011 sit outside the recent 10
    marker = tmp_path / "sessions" / "s011" / LIVE_MARKER_NAME
    marker.write_text("1", encoding="utf-8")
    marker.chmod(0)
    if os.access(marker, os.R_OK):  # root, or a filesystem without modes
        pytest.skip("cannot make the marker unreadable here")
    try:
        result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    finally:
        marker.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert "s011" in _names(tmp_path)
    assert ("s011", "claimed by a live process") in result.protected
    assert {c.session for c in result.removed} == {"s010"}


def test_a_picker_that_cannot_be_listed_refuses_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-1's reproduction: ``recent_sessions`` raising used to yield an
    EMPTY recent set and the run proceeded with zero recent protection
    (5 -> 12 of 15 removable, nothing logged). Now the run is SKIPPED with
    the cause named, and nothing is removed — in a dry run or a real one."""
    from unittest import mock

    from local_operator import resume

    _store(tmp_path, 15, transcript=True)
    with mock.patch.object(resume, "recent_sessions", side_effect=RuntimeError("readdir")):
        preview = run_cleanup(
            tmp_path, CleanupPolicy(enabled=True, max_sessions=3), now=NOW, dry_run=True
        )
        real = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=3), now=NOW)
    for result in (preview, real):
        assert result.removed == [] and result.chosen == []
        assert result.skipped is not None and result.skipped.startswith("guard unavailable")
        assert "RuntimeError" in result.skipped and result.errors == 1
    assert len(_names(tmp_path)) == 15


def test_a_picker_import_failure_refuses_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lazy ``import local_operator.resume`` failing is the same shape."""
    import builtins
    import sys

    _store(tmp_path, 15, transcript=True)
    real_import = builtins.__import__

    def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "local_operator.resume":
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "local_operator.resume", raising=False)
    monkeypatch.setattr(builtins, "__import__", refuse)
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, max_sessions=3), now=NOW)
    assert result.removed == []
    assert result.skipped is not None and "ImportError" in result.skipped
    assert len(_names(tmp_path)) == 15


def test_an_unresolvable_live_dir_still_protects_nothing_extra_but_removes_nothing_live(
    tmp_path: Path,
) -> None:
    """``live_dir`` that cannot be resolved: the current session is found by
    identity, so an unresolvable path means "no current session here" — the
    hard guards (a live claim) still protect the directory the caller meant."""
    _aggressive_store(tmp_path, 12)
    (tmp_path / "sessions" / "s011" / LIVE_MARKER_NAME).write_text(str(os.getpid()))
    result = run_cleanup(
        tmp_path,
        dataclasses.replace(AGGRESSIVE, enabled=True),
        live_dir=tmp_path / "sessions" / "does-not-exist",
        now=NOW,
    )
    assert "s011" in _names(tmp_path)
    assert ("s011", "claimed by a live process") in result.protected
    assert {c.session for c in result.removed} == {"s010"}


# ---------------------------------------------------------------------------
# The notice record is read defensively (review round 3, R3-2 / QA Q11)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"removed": "many", "acknowledged": False},
        {"removed": 2, "policies": "remove_empty"},
        {"removed": 2, "policies": {"remove_empty": "two"}},
        {"removed": 2, "policies": {3: 1, None: 2}},
        {"removed": 2, "origins": ["user"]},
        {"removed": 2.5, "record": 12},
        {"removed": None},
        {"removed": True, "policies": {"x": True}},
        {"removed": [1, 2]},
        "not even a dict",
        None,
        [],
    ],
)
def test_the_notice_formats_any_record_shape(payload: object) -> None:
    """A hand-edited or newer-schema record must format, never raise: the
    formatter runs at boot and took the first frame down on
    ``"removed": "many"`` (R3-2)."""
    from local_operator.session.cleanup import format_cleanup_notice

    text = format_cleanup_notice(payload)
    assert text.startswith("session cleanup removed ")
    assert "lop sessions cleanup --dry-run" in text


def test_the_notice_labels_origins() -> None:
    """U15: the notice says whose sessions went, not only how many."""
    from local_operator.session.cleanup import format_cleanup_notice

    text = format_cleanup_notice(
        {"removed": 5, "policies": {"max_sessions": 5}, "origins": {"user": 2, "subagent": 3}}
    )
    assert "5 by max_sessions" in text and "3 subagent" in text and "2 user" in text


def test_the_record_is_written_atomically_and_a_stuck_one_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """R3-4: tmp + replace, so a viewer never reads a torn record; a record
    that cannot be flipped announces again and says so at debug."""
    from local_operator.session.cleanup import (
        LAST_CLEANUP_NAME,
        Candidate,
        CleanupResult,
        take_unannounced_cleanup,
        write_last_cleanup,
    )

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    result = CleanupResult(scanned=3)
    result.removed = [Candidate("a", "remove_empty", "no transcript")]
    write_last_cleanup(sessions, result, actor="startup")
    assert not (sessions / (LAST_CLEANUP_NAME + ".tmp")).exists()
    payload = json.loads((sessions / LAST_CLEANUP_NAME).read_text())
    assert payload["origins"] == {"user": 1} and payload["acknowledged"] is False
    sessions.chmod(0o500)
    if os.access(sessions, os.W_OK):
        sessions.chmod(0o700)
        pytest.skip("cannot make the store read-only here")
    try:
        with caplog.at_level(logging.DEBUG, logger="local_operator.session.cleanup"):
            first = take_unannounced_cleanup(sessions)
            second = take_unannounced_cleanup(sessions)
    finally:
        sessions.chmod(0o700)
    assert first is not None and second is not None, "still announced: the facts are true"
    assert "will repeat" in caplog.text


# ---------------------------------------------------------------------------
# The picker, ``@latest`` and ``resume_dir`` agree on membership (R3-5)
# ---------------------------------------------------------------------------


def test_an_inbox_only_session_is_listed_latest_and_resumable(tmp_path: Path) -> None:
    """A peer's message spooled into an idle launch: the picker ranks it
    first (a spooled message is a reason to come back), ``@latest`` picks
    the same row, and ``resume_dir`` opens it rather than refusing."""
    from local_operator.resume import RESUME_LATEST, recent_sessions, resume_dir
    from local_operator.session.runtime.inbox import INBOX_NAME

    mark_store(tmp_path / "sessions")
    _session(tmp_path, "conv", age_days=3)
    mailonly = tmp_path / "sessions" / "mailonly"
    mailonly.mkdir()
    (mailonly / INBOX_NAME).write_text('{"from": "peer"}\n', encoding="utf-8")
    stamp = NOW - DAY
    os.utime(mailonly / INBOX_NAME, (stamp, stamp))

    picker = [name for name, _ in recent_sessions(tmp_path)]
    assert picker == ["mailonly", "conv"]
    assert resume_dir(tmp_path, RESUME_LATEST).name == "mailonly"
    assert resume_dir(tmp_path, "mailonly") == mailonly
    # And it is kept by the policy: a picker row first, and behind that a
    # hard-guarded one (never a remove_empty candidate while mail is spooled).
    result = run_cleanup(tmp_path, CleanupPolicy(enabled=True, remove_empty=True), now=NOW)
    assert result.removed == []
    assert ("mailonly", "one of the 10 most recent") in result.protected
    assert cleanup._guard(mailonly, tmp_path, NOW) == "has unread spooled mail"


def test_the_deletion_guard_keeps_its_two_content_probes(tmp_path: Path) -> None:
    """``_guard`` is unchanged by the split: mail and asks still refuse DELETION.

    The narrower ``_transcript_write_guard`` answers the same directory
    differently on purpose — compression is reversible and never reads these two
    files, so it must not be held by them. Pinned together so a future edit
    cannot quietly move a content probe into the shared half.
    """
    from local_operator.asks import store as ask_store
    from local_operator.session.runtime.inbox import INBOX_NAME

    mark_store(tmp_path / "sessions")
    mailed = _session(tmp_path, "mailed", age_days=40)
    (mailed / INBOX_NAME).write_text('{"from": "peer"}\n', encoding="utf-8")
    asking = _session(tmp_path, "asking", age_days=40)
    stamp = ask_store.now_ms()
    assert ask_store.append_event(
        asking,
        {
            "ask_id": "ask-1",
            "kind": ask_store.EVENT_QUEUED,
            "at": stamp,
            "expires_at": stamp + 600_000,
            "timeout_s": 600,
        },
    )

    assert cleanup._guard(mailed, tmp_path, NOW) == "has unread spooled mail"
    assert cleanup._guard(asking, tmp_path, NOW) == "has an open ask"
    # The rewrite guard, by contrast, has no objection to either.
    assert cleanup._transcript_write_guard(mailed, tmp_path, NOW) is None
    assert cleanup._transcript_write_guard(asking, tmp_path, NOW) is None


def test_latest_breaks_equal_stamps_the_way_the_picker_does(tmp_path: Path) -> None:
    """Same clock, same tie-break: with equal stamps ``@latest`` is the
    picker's first row (ascending id), not ``max``'s largest id."""
    from local_operator.resume import RESUME_LATEST, recent_sessions, resume_dir

    mark_store(tmp_path / "sessions")
    for name in ("b", "c", "a"):
        _session(tmp_path, name, age_days=3)
    assert [n for n, _ in recent_sessions(tmp_path)] == ["a", "b", "c"]
    assert resume_dir(tmp_path, RESUME_LATEST).name == "a"


# ---------------------------------------------------------------------------
# The removing runtime's viewer announces (UX round 3, U14)
# ---------------------------------------------------------------------------


def _record(sessions: Path, pid: int) -> None:
    from local_operator.session.cleanup import LAST_CLEANUP_NAME

    sessions.mkdir(exist_ok=True)
    (sessions / LAST_CLEANUP_NAME).write_text(
        json.dumps({"removed": 2, "pid": pid, "acknowledged": False, "policies": {}})
    )


def test_the_viewer_of_the_removing_runtime_takes_the_record(tmp_path: Path) -> None:
    """While the removing runtime lives, only a viewer dialed into THAT pid
    announces; every other viewer (another terminal's runtime, a cold
    viewer) defers and leaves the record unacknowledged."""
    import subprocess
    import sys

    from local_operator.session.cleanup import take_unannounced_cleanup

    sessions = tmp_path / "sessions"
    writer = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        _record(sessions, writer.pid)
        assert take_unannounced_cleanup(sessions, runtime_pid=None) is None, "cold viewer"
        assert take_unannounced_cleanup(sessions, runtime_pid=writer.pid + 100_000) is None
        taken = take_unannounced_cleanup(sessions, runtime_pid=writer.pid)
        assert taken is not None and taken["removed"] == 2
        assert take_unannounced_cleanup(sessions, runtime_pid=writer.pid) is None, "once"
    finally:
        writer.kill()
        writer.wait()


def test_any_viewer_takes_the_record_once_the_writer_is_gone(tmp_path: Path) -> None:
    """A runtime that exited before its viewer looked (headless, crashed): the
    fact must still reach a screen, so the first reader announces."""
    import subprocess
    import sys

    from local_operator.session.cleanup import take_unannounced_cleanup

    sessions = tmp_path / "sessions"
    writer = subprocess.Popen([sys.executable, "-c", "pass"])
    writer.wait()
    _record(sessions, writer.pid)
    taken = take_unannounced_cleanup(sessions, runtime_pid=None)
    assert taken is not None and taken["removed"] == 2


def test_a_stale_hidden_verdict_cannot_cost_a_session_its_recent_guard(tmp_path: Path) -> None:
    """THE DELETION AUTHORITY MUST NOT DECIDE FROM A SPECULATIVELY-STALE SCAN.

    ``resume``'s catalog scan serves an armed fast path that can keep reporting
    a directory as hidden for up to ``REVALIDATE_EVERY`` polls after its origin
    marker was removed. For the sidebar that is a cheap, self-healing display
    lag. For this module it is not a display at all: the recent-N guard IS the
    picker's rows, so a session missing from that listing is not merely
    invisible, it is UNPROTECTED — and removal is irreversible while a late
    redraw is not.

    Reproduced by agent review round 1 (R2) in production order, which is what
    this test replays: the TUI's ``on_mount`` opens the sidebar and polls once
    (arming the path), the operator deletes ``origin.json`` by hand — the
    SUPPORTED un-hide gesture, which the backfill deliberately never undoes —
    and startup maintenance runs ``cleanup_from_config`` 0.75 s later
    (``_STORE_MAINTENANCE_IDLE_DELAY_SECONDS``). Before the fix that sequence
    chose the un-hidden session for deletion; a scan one epoch later protected
    it as "one of the 10 most recent".

    The assertion is deliberately the STRONG one — the stale-window result must
    equal the fresh-scan result — rather than merely "the victim survives".
    Anything weaker would pass again the moment some other guard happened to
    cover this particular victim, which is how the window would return
    unnoticed.
    """
    from local_operator.resume import _SCAN_COUNT, mark_session_origin, recent_sessions

    mark_store(tmp_path / "sessions")
    # Twelve sessions, all idle past ``max_inactive_days`` so the limit has
    # something to take; only the recent-N guard stands between them and it.
    for index in range(12):
        _session(tmp_path, f"v{index:011d}", age_days=40 + index)
    victim = tmp_path / "sessions" / "v00000000001"
    mark_session_origin(victim, "subagent", label="reviewer")

    policy = CleanupPolicy(
        enabled=True, max_sessions=0, max_inactive_days=30, max_total_bytes=0, remove_empty=False
    )

    _SCAN_COUNT.clear()
    # Poll #1: the cold start, which always revalidates and arms the path.
    recent_sessions(tmp_path, limit=None)
    # The operator un-hides the session by deleting the marker by hand.
    (victim / "origin.json").unlink()
    # Poll #2: the fast path is armed, so the sidebar still shows it hidden.
    assert "v00000000001" not in [
        name for name, _stamp in recent_sessions(tmp_path, limit=None)
    ], "precondition: the display lag this test exists to keep OUT of the policy"

    stale = run_cleanup(tmp_path, policy, now=NOW, dry_run=True, force=True)

    # The policy re-read the store rather than inheriting the sidebar's verdict.
    assert ("v00000000001", "one of the 10 most recent") in stale.protected
    assert "v00000000001" not in [candidate.session for candidate in stale.chosen]

    # And it decided exactly as a scan with no stale state at all would.
    _SCAN_COUNT.clear()
    fresh = run_cleanup(tmp_path, policy, now=NOW, dry_run=True, force=True)
    assert sorted(c.session for c in stale.chosen) == sorted(c.session for c in fresh.chosen)
    assert sorted(stale.protected) == sorted(fresh.protected)


# ---------------------------------------------------------------------------
# scratchpad:// inside a session directory: carried away by the same machinery
# ---------------------------------------------------------------------------


def test_removing_a_session_takes_its_scratchpad_whole(tmp_path: Path) -> None:
    """The whole reason scratch lives UNDER the session directory: the removal
    that already exists reclaims it, and no new deletion call was added."""
    target = _session(tmp_path, "withscratch", transcript=True, age_days=30)
    mark_store(tmp_path / "sessions")
    (target / "scratchpad" / "runs").mkdir(parents=True)
    (target / "scratchpad" / "perf.md").write_text("numbers\n", encoding="utf-8")
    (target / "scratchpad" / "runs" / "deep.csv").write_text("a,b\n", encoding="utf-8")

    assert remove_session_dir(target, config_dir=tmp_path, policy="p", reason="r", actor="test")
    assert not target.exists()
    assert not (target / "scratchpad").exists()


def test_a_scratch_write_does_not_restamp_session_activity(tmp_path: Path) -> None:
    """Scratch is not conversation. The activity clock reads the transcript and
    the unread-mail spool only, so writing scratch files must leave it where it
    was — otherwise an agent's bookkeeping would outrank a real conversation in
    the recent-N guard."""
    directory = _session(tmp_path, "worker", transcript=True, age_days=30)
    stamp = session_activity(directory)
    assert stamp is not None

    (directory / "scratchpad").mkdir()
    (directory / "scratchpad" / "perf.md").write_text("n" * 4000, encoding="utf-8")

    assert session_activity(directory) == stamp


def test_dir_bytes_counts_scratch(tmp_path: Path) -> None:
    """``max_total_bytes`` must see the scratchpad, or a session could hide an
    unbounded tree from the byte ceiling by keeping it below the threshold."""
    directory = _session(tmp_path, "heavy", transcript=True, size=100, age_days=30)
    before = cleanup._dir_bytes(directory)

    (directory / "scratchpad").mkdir()
    (directory / "scratchpad" / "bulk.md").write_text("z" * 500, encoding="utf-8")

    assert cleanup._dir_bytes(directory) == before + 500


# --------------------------------------------------------------------------
# The non-git COPY arm's config keys (the arm itself lives in delegated_retention)
# --------------------------------------------------------------------------


def test_copy_arm_defaults_off_and_parses_its_references_and_holds(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path)
    policy = policy_from_config(manager)
    assert policy.delegated_non_git_copies_enabled is False
    assert policy.delegated_non_git_copy_references == ()
    assert policy.delegated_non_git_copy_holds == ()
    assert policy.delegated_non_git_copy_holds_unreadable is False

    manager.update_config(
        {
            "session": {
                "cleanup": {
                    "delegated": {
                        "non_git_copies": {
                            "enabled": True,
                            "reference_repos": (f"{tmp_path}/a{os.pathsep}{tmp_path}/b"),
                            "hold_sessions": f"aaa{os.pathsep}bbb,ccc",
                        }
                    }
                }
            }
        }
    )
    policy = policy_from_config(manager)
    assert policy.delegated_non_git_copies_enabled is True
    assert policy.delegated_non_git_copy_references == (f"{tmp_path}/a", f"{tmp_path}/b")
    assert policy.delegated_non_git_copy_holds == ("aaa", "bbb", "ccc")
    assert policy.delegated_non_git_copy_holds_unreadable is False

    # The switch reads as written, and garbage reads OFF (the default is off,
    # so refusing to guess cannot arm the arm).
    manager.update_config(
        {"session": {"cleanup": {"delegated": {"non_git_copies": {"enabled": False}}}}}
    )
    assert policy_from_config(manager).delegated_non_git_copies_enabled is False
    manager.update_config(
        {"session": {"cleanup": {"delegated": {"non_git_copies": {"enabled": "banana"}}}}}
    )
    assert policy_from_config(manager).delegated_non_git_copies_enabled is False


def test_an_unreadable_hold_list_is_not_read_as_no_holds(tmp_path: Path) -> None:
    """The wrong direction here would reap exactly the reserved session."""
    manager = ConfigManager(tmp_path)
    manager.update_config(
        {"session": {"cleanup": {"delegated": {"non_git_copies": {"hold_sessions": 42}}}}}
    )
    policy = policy_from_config(manager)
    assert policy.delegated_non_git_copy_holds == ()
    assert policy.delegated_non_git_copy_holds_unreadable is True

    manager.update_config(
        {"session": {"cleanup": {"delegated": {"non_git_copies": {"hold_sessions": {"a": 1}}}}}}
    )
    assert policy_from_config(manager).delegated_non_git_copy_holds_unreadable is True

    manager.update_config(
        {"session": {"cleanup": {"delegated": {"non_git_copies": {"hold_sessions": ["ok", 7]}}}}}
    )
    assert policy_from_config(manager).delegated_non_git_copy_holds_unreadable is True


# ---------------------------------------------------------------------------
# The removal RECEIPT: contents, fail-closed writes, holds and fresh creates
# ---------------------------------------------------------------------------


def _log_rows(root: Path) -> list[dict[str, Any]]:
    path = root / "sessions" / CLEANUP_LOG_NAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_a_removal_whose_receipt_cannot_be_written_does_not_happen(tmp_path: Path) -> None:
    """The reproduced defect: an unwritable log path must NOT lose the session.

    A directory named ``.cleanup-log.jsonl`` gives the append an ``OSError`` of
    the same shape as ENOSPC/EACCES; before this test the rmtree proceeded and
    the removal left no row anywhere.
    """
    (target,) = _store(tmp_path, 1)
    (tmp_path / "sessions" / CLEANUP_LOG_NAME).mkdir()

    removed = remove_session_dir(
        target,
        config_dir=tmp_path,
        policy="receipt-test",
        reason="the receipt path is unwritable",
        actor="test",
    )

    assert removed is False
    assert target.is_dir(), "a directory whose receipt cannot be written must survive"


def test_a_removal_row_records_what_the_session_held(tmp_path: Path) -> None:
    (target,) = _store(tmp_path, 1)  # transcript.jsonl is 100 bytes
    pad = target / "scratchpad" / "evidence"
    pad.mkdir(parents=True)
    (pad / "rig.txt").write_text("y" * 400, encoding="utf-8")
    (target / "origin.json").write_text('{"origin": "subagent"}', encoding="utf-8")

    assert remove_session_dir(
        target,
        config_dir=tmp_path,
        policy="contents-test",
        reason="control",
        actor="test",
        title="a named session",
    )
    rows = _log_rows(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["transcript_bytes"] == 100
    assert row["pad_bytes"] >= 400
    assert row["pad_entries"] >= 1
    assert row["bytes"] >= 500
    assert row["entries"] >= 3
    assert row["origin"] == "subagent"
    assert row["last_activity_at"] is not None
    assert row["contents_complete"] is True
    assert row["path"] == str(target.absolute())
    assert row["policy"] == "contents-test" and row["actor"] == "test"
    assert row["title"] == "a named session"


def test_a_held_session_is_refused_and_release_writes_its_own_row(tmp_path: Path) -> None:
    (target,) = _store(tmp_path, 1)
    sessions = tmp_path / "sessions"

    assert cleanup.set_hold(
        sessions, "s000", reason="evidence for the tax case", by="operator", kind="evidence"
    )
    assert (
        remove_session_dir(
            target, config_dir=tmp_path, policy="held-test", reason="r", actor="test"
        )
        is False
    )
    assert target.is_dir()
    hold = cleanup.hold_for(sessions, "s000")
    assert hold is not None
    assert hold["reason"] == "evidence for the tax case"
    assert hold["by"] == "operator" and hold["kind"] == "evidence"

    assert cleanup.release_hold(sessions, "s000", reason="case closed", actor="cli")
    rows = _log_rows(tmp_path)
    assert rows[-1]["policy"] == "hold-release"
    assert rows[-1]["reason"] == "case closed"
    assert rows[-1]["previous"]["kind"] == "evidence"
    assert cleanup.hold_for(sessions, "s000") is None

    assert (
        remove_session_dir(
            target, config_dir=tmp_path, policy="held-test", reason="r", actor="test"
        )
        is True
    )
    assert not target.exists()


def test_an_unreadable_holds_file_refuses_removal_and_the_guard(tmp_path: Path) -> None:
    (target,) = _store(tmp_path, 1)
    sessions = tmp_path / "sessions"
    (sessions / cleanup.HOLDS_NAME).write_text("{ not json", encoding="utf-8")

    assert (
        remove_session_dir(
            target, config_dir=tmp_path, policy="holds-test", reason="r", actor="test"
        )
        is False
    )
    assert target.is_dir()
    assert cleanup._guard(target, tmp_path, time.time()) == "operator holds unreadable"


def test_remove_fresh_session_dir_writes_a_receipt_and_refuses_a_transcript(
    tmp_path: Path,
) -> None:
    sessions = tmp_path / "sessions"
    fresh = sessions / "ffff11112222"
    fresh.mkdir(parents=True)
    (fresh / "created_at.json").write_text("{}", encoding="utf-8")
    # Deliberately NO store marker: the fresh-create window is exactly the store
    # that has never had a session built in it.
    assert cleanup.remove_fresh_session_dir(
        fresh,
        config_dir=tmp_path,
        policy="wake-rollback",
        reason="the arm failed",
        actor="test",
    )
    rows = _log_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["policy"] == "wake-rollback"
    assert rows[0]["session"] == "ffff11112222"
    assert rows[0]["path"] == str(fresh.absolute())

    live = sessions / "llll11112222"
    live.mkdir()
    (live / "transcript.jsonl").write_text("x", encoding="utf-8")
    assert (
        cleanup.remove_fresh_session_dir(
            live, config_dir=tmp_path, policy="failed-create", reason="r", actor="test"
        )
        is False
    )
    assert live.is_dir()


def test_remove_fresh_session_dir_keeps_the_directory_when_the_receipt_fails(
    tmp_path: Path,
) -> None:
    sessions = tmp_path / "sessions"
    fresh = sessions / "ffff33334444"
    fresh.mkdir(parents=True)
    (sessions / CLEANUP_LOG_NAME).mkdir()
    assert (
        cleanup.remove_fresh_session_dir(
            fresh, config_dir=tmp_path, policy="failed-create", reason="r", actor="test"
        )
        is False
    )
    assert fresh.is_dir()


def test_a_release_with_a_blank_reason_is_refused_and_keeps_the_hold(tmp_path: Path) -> None:
    """UX round 1, U1: releasing is the decision that lets retention reap.

    The CLI refuses before it resolves a target; this pins the API backstop,
    which is what a non-CLI caller reaches.
    """
    (target,) = _store(tmp_path, 1)
    sessions = tmp_path / "sessions"
    assert cleanup.set_hold(sessions, "s000", reason="evidence", by="operator")

    assert cleanup.release_hold(sessions, "s000", reason="", actor="cli") is False
    assert cleanup.release_hold(sessions, "s000", reason="   ", actor="cli") is False
    assert cleanup.hold_for(sessions, "s000") is not None
    assert _log_rows(tmp_path) == []
    assert (
        remove_session_dir(
            target, config_dir=tmp_path, policy="held-test", reason="r", actor="test"
        )
        is False
    )


def test_guard_refusals_name_the_hold_and_its_remedy() -> None:
    """Review round 1, M6: a hold is not an unevaluated guard."""
    held = cleanup._guard_refusal("held by the operator", "abc123")
    assert "held as a value" in held
    assert "lop sessions unhold abc123" in held
    assert "could not be checked" not in held

    unreadable = cleanup._guard_refusal("operator holds unreadable", "abc123")
    assert ".session-holds.json" in unreadable
    assert "could not be checked" not in unreadable


def test_an_unreadable_subtree_is_a_lower_bound_not_absent_bytes(tmp_path: Path) -> None:
    """Review round 1, M1: a 0000 subtree must not measure as a 0-byte pad.

    The census refuses a size comparison on ``contents_complete: False``; the
    receipt carries the same flag so a removal never understates the loss.
    """
    (target,) = _store(tmp_path, 1)
    pad = target / "scratchpad"
    pad.mkdir()
    (pad / "big.bin").write_bytes(b"y" * 4096)
    os.chmod(pad, 0)
    try:
        measured = cleanup.measure_session_dir(target)
    finally:
        os.chmod(pad, 0o700)
    assert measured["contents_complete"] is False
    assert measured["skipped_entries"] >= 1
    assert measured["transcript_bytes"] == 100


def test_hand_off_takes_the_directory_out_of_the_store_then_the_sweep_ages_it(
    tmp_path: Path,
) -> None:
    """The mesh commit's one rename, and the backstop behind its deletion.

    ``hand_off_session_dir`` is the commit point of a move
    (``docs/design/mesh-move-outcome.md`` clause 1): the directory leaves
    ``sessions/`` atomically, so no scanner, listing or resume on this device can see
    a live copy while the tombstone is being written. Its two post-conditions are
    asserted here — absent counts as GONE (a retry after the crash window), and a
    deletion that could not finish is aged out by the sweep rather than retried
    forever.
    """
    (target,) = _store(tmp_path, 1)
    store = tmp_path / "sessions"

    first = cleanup.hand_off_session_dir(
        target, config_dir=tmp_path, reason="mesh-move: test", actor="mesh:test"
    )
    assert first.handed is True, first
    assert not target.exists()
    # THE RECEIPT SURVIVES THE MOVE, and says "moved", not "deleted".
    logged = [
        json.loads(line)
        for line in (store / CLEANUP_LOG_NAME).read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert logged[-1]["policy"] == "mesh-move"
    assert logged[-1]["actor"] == "mesh:test"
    from local_operator.guardrails.removals import history

    (removed,) = history(target, state_root=tmp_path)
    assert removed["source"] == "session_cleanup" and removed["guard_decision"] == "allow:policy"
    # ABSENT IS THE DESIRED POST-STATE: the crash window after the rename must not
    # be read as a failure to hand the directory away.
    retry = cleanup.hand_off_session_dir(
        target, config_dir=tmp_path, reason="mesh-move: retry", actor="mesh:test"
    )
    assert retry.handed is True, retry

    handoff_root = tmp_path / "network" / cleanup.HANDED_AWAY_DIRNAME
    handoff_root.mkdir(parents=True, exist_ok=True)
    aged = handoff_root / "aged.1.token"
    fresh = handoff_root / "fresh.1.token"
    aged.mkdir()
    fresh.mkdir()
    old = time.time() - cleanup.HANDED_AWAY_MAX_AGE_S - 60
    os.utime(aged, (old, old))

    assert cleanup.sweep_handed_away(tmp_path) == ["aged.1.token"]
    assert not aged.exists()
    assert fresh.is_dir()
    assert len(history(target, state_root=tmp_path)) == 1
    assert history(aged, state_root=tmp_path)[0]["source"] == "session_cleanup"
    assert history(fresh, state_root=tmp_path) == []


def test_handoff_move_is_not_removal_if_the_physical_delete_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.guardrails.removals import history

    def fail_delete(_path: Path) -> None:
        raise PermissionError("synthetic quarantine cleanup failure")

    (target,) = _store(tmp_path, 1)
    monkeypatch.setattr(cleanup, "_bounded_rmtree", fail_delete)
    first = cleanup.hand_off_session_dir(
        target, config_dir=tmp_path, reason="mesh-move: test", actor="mesh:test"
    )
    assert first.handed and not target.exists()
    (parked,) = (tmp_path / "network" / cleanup.HANDED_AWAY_DIRNAME).iterdir()
    assert parked.is_dir()
    assert history(target, state_root=tmp_path) == history(parked, state_root=tmp_path) == []


def test_a_refused_handoff_names_its_cause(tmp_path: Path) -> None:
    """Q-4: the refusal says WHY the directory could not be handed away.

    The measured run surfaced only "this device could not hand <id> away, so
    nothing was moved" — true, but nothing a person can act on. ``HandOffOutcome``
    carries the cause the caller now puts in that sentence *and* logs, so the two
    shapes that have different remedies are distinguishable: a guard that refused
    (the directory is not a session this module may remove) and a rename that
    failed (the filesystem refused the commit, and a retry may work).
    """
    # 1. THE GUARD: a directory that is not directly under a ``sessions/`` store.
    # ``hand_off_session_dir`` marks the parent on the way in, so the marker is not
    # what refuses this — the location is.
    stray = tmp_path / "not-a-store" / "abc123"
    stray.mkdir(parents=True)
    (stray / "transcript.jsonl").write_text("", encoding="utf-8")

    refused = cleanup.hand_off_session_dir(
        stray, config_dir=tmp_path, reason="mesh-move: test", actor="mesh:test"
    )

    assert refused.handed is False, refused
    assert "the store guard refused" in refused.reason, refused
    assert "not directly under a 'sessions/' directory" in refused.reason, refused
    assert stray.is_dir(), "a refused handoff must leave the directory where it was"

    # 2. THE RENAME: an unwritable quarantine root (the shape of the measured
    # EACCES run) fails the commit. It is REPORTED with the OSError in the reason
    # rather than raised, so both callers word the rollback the same way — and the
    # directory is still in the store, which is what makes the rollback legal.
    (target,) = _store(tmp_path, 1)
    network = tmp_path / "network"
    network.mkdir(exist_ok=True)
    os.chmod(network, 0o500)
    try:
        unusable = cleanup.hand_off_session_dir(
            target, config_dir=tmp_path, reason="mesh-move: test", actor="mesh:test"
        )
    finally:
        os.chmod(network, 0o700)

    assert unusable.handed is False, unusable
    assert "could not be renamed" in unusable.reason, unusable
    assert target.is_dir()


# ---------------------------------------------------------------------------
# PR 2: Unified must-retain guard, bug fixes & complete cache sidecar cleanup
# ---------------------------------------------------------------------------


def _enroll_team_bridge_cos(config_dir: Path, session_id: str) -> None:
    """Create a real Team Bridge store with ``session_id`` as designated CoS."""
    from local_operator.team_bridge.store import OwnerReceipt, Store
    from local_operator.team_bridge.types import OwnerSnapshot

    store = Store(config_dir)
    owner = OwnerSnapshot(
        credential_id=1,
        account_id="acct-1",
        tenant_id="tenant-1",
        endpoint_id="ep-1",
        canonical_base_url="https://bridge.example.test",
        enrollment_generation=1,
    )
    receipt = OwnerReceipt(consent_version="v1", consent_ref="ref-1")
    store.commit_enrollment(owner, receipt, cos_session_id=session_id)


def _write_live_runtime_record(config_dir: Path, session_id: str, *, pid: int) -> Path:
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    run_dir = registry.ensure_run_dir(config_dir)
    record = SessionRecord(
        pid=pid,
        kind="tui",
        session_id=session_id,
        conversation_name="Active",
        cwd=str(config_dir),
        model_label="test-model",
        control_port=0,
        control_key="k",
        started_at=time.time(),
        heartbeat_at=time.time(),
    )
    path = run_dir / f"{pid}.json"
    path.write_text(json.dumps(record.to_json()), encoding="utf-8")
    return path


def _setup_protection_signal(tmp_path: Path, target: Path, signal: str, now: float) -> list[int]:
    """Attach one must-retain signal to ``target``; returns open flock fds to close."""
    sid = target.name
    fds: list[int] = []
    if signal == "wake_60d":
        wakes = tmp_path / "wakes"
        wakes.mkdir(exist_ok=True)
        (wakes / f"{sid}.json").write_text(
            json.dumps(
                {
                    "session_id": sid,
                    "schedules": [{"id": "w60", "next_due_at": int((now + 60 * DAY) * 1000)}],
                }
            ),
            encoding="utf-8",
        )
    elif signal == "wake_delivery":
        deliveries = tmp_path / "wakes" / "deliveries"
        deliveries.mkdir(parents=True, exist_ok=True)
        (deliveries / f"{sid}.json").write_text(
            json.dumps({"schema_version": 1, "session_id": sid, "state": "retrying"}),
            encoding="utf-8",
        )
    elif signal == "wake_trigger":
        pending = tmp_path / "wakes" / "triggers" / "pending"
        pending.mkdir(parents=True, exist_ok=True)
        (pending / f"{sid}.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "target": sid,
                    "updated_at_ms": int((now - 3600) * 1000),
                }
            ),
            encoding="utf-8",
        )
    elif signal == "wake_spooled":
        spooled = tmp_path / "wakes" / "spooled"
        spooled.mkdir(parents=True, exist_ok=True)
        (spooled / f"{sid}.json").write_text(
            json.dumps({"schema_version": 1, "session_id": sid}),
            encoding="utf-8",
        )
    elif signal == "relayed_ask_origin":
        from local_operator.asks import store as ask_store

        watcher = tmp_path / "sessions" / "s000"
        ask_store.append_event(
            watcher,
            {
                "v": ask_store.EVENT_SCHEMA,
                "kind": ask_store.EVENT_RELAYED,
                "ask_id": "relay-1",
                "at": int((now - 60) * 1000),
                "relay": {"session_id": sid, "ask_id": "orig-1"},
            },
        )
    elif signal == "open_project":
        projects = tmp_path / "projects"
        projects.mkdir(exist_ok=True)
        (projects / "proj-1.json").write_text(
            json.dumps({"id": "proj-1", "status": "active", "sessions": [sid]}),
            encoding="utf-8",
        )
    elif signal == "aida":
        aida = tmp_path / "aida"
        aida.mkdir(exist_ok=True)
        (aida / "state.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "session_id": sid,
                    "paused_at": int(now * 1000),
                }
            ),
            encoding="utf-8",
        )
    elif signal == "librarian":
        librarian = tmp_path / "librarian"
        librarian.mkdir(exist_ok=True)
        (librarian / "state.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "session_id": sid,
                    "paused_at": int(now * 1000),
                }
            ),
            encoding="utf-8",
        )
    elif signal == "team_bridge":
        _enroll_team_bridge_cos(tmp_path, sid)
    elif signal == "mesh_move_queued":
        queue = tmp_path / "network" / "queue"
        queue.mkdir(parents=True, exist_ok=True)
        (queue / f"move-{sid}.json").write_text(
            json.dumps({"session_id": sid, "phase": "queued"}),
            encoding="utf-8",
        )
    elif signal == "mesh_move_copying":
        queue = tmp_path / "network" / "queue"
        queue.mkdir(parents=True, exist_ok=True)
        (queue / f"move-{sid}.json").write_text(
            json.dumps({"session_id": sid, "phase": "copying"}),
            encoding="utf-8",
        )
    elif signal == "transcript_lock":
        import fcntl

        lock_path = target / ".transcript.lock"
        fd = os.open(os.fspath(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fds.append(fd)
    elif signal == "runtime_registry":
        _write_live_runtime_record(tmp_path, sid, pid=os.getpid())
    else:
        raise AssertionError(f"unknown signal {signal}")
    return fds


@pytest.mark.parametrize(
    "signal",
    [
        "wake_60d",
        "wake_delivery",
        "wake_trigger",
        "wake_spooled",
        "relayed_ask_origin",
        "open_project",
        "aida",
        "librarian",
        "team_bridge",
        "mesh_move_queued",
        "mesh_move_copying",
        "transcript_lock",
        "runtime_registry",
    ],
)
def test_unified_must_retain_signals_protect_parent_sessions_from_deletion(
    tmp_path: Path, signal: str
) -> None:
    """Every must-retain protection signal blocks parent-class deletion in run_cleanup."""
    _aggressive_store(tmp_path, 12)  # s000..s009 are recent; s010 & s011 are unprotected candidates
    target = tmp_path / "sessions" / "s011"
    fds = _setup_protection_signal(tmp_path, target, signal, NOW)
    try:
        result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    finally:
        for fd in fds:
            os.close(fd)
    assert target.is_dir(), f"{signal} must keep s011 from deletion"
    assert {c.session for c in result.removed} == {"s010"}
    assert any(name == "s011" for name, _reason in result.protected), result.protected


def test_expired_trigger_and_terminal_mesh_move_and_closed_project_do_not_protect(
    tmp_path: Path,
) -> None:
    """Expired triggers (>72h), terminal moves, closed projects, and dismissed relays do not pin."""
    from local_operator.asks import store as ask_store

    _aggressive_store(tmp_path, 12)  # s010 & s011 outside RECENT_KEEP
    # Expired trigger (> 72h old)
    pending = tmp_path / "wakes" / "triggers" / "pending"
    pending.mkdir(parents=True)
    (pending / "s011.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "target": "s011",
                "updated_at_ms": int((NOW - 80 * 3600) * 1000),
            }
        ),
        encoding="utf-8",
    )
    # Terminal mesh move
    queue = tmp_path / "network" / "queue"
    queue.mkdir(parents=True)
    (queue / "move-s011.json").write_text(
        json.dumps({"session_id": "s011", "phase": "cancelled"}),
        encoding="utf-8",
    )
    # Closed project
    projects = tmp_path / "projects"
    projects.mkdir()
    (projects / "done-p.json").write_text(
        json.dumps({"id": "done-p", "status": "done", "sessions": ["s011"]}),
        encoding="utf-8",
    )
    # Dismissed relayed ask
    watcher = tmp_path / "sessions" / "s000"
    ask_store.append_event(
        watcher,
        {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_RELAYED,
            "ask_id": "r-done",
            "at": int((NOW - 100) * 1000),
            "relay": {"session_id": "s011", "ask_id": "o-done"},
        },
    )
    ask_store.append_event(
        watcher,
        {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_DISMISSED,
            "ask_id": "r-done",
            "at": int((NOW - 50) * 1000),
        },
    )
    # Stale spool lock without a .json row must not protect
    spooled = tmp_path / "wakes" / "spooled"
    spooled.mkdir(parents=True)
    (spooled / ".s011.lock").write_text("", encoding="utf-8")

    result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    assert {c.session for c in result.removed} == {"s010", "s011"}


@pytest.mark.parametrize(
    "corrupt_relpath",
    [
        "aida/state.json",
        "librarian/state.json",
        "team_bridge/state.sqlite3",
        "projects/broken.json",
        "network/queue/move-s011.json",
        "wakes/triggers/pending/s011.json",
    ],
)
def test_protection_snapshot_fails_closed_on_corrupt_store_files(
    tmp_path: Path, corrupt_relpath: str
) -> None:
    """Any corrupt/unreadable protection store file aborts cleanup rather than guessing."""
    _aggressive_store(tmp_path, 12)
    bad = tmp_path / corrupt_relpath
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"<<< not valid store data >>>")

    with pytest.raises(cleanup.GuardUnavailable):
        cleanup.ProtectionSnapshot.build(tmp_path, NOW)
    result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    assert result.removed == []
    assert result.errors >= 1
    assert result.skipped and "guard unavailable" in result.skipped
    assert len(_names(tmp_path)) == 12


def test_parent_cleanup_respects_scratchpad_git_hazard(tmp_path: Path) -> None:
    """Shared scratchpad_git_hazard protects dirty scratchpad repos in parent-class cleanup too."""
    import subprocess

    _aggressive_store(tmp_path, 12)
    dirty_repo = tmp_path / "sessions" / "s011" / "scratchpad" / "repo"
    dirty_repo.mkdir(parents=True)
    git_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    subprocess.run(["git", "-C", str(dirty_repo), "init", "-q"], check=True, env=git_env)
    (dirty_repo / "uncommitted.txt").write_text("work in progress\n", encoding="utf-8")

    result = run_cleanup(tmp_path, dataclasses.replace(AGGRESSIVE, enabled=True), now=NOW)
    assert (tmp_path / "sessions" / "s011").is_dir()
    assert {c.session for c in result.removed} == {"s010"}
    assert ("s011", cleanup.SCRATCHPAD_GIT_HAZARD_REASON) in result.protected


def test_remove_scratchpad_entry_preserves_parent_dir_mtime(tmp_path: Path) -> None:
    """Emptying scratchpad/ via remove_scratchpad_entry must not stamp scratchpad/ mtime to now."""
    (target,) = _store(tmp_path, 1)
    pad = target / "scratchpad"
    pad.mkdir()
    child = pad / "stale.bin"
    child.write_bytes(b"hello")
    old = NOW - 5 * DAY
    os.utime(child, (old, old))
    os.utime(pad, (old, old))
    before_ns = pad.stat().st_mtime_ns

    assert cleanup.remove_scratchpad_entry(
        child, config_dir=tmp_path, sessions_dir=tmp_path / "sessions"
    )
    assert not child.exists()
    assert pad.stat().st_mtime_ns == before_ns


def test_bounded_dir_scan_clamps_far_future_mtime_to_ctime(tmp_path: Path) -> None:
    """Entries stamped >24h in the future clamp to st_ctime_ns; near-future (<=24h) stays recent."""
    pad = tmp_path / "pad"
    pad.mkdir()
    far_future = pad / "notes.txt"
    far_future.write_text("synthetic\n", encoding="utf-8")
    real_now = time.time()
    # Stamp +688 hours into the future (the measured QA fixture bug).
    os.utime(far_future, (real_now + 688 * 3600, real_now + 688 * 3600))
    # Evaluate 48 hours after file creation: st_ctime is real_now (48h before eval_now).
    eval_now = real_now + 48 * 3600
    fresh_since_ns = int((eval_now - 12 * 3600) * 1_000_000_000)

    _bytes, entries, newest_ns, truncated = cleanup.bounded_dir_scan(
        pad, fresh_since_ns=fresh_since_ns, strict=True, now=eval_now
    )
    assert entries == 1 and not truncated
    assert newest_ns < fresh_since_ns, "far-future mtime must clamp to st_ctime_ns"

    # Within +24h skew band (e.g. +60s ahead of eval_now) stays trusted as recent.
    near_future = pad / "near.txt"
    near_future.write_text("skew\n", encoding="utf-8")
    os.utime(near_future, (eval_now + 60, eval_now + 60))
    _bytes2, _entries2, newest2_ns, _trunc2 = cleanup.bounded_dir_scan(
        pad, fresh_since_ns=fresh_since_ns, strict=True, now=eval_now
    )
    assert newest2_ns >= fresh_since_ns


def test_drop_session_sidecars_cleans_all_derived_cache_trees(tmp_path: Path) -> None:
    """Deleting a session drops all derived cache trees for that sid without touching siblings."""
    sessions = tmp_path / "sessions"
    mark_store(sessions)
    sid = "sess11112222"
    sibling = f"{sid}2"
    target = sessions / sid
    target.mkdir()
    (target / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")

    cache = tmp_path / "cache"
    victim_files = [
        cache / "transcript_index" / f"{sid}.json",
        cache / "transcript_index" / f"{sid}.snap.0123456789abcdef0123456789abcdef.snapshot",
        cache / "transcript_index" / f"{sid}.delta.0123456789abcdef0123456789abcdef.log",
        cache / "transcript_index" / f"{sid}.publish.lock",
        cache / "transcript_index" / "read-models" / sid / "latest.json",
        cache / "transcript_index" / "read-models" / sid / "tok123.sqlite",
        cache / "transcript_index" / "read-models" / sid / ".build.lock",
        cache / "transcript_prefix" / f"{sid}.prefix.v1.bin",
        cache / "cold_replay" / f"{sid}.json",
        cache / "decompressed" / sid / "transcript.jsonl",
        cache / "decompressed" / sid / ".meta.json",
        cache / "code_requests" / f"{sid}.json",
        cache / "code_requests" / ".dirty" / f"{sid}.json",
    ]
    sibling_files = [
        cache / "transcript_index" / f"{sibling}.json",
        cache / "transcript_index" / "read-models" / sibling / "latest.json",
        cache / "transcript_prefix" / f"{sibling}.prefix.v1.bin",
        cache / "cold_replay" / f"{sibling}.json",
        cache / "decompressed" / sibling / "transcript.jsonl",
        cache / "code_requests" / f"{sibling}.json",
        cache / "code_requests" / ".dirty" / f"{sibling}.json",
    ]
    for path in [*victim_files, *sibling_files]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("cached\n", encoding="utf-8")

    assert remove_session_dir(
        target, config_dir=tmp_path, policy="test", reason="cache-drop", actor="test"
    )
    for path in victim_files:
        assert not path.exists(), f"leaked cache sidecar {path}"
    for path in sibling_files:
        assert path.exists(), f"sibling session cache must stay untouched: {path}"
    # Directories themselves are left in place (regular-file S_ISREG unlinks only, no rmdir/rmtree).
    assert (cache / "transcript_index" / "read-models" / sid).is_dir()
    assert (cache / "decompressed" / sid).is_dir()


def test_corrupt_asks_jsonl_fails_closed_for_target_and_watcher_sessions(tmp_path: Path) -> None:
    """B1: Corrupt JSON, non-dict JSON, invalid UTF-8, or symlink asks.jsonl fails closed."""
    sessions = tmp_path / "sessions"
    mark_store(sessions)
    now = time.time()

    target = sessions / "target-sess"
    watcher = sessions / "watcher-sess"
    bystander = sessions / "bystander-sess"
    for d in (target, watcher, bystander):
        d.mkdir()
        (d / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")

    # 1. Empty / whitespace-only regular asks.jsonl is valid and has no open asks.
    (target / "asks.jsonl").write_text("  \n\n", encoding="utf-8")
    assert cleanup._has_open_asks(target) is False
    origins, unreadable = cleanup._relayed_ask_origins(tmp_path, now)
    assert origins == frozenset()
    assert unreadable is None

    # 2. Readable (0644) corrupt JSON on the target session itself fails closed.
    (target / "asks.jsonl").write_text('{"ask_id": "a1", broken\n', encoding="utf-8")
    (target / "asks.jsonl").chmod(0o644)
    assert cleanup._has_open_asks(target) is True
    snap = cleanup.ProtectionSnapshot.build(tmp_path, now, include_recent_keep=False)
    assert (
        cleanup.session_deletion_protection(
            target, tmp_path, now, snapshot=snap, include_recent=False
        )
        == cleanup._OPEN_ASK_GUARD
    )
    # Watcher scan also fails closed, protecting every other session in the store.
    assert snap.relayed_ask_origins_unreadable is not None
    assert (
        cleanup.session_deletion_protection(
            bystander, tmp_path, now, snapshot=snap, include_recent=False
        )
        == cleanup.RELAYED_ASK_UNREADABLE_REASON
    )

    # 3. Non-dict JSON and invalid UTF-8 bytes on a watcher session fail closed too.
    (target / "asks.jsonl").unlink()
    (watcher / "asks.jsonl").write_text("[1, 2, 3]\n", encoding="utf-8")
    (watcher / "asks.jsonl").chmod(0o644)
    assert cleanup._has_open_asks(watcher) is True
    _origins_nd, unreadable_nd = cleanup._relayed_ask_origins(tmp_path, now)
    assert unreadable_nd is not None

    (watcher / "asks.jsonl").write_bytes(b"\xff\xfe\n")
    (watcher / "asks.jsonl").chmod(0o644)
    assert cleanup._has_open_asks(watcher) is True
    _origins_utf8, unreadable_utf8 = cleanup._relayed_ask_origins(tmp_path, now)
    assert unreadable_utf8 is not None

    # 4. Symlink asks.jsonl fails closed without following the target (even if target is empty).
    (watcher / "asks.jsonl").unlink()
    outside = tmp_path / "empty-outside.jsonl"
    outside.write_text("", encoding="utf-8")
    (watcher / "asks.jsonl").symlink_to(outside)
    assert cleanup._has_open_asks(watcher) is True
    snap_sym = cleanup.ProtectionSnapshot.build(tmp_path, now, include_recent_keep=False)
    assert snap_sym.relayed_ask_origins_unreadable is not None
    assert (
        cleanup.session_deletion_protection(
            bystander, tmp_path, now, snapshot=snap_sym, include_recent=False
        )
        == cleanup.RELAYED_ASK_UNREADABLE_REASON
    )


def test_drop_session_sidecars_skips_contended_transcript_and_read_model_locks(
    tmp_path: Path,
) -> None:
    """M2: Contended transcript_index/read-models flocks leave locks and companions intact."""
    import fcntl

    sessions = tmp_path / "sessions"
    mark_store(sessions)
    cache = tmp_path / "cache"

    # Case 1: Contended publish.lock and read-models/.build.lock.
    sid_busy = "sessbusy1111"
    target_busy = sessions / sid_busy
    target_busy.mkdir()
    (target_busy / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")

    ti_json = cache / "transcript_index" / f"{sid_busy}.json"
    ti_pub_lock = cache / "transcript_index" / f"{sid_busy}.publish.lock"
    ti_bld_lock = cache / "transcript_index" / f"{sid_busy}.build.lock"
    rm_dir = cache / "transcript_index" / "read-models" / sid_busy
    rm_lock = rm_dir / ".build.lock"
    rm_latest = rm_dir / "latest.json"
    rm_sqlite = rm_dir / "tok123.sqlite"
    for path in (ti_json, ti_pub_lock, ti_bld_lock, rm_lock, rm_latest, rm_sqlite):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data\n", encoding="utf-8")

    fd_pub = os.open(os.fspath(ti_pub_lock), os.O_RDWR)
    fd_rm = os.open(os.fspath(rm_lock), os.O_RDWR)
    try:
        fcntl.flock(fd_pub, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd_rm, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert remove_session_dir(
            target_busy, config_dir=tmp_path, policy="test", reason="contended", actor="test"
        )
        assert not target_busy.exists()
        # Both contended lock files and their companion files stay untouched.
        for kept in (ti_json, ti_pub_lock, ti_bld_lock, rm_lock, rm_latest, rm_sqlite):
            assert kept.is_file(), f"contended sidecar must stay untouched: {kept}"
    finally:
        os.close(fd_pub)
        os.close(fd_rm)

    # Case 2: Contended transcript_index/<sid>.build.lock also protects companions.
    sid_bld = "sessbld2222"
    target_bld = sessions / sid_bld
    target_bld.mkdir()
    (target_bld / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")
    bld_json = cache / "transcript_index" / f"{sid_bld}.json"
    bld_lock = cache / "transcript_index" / f"{sid_bld}.build.lock"
    bld_json.write_text("data\n", encoding="utf-8")
    bld_lock.write_text("", encoding="utf-8")
    fd_bld = os.open(os.fspath(bld_lock), os.O_RDWR)
    try:
        fcntl.flock(fd_bld, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert remove_session_dir(
            target_bld, config_dir=tmp_path, policy="test", reason="contended-bld", actor="test"
        )
        assert bld_json.is_file() and bld_lock.is_file()
    finally:
        os.close(fd_bld)

    # Case 3: When locks are uncontended, locks AND companion files are removed cleanly.
    sid_free = "sessfree3333"
    target_free = sessions / sid_free
    target_free.mkdir()
    (target_free / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")
    free_files = [
        cache / "transcript_index" / f"{sid_free}.json",
        cache / "transcript_index" / f"{sid_free}.publish.lock",
        cache / "transcript_index" / f"{sid_free}.build.lock",
        cache / "transcript_index" / "read-models" / sid_free / ".build.lock",
        cache / "transcript_index" / "read-models" / sid_free / "latest.json",
        cache / "transcript_index" / "read-models" / sid_free / "tok999.sqlite",
    ]
    for path in free_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data\n", encoding="utf-8")
    assert remove_session_dir(
        target_free, config_dir=tmp_path, policy="test", reason="uncontended", actor="test"
    )
    for path in free_files:
        assert not path.exists(), f"uncontended sidecar should be removed: {path}"


def test_open_project_sessions_skips_dotfiles_and_symlinks(tmp_path: Path) -> None:
    """m2: open_project_sessions ignores dot-prefixed temp files and symlinks in projects/."""
    from local_operator.session import delegated_retention as dr

    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    # Dotfile temp/lock write (even malformed JSON) must be ignored.
    (projects_dir / ".inflight.json").write_text("{truncated", encoding="utf-8")
    # Symlink outside projects/ must never be followed.
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"status": "active", "sessions": ["escaped"]}), encoding="utf-8")
    (projects_dir / "linked.json").symlink_to(outside)
    # Regular open project file is read normally.
    (projects_dir / "real.json").write_text(
        json.dumps({"status": "active", "sessions": ["sess-open"]}), encoding="utf-8"
    )

    assert cleanup.open_project_sessions(tmp_path) == frozenset({"sess-open"})
    assert dr.open_project_sessions(tmp_path) == {"sess-open"}
