"""The DELEGATED class of ``session.cleanup``: what may go, and every reason it must not.

The asymmetry is the one ``test_cleanup.py`` opens with: a kept directory costs
bytes, a removed one costs somebody a result. So most of these are NEGATIVE
controls, one per protection rule, each built so that deleting the rule from
``session/delegated_retention.py`` turns it red (the two that guard the most —
the parent-alive rule and the scratchpad git guard — were mutated by hand and
seen failing; see the PR body).

Every store here is a ``tmp_path`` config root with a store marker; nothing
touches the operator's real one.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator.session import delegated_retention as dr
from local_operator.session.cleanup import (
    CLEANUP_LOG_NAME,
    CleanupPolicy,
    clamp_delegated_hours,
    mark_store,
    policy_from_config,
    remove_scratchpad_entry,
    run_cleanup,
)

HOUR = 3600.0
NOW = time.time()
ON = CleanupPolicy(delegated_enabled=True, delegated_max_age_hours=48)


def _provider(policy: CleanupPolicy = ON):
    return lambda: policy


def _mk(
    root: Path,
    name: str,
    origin: str | None = "subagent",
    age_h: float | None = 100.0,
    *,
    roster: list[str] | None = None,
    **details: object,
) -> Path:
    directory = root / "sessions" / name
    directory.mkdir(parents=True, exist_ok=True)
    if origin is not None:
        (directory / "origin.json").write_text(json.dumps({"origin": origin, **details}))
    if age_h is not None:
        transcript = directory / "transcript.jsonl"
        transcript.write_text('{"type":"message"}\n')
        os.utime(transcript, (NOW - age_h * HOUR, NOW - age_h * HOUR))
    if roster is not None:
        records = [{"session_dir": str(root / "sessions" / child)} for child in roster]
        (directory / dr.ROSTER_NAME).write_text(json.dumps({"version": 1, "records": records}))
    return directory


@pytest.fixture
def root(tmp_path: Path) -> Path:
    mark_store(tmp_path / "sessions")
    return tmp_path


def _names(root: Path) -> set[str]:
    return {p.name for p in (root / "sessions").iterdir() if p.is_dir()}


#: How old an IDLE pad's content is in these fixtures: past every grace and window
#: the content layer uses, so a pad that a test does not deliberately touch models
#: the real store's "untouched for days" state rather than "written a millisecond
#: ago by the fixture itself".
IDLE_PAD_AGE_S = 100 * HOUR


def _idle_pads(root: Path) -> None:
    """Backdate every scratchpad entry under ``root`` to ``NOW - IDLE_PAD_AGE_S``.

    Fixtures create files by writing them, which stamps them with the wall clock;
    the content layer's whole-pad recency floor reads exactly that, so an
    unadjusted fixture would describe a pad being written at this instant while
    the test means "idle for days". TRANSCRIPTS AND MAIL ARE DELIBERATELY NOT
    TOUCHED: their mtimes are the session's activity clock, which every test sets
    explicitly through ``age_h``. A test that needs a genuinely fresh pad entry
    (the recency-floor tests, the stale-output freshness cases) passes
    ``idle=False`` and ages the entries it cares about itself.
    """
    stamp = NOW - IDLE_PAD_AGE_S
    for pad in sorted((root / "sessions").glob("*/scratchpad")):
        for path in sorted(pad.rglob("*"), reverse=True):
            try:
                # SYMLINKS INCLUDED (review round 5, R5-4): skipping them left a
                # fixture's links stamped "now", so a test about the link guard
                # passed because the recency floor kept the pad first. Their own
                # mtime is set, never the target's.
                os.utime(path, (stamp, stamp), follow_symlinks=False)
            except OSError:
                continue
        try:
            os.utime(pad, (stamp, stamp), follow_symlinks=False)
        except OSError:
            continue


def _pass(root: Path, *, idle: bool = True, **kwargs: Any) -> dr.DelegatedResult:
    kwargs.setdefault("now", NOW)
    kwargs.setdefault("removal_pause_s", 0)
    if idle:
        _idle_pads(root)
    return dr.run_delegated_pass(root, kwargs.pop("policy", _provider()), **kwargs)


def _report(sessions_dir: Path, *, idle: bool = True, **kwargs: Any) -> dr.NonGitCopyReport:
    """``scan_non_git_copies`` over an idle store (see :func:`_idle_pads`)."""
    if idle:
        _idle_pads(sessions_dir.parent)
    return dr.scan_non_git_copies(sessions_dir, **kwargs)


def _kept(result: dr.DelegatedResult) -> dict[str, str]:
    return dict(result.protected)


# --------------------------------------------------------------------------
# The class split: one predicate, both directions
# --------------------------------------------------------------------------


def test_only_the_reapable_origins_go_and_every_other_class_survives(root: Path) -> None:
    """Survival, not predicate values: each directory is still on disk.

    The reap set is ``cleanup.deletable_origins()``, an ALLOW-LIST — deliberately
    not the negation of the visibility predicate. That inversion is the defect
    this pins: it made every origin minted by a later code path deletable by
    default, and reaped a hidden-but-operator-owned origin nobody had decided
    to reap.
    """
    for name, origin in (("sub", "subagent"), ("shell", "agent-shell")):
        _mk(root, name, origin)
    # Hidden, but never reapable: the operator's own configuration run and a
    # value this build does not know. Both fail CLOSED.
    _mk(root, "config", "agent-config")
    _mk(root, "future", "some-origin-minted-next-year")
    for name, origin in (("user", None), ("fork", "fork"), ("ws", "agent-workstream")):
        _mk(root, name, origin, age_h=24 * 300)
    result = _pass(root)
    assert {c.session for c in result.removed} == {"sub", "shell"}
    assert _names(root) == {"config", "future", "user", "fork", "ws"}
    assert result.kept_by_origin == 2
    assert set(result.kept_by_origin_names) == {"config", "future"}


def test_an_agent_config_run_is_never_reaped(root: Path) -> None:
    """A stated DISPOSITION, not an inherited one.

    The operator starts configuration runs from the Agents page, so the run is
    the operator's own chore: reaping it is irreversible, keeping it costs a few
    kilobytes. It is hidden (not in ``resume.USER_ORIGINS``, so no listing shows
    it) AND kept (not in ``deletable_origins()``) — two answers on purpose.
    """
    _mk(root, "config", "agent-config", age_h=24 * 400)
    assert _pass(root, dry_run=True).removed == []
    assert _pass(root).removed == []
    assert "config" in _names(root)


def test_an_agent_config_run_is_not_the_parent_class_either(root: Path) -> None:
    """Kept by BOTH policies: the parent scan stays blind to it.

    A kept-but-hidden origin must not fall through to the parent class, whose
    limits could remove it instead. It belongs to neither removal path.
    """
    _mk(root, "config", "agent-config", age_h=24 * 400)
    parent = run_cleanup(
        root,
        CleanupPolicy(enabled=True, max_sessions=1, max_total_bytes=1, remove_empty=True),
        now=NOW,
        dry_run=True,
    )
    assert parent.scanned == 0
    assert {c.session for c in parent.chosen} == set()


def test_an_unknown_origin_is_kept_because_ambiguity_fails_closed(root: Path) -> None:
    """A value present in ``origin.json`` but not in the reap set is NOT deletable.

    Same direction as an empty marker: it may cost disk, never a session nobody
    can recover. It is also invisible to the parent class (hidden), so neither
    policy removes it.
    """
    _mk(root, "future", "agent-future-thing", age_h=24 * 400)
    assert _pass(root).removed == []
    assert "future" in _names(root)
    parent = run_cleanup(
        root, CleanupPolicy(enabled=True, max_total_bytes=1), now=NOW, dry_run=True
    )
    assert parent.scanned == 0


def test_a_missing_origin_marker_is_the_users_own_and_survives(root: Path) -> None:
    _mk(root, "plain", origin=None, age_h=24 * 400)
    assert _pass(root).removed == []
    assert "plain" in _names(root)


def test_an_agent_workstream_ten_times_past_the_cutoff_is_never_delegated(root: Path) -> None:
    """The sidebar lists it, so it is the parent class (USER_ORIGINS)."""
    _mk(root, "ws", "agent-workstream", age_h=48 * 10)
    result = _pass(root, dry_run=True)
    assert result.removed == [] and "ws" not in _kept(result)
    assert _pass(root).removed == [] and "ws" in _names(root)


def test_an_unreadable_origin_reads_as_the_users_own(root: Path) -> None:
    directory = _mk(root, "garbled", None)
    (directory / "origin.json").write_text("{not json")
    assert _pass(root).removed == []
    assert "garbled" in _names(root)


def test_the_parent_class_scan_no_longer_sees_delegated_sessions(root: Path) -> None:
    """max_total_bytes / max_inactive_days / remove_empty iterate parent dirs only."""
    for index in range(5):
        _mk(
            root,
            f"user{index}",
            None,
            age_h=24 * 40 + index,
        )
    big = _mk(root, "bigsub", "subagent", age_h=24 * 90)
    (big / "blob").write_bytes(b"x" * 500_000)
    empty_sub = _mk(root, "emptysub", "subagent", age_h=None)
    policy = CleanupPolicy(
        enabled=True,
        max_total_bytes=1,
        max_inactive_days=1,
        remove_empty=True,
        delegated_enabled=False,
    )
    result = run_cleanup(root, policy, now=NOW, dry_run=True)
    seen = {c.session for c in result.chosen} | {n for n, _ in result.protected}
    assert "bigsub" not in seen and "emptysub" not in seen
    assert big.exists() and empty_sub.exists()
    assert result.scanned == 5  # the five user sessions, nothing else


# --------------------------------------------------------------------------
# Age: the window, the 2h floor, and the clock of a never-active directory
# --------------------------------------------------------------------------


def test_a_session_inside_the_window_is_kept_and_one_outside_goes(root: Path) -> None:
    _mk(root, "fresh", age_h=47)
    _mk(root, "stale", age_h=49)
    result = _pass(root)
    assert [c.session for c in result.removed] == ["stale"]
    assert "fresh" in _names(root)


def test_a_one_hour_old_session_survives_even_the_minimum_window(root: Path) -> None:
    _mk(root, "young", age_h=1)
    assert _pass(root, policy=_provider(CleanupPolicy(delegated_max_age_hours=2))).removed == []
    assert "young" in _names(root)


def test_the_window_is_configurable_up_and_down(root: Path) -> None:
    _mk(root, "a", age_h=3)
    _mk(root, "b", age_h=100)
    assert [
        c.session
        for c in _pass(root, policy=_provider(CleanupPolicy(delegated_max_age_hours=720))).removed
    ] == []
    removed = _pass(root, policy=_provider(CleanupPolicy(delegated_max_age_hours=2))).removed
    assert {c.session for c in removed} == {"a", "b"}


def test_an_abandoned_directory_is_clocked_by_created_at_then_mtime(root: Path) -> None:
    old = _mk(root, "old", age_h=None)
    (old / "created_at.json").write_text(str(NOW - 200 * HOUR))
    young = _mk(root, "young", age_h=None)
    (young / "created_at.json").write_text(str(NOW - 1 * HOUR))
    bare = _mk(root, "bare", age_h=None)  # no created_at, brand-new mtime => inside the window
    removed = _pass(root).removed
    assert [c.session for c in removed] == ["old"]
    assert young.exists() and bare.exists()


def test_a_directory_with_no_clock_is_kept(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mk(root, "noclock", age_h=None)
    monkeypatch.setattr(dr, "_clock_without_activity", lambda *_args: None)
    assert _pass(root).removed == []
    assert "noclock" in _names(root)


def test_a_sane_birth_stamp_is_believed(root: Path) -> None:
    """Positive control for the implausible cases below: the stamp IS the clock."""
    directory = _mk(root, "sane", "subagent", age_h=None)
    marker = directory / "created_at.json"
    marker.write_text(json.dumps(NOW - 400 * HOUR))
    old = NOW - 400 * HOUR
    os.utime(marker, (old, old))
    os.utime(directory, (old, old))
    assert [c.session for c in _pass(root).removed] == ["sane"]
    assert "sane" not in _names(root)


@pytest.mark.parametrize(
    "stamp",
    [0.0, -1.0, 1.7e8, 1_000_000_000_000.0, 10**400, float("nan"), float("inf")],
    ids=[
        "zero",
        "negative",
        "truncated-epoch",
        "far-future",
        "too-large-for-float",
        "nan",
        "inf",
    ],
)
def test_an_implausible_birth_stamp_is_no_clock_and_the_session_survives(
    root: Path, stamp: float
) -> None:
    """A positive-but-garbage ``created_at`` used to rank as MAXIMALLY OLD.

    So a truncated epoch (``1.7e8`` is 1975) was the first thing reaped — the
    inverse of safe. The stamp is now believed only inside a plausible window
    (:data:`dr.MIN_PLAUSIBLE_BIRTH` .. now + ``MAX_BIRTH_SKEW_S``); outside it the
    directory has no clock and is kept.

    The mtimes are pushed OLD deliberately: that is what makes this a real
    control rather than a coincidence. A fallback to mtime would remove the
    session, so survival proves the stamp was REJECTED, not merely outranked.
    """
    directory = _mk(root, "odd", "subagent", age_h=None)
    marker = directory / "created_at.json"
    marker.write_text(json.dumps(stamp))
    old = NOW - 400 * HOUR
    os.utime(marker, (old, old))
    os.utime(directory, (old, old))
    assert _pass(root).removed == []
    assert "odd" in _names(root)


def test_an_unreadable_birth_marker_still_takes_the_mtime_clock(root: Path) -> None:
    """Only a PRESENT-but-implausible value is rejected; a corrupt marker is not it.

    A marker that does not parse holds no stamp to contradict the fallback, so
    the mtime clock stands (an old one still reaps, which is the pre-existing
    behaviour this change deliberately leaves alone).
    """
    directory = _mk(root, "garbled", "subagent", age_h=None)
    marker = directory / "created_at.json"
    marker.write_text("{not a number")
    old = NOW - 400 * HOUR
    os.utime(marker, (old, old))
    os.utime(directory, (old, old))
    assert [c.session for c in _pass(root).removed] == ["garbled"]


def test_a_sidecar_write_does_not_move_the_clock(root: Path) -> None:
    directory = _mk(root, "s", age_h=100)
    (directory / "title-scan.json").write_text("{}")  # a boot's sentinel
    (directory / "turn-journal.json").write_text("{}")
    assert [c.session for c in _pass(root).removed] == ["s"]


# --------------------------------------------------------------------------
# The hard guards
# --------------------------------------------------------------------------


def test_a_live_claim_keeps_the_session(root: Path) -> None:
    directory = _mk(root, "live")
    (directory / ".session.pid").write_text(str(os.getpid()))
    result = _pass(root)
    assert result.removed == [] and "live" in _names(root)
    assert _kept(result)["live"] == "claimed by a live process"


def test_a_dead_claim_does_not_keep_it(root: Path) -> None:
    directory = _mk(root, "dead")
    (directory / ".session.pid").write_text("999999999")
    assert [c.session for c in _pass(root).removed] == ["dead"]


def test_an_armed_wake_keeps_it_and_a_stopped_one_does_not(root: Path) -> None:
    _mk(root, "armed")
    _mk(root, "dormant")
    wakes = root / "wakes"
    wakes.mkdir()
    (wakes / "armed.json").write_text(json.dumps({"schedules": [{"id": "w1"}]}))
    (wakes / "dormant.json").write_text(json.dumps({"stopped_at": 1, "schedules": [{"id": "w1"}]}))
    result = _pass(root)
    assert _kept(result) == {"armed": "has an armed wake"}
    assert [c.session for c in result.removed] == ["dormant"]


def test_an_armed_monitor_keeps_it(root: Path) -> None:
    _mk(root, "watched")
    (root / "monitors").mkdir()
    (root / "monitors" / "watched.json").write_text(
        json.dumps({"monitors": [{"id": "m1", "every_ms": 60000}]})
    )
    result = _pass(root)
    assert result.removed == [] and _kept(result) == {"watched": "has an armed monitor"}


def test_a_corrupt_monitor_entry_keeps_it(root: Path) -> None:
    _mk(root, "watched")
    (root / "monitors").mkdir()
    (root / "monitors" / "watched.json").write_text("{nope")
    assert _pass(root).removed == []


def test_unread_spooled_mail_keeps_it(root: Path) -> None:
    directory = _mk(root, "mail")
    inbox = directory / "inbox.jsonl"
    inbox.write_text('{"x":1}\n')
    os.utime(inbox, (NOW - 100 * HOUR, NOW - 100 * HOUR))
    result = _pass(root)
    assert result.removed == [] and _kept(result) == {"mail": "has unread spooled mail"}


def test_the_current_session_is_kept(root: Path) -> None:
    directory = _mk(root, "me")
    result = _pass(root, live_dir=directory)
    assert result.removed == [] and _kept(result) == {"me": "the current session"}


def test_a_session_that_moves_after_the_scan_is_kept(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _mk(root, "wakes-up")
    real = dr._evaluate

    def touch_then_evaluate(cand, **kw):  # type: ignore[no-untyped-def]
        os.utime(directory / "transcript.jsonl", (NOW, NOW))
        return real(cand, **kw)

    monkeypatch.setattr(dr, "_evaluate", touch_then_evaluate)
    result = _pass(root)
    assert result.removed == [] and _kept(result) == {"wakes-up": "active since the scan"}


def test_a_guard_that_raises_keeps_the_session(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mk(root, "boom")
    monkeypatch.setattr(
        "local_operator.session.cleanup._has_spooled_mail",
        lambda _d: (_ for _ in ()).throw(RuntimeError("x")),
    )
    result = _pass(root)
    assert result.removed == [] and "boom" in _names(root)


def test_an_unmarked_store_removes_nothing(tmp_path: Path) -> None:
    _mk(tmp_path, "s")  # no store marker
    result = _pass(tmp_path)
    assert result.removed == [] and "s" in _names(tmp_path)


# --------------------------------------------------------------------------
# THE PARENT-ALIVE RULE
# --------------------------------------------------------------------------


def test_a_child_of_a_parent_active_inside_the_window_is_protected(root: Path) -> None:
    _mk(root, "parent", None, age_h=10, roster=["kid"])
    _mk(root, "kid")
    result = _pass(root)
    assert result.removed == [] and _kept(result) == {"kid": "parent session still active"}


def test_a_child_of_a_parent_idle_past_the_window_is_reapable(root: Path) -> None:
    _mk(root, "parent", None, age_h=24 * 5, roster=["kid"])
    _mk(root, "kid")
    assert [c.session for c in _pass(root).removed] == ["kid"]


def test_a_child_of_a_live_parent_is_protected_whatever_its_age(root: Path) -> None:
    parent = _mk(root, "parent", None, age_h=24 * 30, roster=["kid"])
    (parent / ".session.pid").write_text(str(os.getpid()))
    _mk(root, "kid")
    assert _pass(root).removed == []


def test_a_child_with_no_roster_edge_is_reapable(root: Path) -> None:
    _mk(root, "orphan")
    assert [c.session for c in _pass(root).removed] == ["orphan"]


def test_any_active_parent_is_enough(root: Path) -> None:
    _mk(root, "idle-parent", None, age_h=24 * 9, roster=["kid"])
    _mk(root, "active-parent", None, age_h=3, roster=["kid"])
    _mk(root, "kid")
    assert _pass(root).removed == []


def test_protection_is_transitive_through_a_protected_child(root: Path) -> None:
    _mk(root, "parent", None, age_h=5, roster=["child"])
    _mk(root, "child", age_h=100, roster=["grandchild"])
    _mk(root, "grandchild")
    result = _pass(root)
    assert result.removed == []
    assert set(_kept(result)) == {"child", "grandchild"}


def test_a_hidden_parent_inside_the_window_protects_its_children(root: Path) -> None:
    _mk(root, "orchestrator", "subagent", age_h=5, roster=["worker"])
    _mk(root, "worker")
    assert _pass(root).removed == []


def test_a_corrupt_roster_of_a_recent_parent_skips_the_whole_pass(root: Path) -> None:
    parent = _mk(root, "parent", None, age_h=5)
    (parent / dr.ROSTER_NAME).write_text("{truncated")
    _mk(root, "kid")
    result = _pass(root)
    assert result.removed == [] and result.skipped and result.skipped.startswith("skipped:")
    assert result.errors == 1 and "kid" in _names(root)


def test_a_corrupt_roster_of_an_idle_parent_is_not_consulted(root: Path) -> None:
    """Only live/recent parents' rosters are read (the 6 MB rosters are never opened)."""
    parent = _mk(root, "parent", None, age_h=24 * 9)
    (parent / dr.ROSTER_NAME).write_text("{truncated")
    _mk(root, "kid")
    assert [c.session for c in _pass(root).removed] == ["kid"]


def test_rosters_of_idle_parents_are_never_opened(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(20):
        _mk(root, f"idle{index}", None, age_h=24 * 9, roster=["kid"])
    _mk(root, "kid")
    opened: list[str] = []
    real = dr._read_json
    monkeypatch.setattr(dr, "_read_json", lambda p: (opened.append(str(p)), real(p))[1])
    dr._FILE_CACHE.clear()
    _pass(root)
    assert opened == []


def test_the_roster_cache_is_keyed_on_mtime_and_size(root: Path) -> None:
    parent = _mk(root, "parent", None, age_h=5, roster=["a"])
    _mk(root, "a")
    dr._FILE_CACHE.clear()
    assert dr.roster_children(parent / dr.ROSTER_NAME) == {"a"}
    (parent / dr.ROSTER_NAME).write_text(
        json.dumps({"version": 1, "records": [{"session_dir": "/x/a"}, {"session_dir": "/x/b"}]})
    )
    assert dr.roster_children(parent / dr.ROSTER_NAME) == {"a", "b"}


# --------------------------------------------------------------------------
# Open projects
# --------------------------------------------------------------------------


def _project(root: Path, name: str, status: str, sessions: list[str]) -> None:
    (root / "projects").mkdir(exist_ok=True)
    (root / "projects" / f"{name}.json").write_text(
        json.dumps({"id": name, "status": status, "sessions": sessions})
    )


def test_a_session_of_an_open_project_is_kept_and_a_closed_one_is_not(root: Path) -> None:
    _mk(root, "open")
    _mk(root, "closed")
    _mk(root, "archived")
    _project(root, "p1", "active", ["open"])
    _project(root, "p2", "done", ["closed"])
    _project(root, "p3", "archived", ["archived"])
    result = _pass(root)
    assert _kept(result) == {"open": "linked to an open project"}
    assert {c.session for c in result.removed} == {"closed", "archived"}


def test_a_project_with_no_status_counts_as_open(root: Path) -> None:
    _mk(root, "s")
    (root / "projects").mkdir()
    (root / "projects" / "p.json").write_text(json.dumps({"sessions": ["s"]}))
    assert _pass(root).removed == []


def test_children_of_a_project_linked_parent_are_not_additionally_pinned(root: Path) -> None:
    """Documented: only the parent-alive rule protects them."""
    _mk(root, "parent", None, age_h=24 * 9, roster=["kid"])
    _mk(root, "kid")
    _project(root, "p", "active", ["parent"])
    assert [c.session for c in _pass(root).removed] == ["kid"]


def test_an_unreadable_project_file_skips_the_pass(root: Path) -> None:
    _mk(root, "s")
    (root / "projects").mkdir()
    (root / "projects" / "p.json").write_text("{nope")
    result = _pass(root)
    assert result.removed == [] and result.skipped and "projects/p.json" in result.skipped


# --------------------------------------------------------------------------
# Scratchpad git
# --------------------------------------------------------------------------

_GIT = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_SYSTEM": "/dev/null",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}


def _git(directory: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(directory), *args],
        check=True,
        capture_output=True,
        env={**os.environ, **_GIT},
    )


def _repo(
    root: Path, session: str, *, commit: bool, dirty: bool, pushed: bool, sub: str = "repo"
) -> Path:
    repo = root / "sessions" / session / "scratchpad" / sub
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "f").write_text("x")
    if commit:
        _git(repo, "add", "f")
        _git(repo, "commit", "-qm", "c")
    if pushed:
        remote = root / f"remote-{session}.git"
        subprocess.run(
            ["git", "init", "-q", "--bare", str(remote)], check=True, env={**os.environ, **_GIT}
        )
        _git(repo, "remote", "add", "origin", str(remote))
        _git(repo, "push", "-q", "origin", "HEAD")
    if not dirty and commit:
        pass
    elif dirty and commit:
        (repo / "g").write_text("y")
    return repo


def test_a_dirty_scratchpad_repo_keeps_the_session_and_warns(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _mk(root, "dirty")
    _repo(root, "dirty", commit=False, dirty=True, pushed=False)
    with caplog.at_level("WARNING"):
        result = _pass(root)
    assert result.removed == []
    assert _kept(result) == {"dirty": "scratchpad git repo has uncommitted/unpushed work"}
    assert any(
        "keeping dirty: scratchpad repo" in r.message and "uncommitted/unpushed work" in r.message
        for r in caplog.records
    )


def test_an_unpushed_commit_keeps_the_session(root: Path) -> None:
    _mk(root, "unpushed")
    _repo(root, "unpushed", commit=True, dirty=False, pushed=False)
    assert _pass(root).removed == []


def test_a_clean_fully_pushed_repo_does_not_keep_the_session(root: Path) -> None:
    _mk(root, "clean")
    _repo(root, "clean", commit=True, dirty=False, pushed=True)
    assert [c.session for c in _pass(root).removed] == ["clean"]


def test_dirty_after_a_push_keeps_the_session(root: Path) -> None:
    _mk(root, "later")
    _repo(root, "later", commit=True, dirty=True, pushed=True)
    assert _pass(root).removed == []


def test_a_nested_linked_worktree_git_file_counts(root: Path) -> None:
    _mk(root, "wt")
    nested = root / "sessions" / "wt" / "scratchpad" / "a" / "b" / "checkout"
    nested.mkdir(parents=True)
    (nested / ".git").write_text("gitdir: /nonexistent/place\n")
    assert _pass(root).removed == []  # git cannot inspect it => keep


def test_git_missing_or_timing_out_keeps_the_session(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mk(root, "nogit")
    _repo(root, "nogit", commit=True, dirty=False, pushed=True)
    monkeypatch.setattr(dr, "_git", lambda *a: (_ for _ in ()).throw(FileNotFoundError("git")))
    assert _pass(root).removed == []
    monkeypatch.setattr(
        dr, "_git", lambda *a: (_ for _ in ()).throw(subprocess.TimeoutExpired("git", 5))
    )
    assert _pass(root).removed == []


def test_a_repo_below_the_depth_limit_is_not_searched_but_a_shallow_one_is(root: Path) -> None:
    _mk(root, "deep")
    deep = root / "sessions" / "deep" / "scratchpad" / "a" / "b" / "c" / "d" / "e"
    deep.mkdir(parents=True)
    (deep / ".git").mkdir()
    assert dr.scratchpad_git_hazard(root / "sessions" / "deep") is None  # depth 5 > 4
    shallow = root / "sessions" / "deep" / "scratchpad" / "a" / "b" / "c" / "d"
    (shallow / ".git").write_text("gitdir: /nonexistent\n")
    assert dr.scratchpad_git_hazard(root / "sessions" / "deep") is not None


def test_dependency_trees_are_skipped(root: Path) -> None:
    _mk(root, "deps")
    inner = root / "sessions" / "deps" / "scratchpad" / "node_modules" / "pkg"
    inner.mkdir(parents=True)
    (inner / ".git").write_text("gitdir: /nonexistent\n")
    assert dr.scratchpad_git_hazard(root / "sessions" / "deps") is None


def test_exceeding_the_entry_cap_keeps_the_session(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mk(root, "huge")
    pad = root / "sessions" / "huge" / "scratchpad"
    pad.mkdir()
    for index in range(30):
        (pad / f"f{index}").write_text("x")
    monkeypatch.setattr(dr, "SCRATCH_MAX_ENTRIES", 10)
    assert dr.scratchpad_git_hazard(root / "sessions" / "huge") is not None
    assert _pass(root).removed == []


def test_a_scratchpad_without_repos_costs_no_git_call(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mk(root, "plain")
    (root / "sessions" / "plain" / "scratchpad").mkdir()
    (root / "sessions" / "plain" / "scratchpad" / "notes.md").write_text("hi")
    monkeypatch.setattr(dr, "_git", lambda *a: pytest.fail("git must not run"))
    assert [c.session for c in _pass(root).removed] == ["plain"]


def test_git_runs_with_a_scrubbed_environment() -> None:
    env = dr._git_env()
    assert "XPC_FLAGS" not in env
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_CONFIG_SYSTEM"] == "/dev/null" and env["GIT_TERMINAL_PROMPT"] == "0"


def test_the_scrubbed_env_cannot_reach_the_system_credential_helper(tmp_path: Path) -> None:
    """Prove it against real git: NOSYSTEM, not SYSTEM, drops the system layer.

    ``GIT_CONFIG_SYSTEM=/dev/null`` is not enough on macOS. Apple Git reads a
    SECOND system file
    (``/Library/Developer/CommandLineTools/usr/share/git-core/gitconfig``) that
    installs ``credential.helper = osxkeychain``, and that helper is what raises
    the "Keychain Not Found" dialog on the operator's screen. Only
    ``GIT_CONFIG_NOSYSTEM=1`` stops the file being read, so assert the helper is
    absent from the chain the scrub builds — a later edit that drops the
    variable fails here, and fails for the real reason rather than on a key's
    presence.

    HOME is redirected to the test's own directory so the user layer is empty
    and anything printed can only have come from a system layer.
    """
    env = {**dr._git_env(), "HOME": str(tmp_path)}
    completed = subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["git", "config", "--get-all", "credential.helper"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert "osxkeychain" not in completed.stdout


# --------------------------------------------------------------------------
# Draining: batches, budget, stop, switch-off, idempotence, logging
# --------------------------------------------------------------------------


def test_removals_are_logged_with_the_delegated_policy_and_an_actor(root: Path) -> None:
    from local_operator.guardrails.removals import history

    _mk(root, "a")
    _mk(root, "b")
    _pass(root, actor="startup")
    rows = [
        json.loads(line) for line in (root / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()
    ]
    assert {r["session"] for r in rows} == {"a", "b"}
    assert all(
        r["policy"] == "delegated_max_age"
        and r["reason"] == "idle over 48h"
        and r["actor"] == "startup"
        for r in rows
    )
    for sid in ("a", "b"):
        removed_path = root / "sessions" / sid
        assert not removed_path.exists()
        (receipt,) = history(removed_path, state_root=root)
        assert receipt["source"] == "session_cleanup" and receipt["acting_session"] is None


def test_a_second_pass_removes_nothing(root: Path) -> None:
    for index in range(5):
        _mk(root, f"s{index}")
    assert len(_pass(root).removed) == 5
    again = _pass(root)
    assert again.removed == [] and again.remaining == 0


def test_a_budget_that_expires_during_the_scan_does_not_abandon_the_drain(root: Path) -> None:
    for index in range(3):
        _mk(root, f"s{index}")
    result = _pass(root, budget_s=0.0, batch_size=2)
    # Not skipped, and still one full batch of progress: a pass can be slowed by
    # its budget but never stalled into removing nothing.
    assert result.skipped is None and result.budget_exhausted
    assert len(result.removed) == 2 and result.remaining == 1


def test_a_budget_stops_the_pass_and_the_next_one_continues(root: Path) -> None:
    for index in range(12):
        _mk(root, f"s{index:02d}", age_h=100 + index)
    first = _pass(root, batch_size=5, budget_s=0.0)
    assert first.budget_exhausted and len(first.removed) == 5 and first.remaining == 7
    drained = [c.session for c in first.removed]
    passes = 1
    while _names(root):
        result = _pass(root, batch_size=5, budget_s=0.0)
        assert result.removed, "a pass made no progress"
        drained += [c.session for c in result.removed]
        passes += 1
    assert len(drained) == 12 and len(set(drained)) == 12 and passes == 3


def test_permanent_keeps_at_the_head_of_the_queue_do_not_stall_the_drain(root: Path) -> None:
    """Oldest-first order puts the sessions that are kept for good FIRST (a live
    claim, an armed wake). A batch counted in candidates examined was spent on them
    and the drain removed nothing, pass after pass; a batch is N REMOVALS."""
    for index in range(6):
        wake = _mk(root, f"keep{index}", age_h=500 + index)
        (root / "wakes").mkdir(exist_ok=True)
        (root / "wakes" / f"{wake.name}.json").write_text(json.dumps({"schedules": [{"id": "w"}]}))
    for index in range(12):
        _mk(root, f"go{index:02d}", age_h=100 + index)
    first = _pass(root, batch_size=5, budget_s=0.0)
    assert len(first.removed) == 5 and first.budget_exhausted
    assert {n for n, _ in first.protected} == {f"keep{i}" for i in range(6)}
    second = _pass(root, batch_size=5, budget_s=0.0)
    assert len(second.removed) == 5


def test_a_pass_whose_removals_are_all_refused_stops_at_the_budget(tmp_path: Path) -> None:
    """Review F2: a foreign/read-only store must not walk the whole candidate list.

    An unmarked store refuses every removal (``remove_session_dir`` fails
    closed), so no batch of removals ever completes — with the deadline checked
    only at batch boundaries the pass walked all 250 candidates with
    ``budget_exhausted`` false and ``remaining`` 0, stamping the store clean.
    A full batch of refused attempts is the failure-direction evidence that lets
    the deadline end the pass instead.
    """
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    for index in range(250):  # NOT marked: every removal attempt is refused
        _mk(tmp_path, f"c{index:04d}")
    attempts = {"n": 0}
    real_remove = dr.remove_session_dir

    def counting_remove(*args: Any, **kwargs: Any) -> bool:
        attempts["n"] += 1
        return real_remove(*args, **kwargs)

    dr.remove_session_dir = counting_remove  # type: ignore[assignment]
    try:
        result = _pass(tmp_path, batch_size=10, budget_s=0.001)
    finally:
        dr.remove_session_dir = real_remove  # type: ignore[assignment]
    assert result.scanned == 250 and result.removed == []
    assert result.budget_exhausted and result.remaining > 0
    # The walk is bounded by the refusal window: one full batch of refused
    # attempts (10) plus at most the one in flight when the deadline is seen.
    assert attempts["n"] <= 11, f"walked {attempts['n']} candidates instead of stopping"


def test_a_marked_store_with_a_generous_budget_still_drains_normally(root: Path) -> None:
    """The F2 control: bounding the unproductive walk changes no real drain."""
    for index in range(250):
        _mk(root, f"c{index:04d}")
    result = _pass(root, batch_size=10, budget_s=30.0)
    assert result.budget_exhausted is False
    assert len(result.removed) == 250 and result.remaining == 0
    assert _names(root) == set()


def test_a_pass_stops_between_batches_on_the_stop_event(root: Path) -> None:
    for index in range(12):
        _mk(root, f"s{index:02d}")
    ticks = {"n": 0}

    def stop() -> bool:
        ticks["n"] += 1
        return len(_names(root)) <= 7  # stop once 5 are gone

    result = _pass(root, batch_size=5, should_stop=stop)
    assert len(result.removed) == 5 and result.remaining == 7
    assert len(_names(root)) == 7


def test_turning_the_switch_off_stops_the_drain_at_the_next_batch(root: Path) -> None:
    for index in range(12):
        _mk(root, f"s{index:02d}")
    state = {"on": True}

    def policy() -> CleanupPolicy:
        return CleanupPolicy(delegated_enabled=state["on"])

    calls = {"n": 0}
    real_remove = dr.remove_session_dir

    def flip_after_first_batch(*a: Any, **k: Any) -> bool:
        calls["n"] += 1
        if calls["n"] == 5:
            state["on"] = False
        return real_remove(*a, **k)

    dr.remove_session_dir = flip_after_first_batch  # restored below
    try:
        result = dr.run_delegated_pass(root, policy, batch_size=5, now=NOW, removal_pause_s=0)
    finally:
        dr.remove_session_dir = real_remove
    assert len(result.removed) == 5 and result.skipped == "disabled during the pass"
    assert len(_names(root)) == 7


def test_a_disabled_policy_removes_nothing_without_force(root: Path) -> None:
    _mk(root, "s")
    off = CleanupPolicy(delegated_enabled=False)
    result = _pass(root, policy=_provider(off))
    assert result.removed == [] and result.skipped == "disabled" and "s" in _names(root)


def test_a_dry_run_lists_everything_and_removes_nothing(root: Path) -> None:
    for index in range(7):
        _mk(root, f"s{index}")
    _mk(root, "fresh", age_h=1)
    result = _pass(root, dry_run=True, batch_size=2)
    assert len(result.removed) == 7 and len(_names(root)) == 8
    # The kept row names its bucket honestly: "inside the window" and "no usable
    # clock" share it (a missing marker and an implausible birth stamp both land
    # there), so it must not claim the session was recently active.
    assert _kept(result)["fresh"].startswith("inside the 48h window")
    assert not (root / "sessions" / CLEANUP_LOG_NAME).exists()


def test_a_dry_run_names_the_sessions_kept_by_origin(root: Path) -> None:
    """A count the operator cannot act on is not a usable preview.

    These rows are hidden from every listing, so the dry run's kept list is the
    only place they can be found; the name must ride beside ``kept_by_origin``
    exactly as ``window_names`` does for the in-window group.
    """
    _mk(root, "config", "agent-config")
    result = _pass(root, dry_run=True)
    assert result.kept_by_origin == 1
    assert _kept(result)["config"] == "origin not reapable"


def test_a_dry_run_with_the_switch_off_still_lists_and_says_so(root: Path) -> None:
    _mk(root, "s")
    result = _pass(root, policy=_provider(CleanupPolicy(delegated_enabled=False)), dry_run=True)
    assert [c.session for c in result.removed] == ["s"] and result.skipped == "disabled"


def test_only_restricts_a_confirmed_removal_to_the_previewed_rows(root: Path) -> None:
    _mk(root, "shown")
    _mk(root, "appeared-after-the-preview")
    result = _pass(root, only=["shown"])
    assert [c.session for c in result.removed] == ["shown"]
    assert "appeared-after-the-preview" in _names(root)


def test_sizes_are_computed_for_removed_rows_only(root: Path) -> None:
    gone = _mk(root, "gone")
    (gone / "payload").write_bytes(b"x" * 1000)
    keep = _mk(root, "keep", age_h=1)
    (keep / "payload").write_bytes(b"x" * 1000)
    seen: list[str] = []
    real = dr.bounded_dir_bytes

    def spy(directory: Path, *args: Any) -> int:
        seen.append(Path(directory).name)
        return real(directory, *args)

    dr.bounded_dir_bytes = spy  # type: ignore[assignment]
    try:
        result = _pass(root)
    finally:
        dr.bounded_dir_bytes = real  # type: ignore[assignment]
    assert seen == ["gone"] and result.removed[0].size_bytes >= 1000


# --------------------------------------------------------------------------
# The one-time notice
# --------------------------------------------------------------------------


def test_the_first_removal_writes_the_notice_record_and_later_ones_stay_silent(root: Path) -> None:
    sessions = root / "sessions"
    assert dr.take_unannounced_delegated_notice(sessions) is None  # nothing yet
    _mk(root, "a")
    _pass(root)
    state = dr.read_state(sessions)
    assert state["removed_total"] == 1 and state["notice_acknowledged"] is False
    assert state["first_removal_at"] and state["freed_bytes_estimate"] is not None
    first = dr.take_unannounced_delegated_notice(sessions, defer_to_writer=False)
    assert first is not None and first["removed_total"] == 1
    # Steady state: more removals, NO second announcement.
    _mk(root, "b")
    _pass(root)
    assert dr.read_state(sessions)["removed_total"] == 2
    assert dr.take_unannounced_delegated_notice(sessions, defer_to_writer=False) is None


def test_the_removing_runtimes_own_viewer_announces_first(root: Path) -> None:
    _mk(root, "a")
    _pass(root)
    sessions = root / "sessions"
    state = dr.read_state(sessions)
    state["first_removal_pid"] = os.getppid()  # a live process that is not us
    (sessions / dr.STATE_NAME).write_text(json.dumps(state))
    assert dr.take_unannounced_delegated_notice(sessions, runtime_pid=1) is None
    assert dr.take_unannounced_delegated_notice(sessions, runtime_pid=os.getppid()) is not None


def test_the_peek_returns_the_notice_without_consuming_it(root: Path) -> None:
    """The desktop list route's read half: repeatable until someone ACKNOWLEDGES."""
    _mk(root, "a")
    _pass(root)
    sessions = root / "sessions"
    first = dr.peek_unannounced_delegated_notice(sessions)
    assert first is not None and first["removed_total"] == 1
    second = dr.peek_unannounced_delegated_notice(sessions)
    assert second == first  # nothing was flipped
    assert dr.read_state(sessions)["notice_acknowledged"] is False


def test_acknowledge_flips_the_flag_once_and_repeats_cleanly(root: Path) -> None:
    """The desktop ack route's write half: idempotent, and it silences take too."""
    _mk(root, "a")
    _pass(root)
    sessions = root / "sessions"
    assert dr.acknowledge_delegated_notice(sessions) is True
    assert dr.read_state(sessions)["notice_acknowledged"] is True
    assert dr.peek_unannounced_delegated_notice(sessions) is None
    assert dr.take_unannounced_delegated_notice(sessions, defer_to_writer=False) is None
    assert dr.acknowledge_delegated_notice(sessions) is True  # idempotent


def test_the_notice_reads_tolerate_no_record(root: Path) -> None:
    """No record: the peek answers nothing and the ack invents no file."""
    sessions = root / "sessions"
    assert dr.peek_unannounced_delegated_notice(sessions) is None
    assert dr.acknowledge_delegated_notice(sessions) is True
    assert not (sessions / dr.STATE_NAME).exists()


def test_the_parent_class_record_is_untouched_by_a_delegated_removal(root: Path) -> None:
    _mk(root, "a")
    _pass(root)
    assert not (root / "sessions" / "last-cleanup.json").exists()


def test_the_notice_text_and_the_so_far_clause() -> None:
    text = dr.format_delegated_notice({"removed_total": 17579, "max_age_hours": 48})
    assert "Cleaned up 17,579 delegated sessions (subagents and background runs)" in text
    assert "older than 48 hours" in text and "Your own conversations were not touched." in text
    assert "Settings > Delegated work" in text and ".cleanup-log.jsonl" in text
    assert "so far" not in text
    assert "so far" in dr.format_delegated_notice(
        {"removed_total": 3, "max_age_hours": 48, "drain_remaining": 40}
    )
    assert "1 delegated session " in dr.format_delegated_notice({"removed_total": 1})


@pytest.mark.parametrize(
    "payload", [None, [], {}, {"removed_total": "many"}, {"max_age_hours": "x"}]
)
def test_the_notice_formats_any_shape(payload: object) -> None:
    assert isinstance(dr.format_delegated_notice(payload), str)


def test_a_malformed_state_file_announces_nothing(root: Path) -> None:
    (root / "sessions" / dr.STATE_NAME).write_text("{nope")
    sessions = root / "sessions"
    assert dr.take_unannounced_delegated_notice(sessions) is None
    assert dr.peek_unannounced_delegated_notice(sessions) is None
    assert dr.acknowledge_delegated_notice(sessions) is True  # nothing to flip, no error


# --------------------------------------------------------------------------
# The sweep loop: hourly, drain-continues, off-stops, lock
# --------------------------------------------------------------------------


class _Clock:
    """Records the waits the loop asks for and stops it after ``limit`` of them."""

    def __init__(self, limit: int) -> None:
        self.waits: list[float] = []
        self.limit = limit

    def wait(self, seconds: float) -> bool:
        self.waits.append(seconds)
        return len(self.waits) >= self.limit


def _sweeps(root: Path, policy, clock: _Clock, **kw: Any) -> str:  # type: ignore[no-untyped-def]
    return dr.run_sweeps(
        root,
        policy,
        live_dir=None,
        should_stop=lambda: len(clock.waits) >= clock.limit,
        wait=clock.wait,
        **kw,
    )


def test_a_clean_store_is_re_swept_hourly(root: Path) -> None:
    clock = _Clock(1)
    _sweeps(root, _provider(), clock)
    assert clock.waits == [dr.STEADY_SWEEP_S]


def test_an_unfinished_drain_comes_back_after_a_short_pause(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(12):
        _mk(root, f"s{index:02d}")
    monkeypatch.setattr(dr, "BATCH_SIZE", 5)
    monkeypatch.setattr(dr, "PASS_BUDGET_S", 0.0)
    monkeypatch.setattr(dr, "REMOVAL_PAUSE_S", 0)
    clock = _Clock(1)
    _sweeps(root, _provider(), clock)
    assert clock.waits == [dr.DRAIN_RESUME_S]


def test_the_loop_ends_when_the_switch_is_off(root: Path) -> None:
    _mk(root, "s")
    clock = _Clock(5)
    why = _sweeps(root, _provider(CleanupPolicy(delegated_enabled=False)), clock)
    assert why == "disabled" and clock.waits == [] and "s" in _names(root)


def test_a_fresh_sweep_stamp_skips_the_launch_scan(root: Path) -> None:
    _mk(root, "s")
    dr._stamp_sweep(root / "sessions", 0)
    clock = _Clock(1)
    _sweeps(root, _provider(), clock)
    assert "s" in _names(root)  # stamp fresh and backlog-free: no pass ran


def test_a_stamp_with_a_backlog_does_not_skip(root: Path) -> None:
    _mk(root, "s")
    dr._stamp_sweep(root / "sessions", 5)
    _sweeps(root, _provider(), _Clock(1))
    assert "s" not in _names(root)


def test_a_held_lock_defers_the_pass(root: Path) -> None:
    _mk(root, "s")
    held = dr._acquire_sweep_lock(root)
    assert held is not None
    try:
        clock = _Clock(1)
        _sweeps(root, _provider(), clock)
        assert clock.waits == [dr.LOCK_BUSY_RETRY_S] and "s" in _names(root)
    finally:
        dr._release_sweep_lock(held)


def test_a_failing_pass_does_not_kill_the_loop(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dr, "run_delegated_pass", lambda *a, **k: 1 / 0)
    clock = _Clock(1)
    _sweeps(root, _provider(), clock)
    assert clock.waits == [dr.STEADY_SWEEP_S]


# --------------------------------------------------------------------------
# Policy reading
# --------------------------------------------------------------------------


class _Cfg:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    def get_nested_value(self, path: tuple[str, ...], default: Any = None) -> Any:
        node: Any = self.values
        for part in path:
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _hours(value: Any) -> int:
    return policy_from_config(
        _Cfg({"session": {"cleanup": {"delegated": {"max_age_hours": value}}}})
    ).delegated_max_age_hours


@pytest.mark.parametrize(
    "raw,expected",
    [
        (24, 24),
        (48, 48),
        (2, 2),
        (720, 720),
        (1, 2),
        (0, 24),
        (-5, 24),
        (721, 720),
        (10**9, 720),
        ("96", 96),
        ("abc", 24),
        (True, 24),
        (False, 24),
        (None, 24),
        (2.0, 2),
        (2.5, 24),
        ([], 24),
    ],
)
def test_the_reader_clamps_and_never_returns_less_than_two_hours(
    raw: object, expected: int
) -> None:
    assert _hours(raw) == expected
    assert clamp_delegated_hours(raw) >= 2


def test_the_default_policy_is_delegated_on_parent_off() -> None:
    policy = policy_from_config(_Cfg({}))
    assert policy.delegated_enabled is True and policy.delegated_max_age_hours == 24
    assert policy.enabled is False and not policy.has_any_limit


@pytest.mark.parametrize(
    "raw,expected",
    [
        (False, False),
        ("false", False),
        ("off", False),
        ("banana", False),
        (True, True),
        ("yes", True),
        (1, True),
        (0, False),
        (None, False),
    ],
)
def test_the_delegated_switch_fails_closed_on_garbage(raw: object, expected: bool) -> None:
    cfg = _Cfg({"session": {"cleanup": {"delegated": {"enabled": raw}}}})
    assert policy_from_config(cfg).delegated_enabled is expected


def test_a_manager_that_raises_disables_the_delegated_class() -> None:
    class Broken:
        def get_nested_value(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("x")

    assert policy_from_config(Broken()).delegated_enabled is False


def test_an_out_of_range_hand_edit_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    from local_operator.session import cleanup

    cleanup._WARNED_HOURS.clear()
    with caplog.at_level("WARNING"):
        for _ in range(3):
            _hours(1)
    assert sum("outside 2..720" in r.message for r in caplog.records) == 1


def test_the_live_provider_follows_the_watcher_snapshot_then_the_manager(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _Cfg({"session": {"cleanup": {"delegated": {"max_age_hours": 96}}}})
    provider = dr.live_policy_provider(manager, root)
    assert provider().delegated_max_age_hours == 96

    class Watcher:
        values = {"session": {"cleanup": {"delegated": {"enabled": False}}}}

    monkeypatch.setattr("local_operator.config_watch.existing_watcher", lambda _d: Watcher())
    assert provider().delegated_enabled is False


# --------------------------------------------------------------------------
# Wire form
# --------------------------------------------------------------------------


def test_the_desktop_wire_notice_carries_the_message_and_the_numbers() -> None:
    wire = dr.notice_wire({"removed_total": 12, "max_age_hours": 48, "drain_remaining": 3})
    assert (
        wire["removed"] == 12 and wire["in_progress"] is True and "Cleaned up 12" in wire["message"]
    )
    assert dr.notice_wire({"removed_total": 12})["in_progress"] is False


# --------------------------------------------------------------------------
# THE CONTENT LAYER (the carve-out): what a KEPT record's pad still releases
# --------------------------------------------------------------------------
#
# These fixtures build REAL repositories with the real toolchain: the rules
# are about what git says (ancestry, ref reachability), and a mocked git
# would only restate the mock. Everything happens under ``tmp_path`` stores
# with a fake HOME; nothing touches an operator's directories.

_GIT_TEST_ENV = {key: value for key, value in os.environ.items() if key != "XPC_FLAGS"}
_GIT_TEST_ENV.update(_GIT)


def _git_stdout(*args: str) -> str:
    """Run one git command outside any repository (``bundle list-heads``)."""
    done = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
        env=_GIT_TEST_ENV,
        timeout=60,
    )
    return done.stdout


def _kept_pad(root: Path, name: str) -> Path:
    """A delegated session whose RECORD the pass keeps, with a scratchpad/.

    The keep comes from an active parent (a roster edge) — the carve-out's
    case: the record stays, the content rules still run.
    """
    _mk(root, f"parent-{name}", None, age_h=10, roster=[name])
    directory = _mk(root, name)
    pad = directory / "scratchpad"
    pad.mkdir()
    return pad


def _stale_file(path: Path, *, size_mb: int = 11, age_h: float = 24) -> Path:
    """A sparse file of roughly ``size_mb`` MiB, last modified ``age_h`` ago."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.seek(size_mb * 1024 * 1024 - 1)
        handle.write(b"\0")
    stamp = NOW - age_h * HOUR
    os.utime(path, (stamp, stamp))
    return path


def _merged_tree(pad: Path, name: str, root: Path) -> Path:
    """A clone that is clean, pushed, and whose HEAD is on origin/main."""
    origin = root / "origins" / f"{name}.git"
    origin.parent.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "--bare", "-b", "main", os.fspath(origin))
    tree = pad / name
    tree.mkdir()
    _git(tree, "init", "-q", "-b", "main")
    _git(tree, "remote", "add", "origin", os.fspath(origin))
    (tree / "a.txt").write_text("a\n")
    _git(tree, "add", "a.txt")
    _git(tree, "commit", "-qm", "one")
    _git(tree, "push", "-q", "origin", "main")
    _git(tree, "fetch", "-q", "origin")
    _git(tree, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    return tree


def _worktree_owner(root: Path, name: str) -> Path:
    """A repository with a bare origin and a pushed ``main`` — a worktree source.

    The owner lives OUTSIDE any pad (a worktree's objects are its shared
    repository's, so the fixtures need one that is not itself a candidate),
    and the linked worktree it hands out is created with ``git worktree add``
    so the real ``.git`` FILE and the real registration exist.
    """
    origin = root / "worktrees" / f"{name}.git"
    origin.parent.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "--bare", "-b", "main", os.fspath(origin))
    owner = root / "worktrees" / name
    _git(root, "clone", "-q", os.fspath(origin), os.fspath(owner))
    (owner / "a.txt").write_text("a\n")
    _git(owner, "add", "a.txt")
    _git(owner, "commit", "-qm", "one")
    _git(owner, "push", "-q", "origin", "main")
    _git(owner, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    return owner


def _linked_worktree(owner: Path, target: Path) -> Path:
    """``git worktree add --detach`` ``target`` at the owner's ``main``."""
    _git(owner, "worktree", "add", "--detach", os.fspath(target), "main")
    return target


def test_a_merged_clean_clone_past_the_window_is_reclaimed_whole(root: Path) -> None:
    pad = _kept_pad(root, "reapme")
    tree = _merged_tree(pad, "clone", root)
    result = _pass(root)
    assert (root / "sessions" / "reapme").exists(), "only content goes; the record stays"
    assert not tree.exists()
    assert [(row.session, row.reason) for row in result.content] == [
        ("reapme", "merged-clean clone")
    ]
    row = result.content[0]
    assert row.classes == ("merged-clean clone",) and row.entries >= 1 and row.bytes > 0
    assert row.rescue_bundle == "", "every local ref is on the remote: no bundle needed"
    assert not (pad / "reap-rescue-clone.bundle").exists()
    assert list(pad.iterdir()) == [], "the pad root itself stays, its content goes"


def test_a_pushed_but_unmerged_clone_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "unmerged")
    tree = _merged_tree(pad, "clone", root)
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    _git(tree, "push", "-q", "origin", "HEAD:feature")
    result = _pass(root)
    assert tree.exists() and (tree / "b.txt").exists()
    assert result.content == []
    assert result.content_kept == [("unmerged", "clone: HEAD is not merged into the remote trunk")]


def test_a_dirty_clone_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "dirtyone")
    tree = _merged_tree(pad, "clone", root)
    (tree / "a.txt").write_text("changed\n")
    result = _pass(root)
    assert tree.exists()
    assert result.content_kept == [("dirtyone", "clone: uncommitted changes")]


def test_a_clone_with_no_remote_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "noremote")
    tree = pad / "clone"
    tree.mkdir()
    _git(tree, "init", "-q", "-b", "main")
    (tree / "a.txt").write_text("a\n")
    _git(tree, "add", "a.txt")
    _git(tree, "commit", "-qm", "one")
    result = _pass(root)
    assert tree.exists()
    assert result.content_kept == [
        (
            "noremote",
            "clone: no remote trunk (origin/HEAD, origin/main or origin/master) to compare",
        )
    ]


def test_a_broken_gitdir_link_keeps_the_directory_whole(root: Path) -> None:
    pad = _kept_pad(root, "broken")
    tree = pad / "clone"
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /nonexistent/elsewhere.git\n")
    (tree / "notes.txt").write_text("evidence\n")
    result = _pass(root)
    assert tree.exists() and (tree / "notes.txt").exists()
    assert result.content_kept == [
        ("broken", "clone: the gitdir link does not name a linked worktree")
    ]


def test_a_stale_big_log_is_reclaimed_when_the_whole_pad_is_idle(root: Path) -> None:
    """Rule (a) still works: with nothing fresh in the pad, the big stale log goes."""
    pad = _kept_pad(root, "logs")
    big = _stale_file(pad / "desktop-suite.log")
    big_size = big.stat().st_size
    small = _stale_file(pad / "fd-run.log", size_mb=1)
    (pad / "notes.md").write_text("what happened\n")
    (pad / "drive.py").write_text("print('x')\n")
    evidence = pad / "evidence"
    evidence.mkdir()
    (evidence / "frame.png").write_bytes(b"\x89PNG")
    result = _pass(root)
    assert not big.exists()
    assert small.exists()  # under the 10 MB floor
    assert (pad / "notes.md").exists() and (pad / "drive.py").exists()
    assert (evidence / "frame.png").exists()
    assert [(row.session, row.bytes, row.entries) for row in result.content] == [
        ("logs", big_size, 1)
    ]


def test_one_fresh_log_inside_an_old_pad_keeps_the_whole_pad(root: Path) -> None:
    """The recency floor outranks rule (a) for the pad as a unit.

    A file written an hour ago is where the incident's "another process is using
    this pad" shows up, and taking the big stale sibling beside it would destroy
    the same pad while that write is in flight.
    """
    pad = _kept_pad(root, "freshlog")
    big = _stale_file(pad / "desktop-suite.log")
    fresh = _stale_file(pad / "today.log", age_h=1)
    result = _pass(root, idle=False)
    assert big.exists() and fresh.exists()
    assert result.content == []
    assert ("freshlog", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


def test_a_loose_node_modules_is_reclaimed_whole(root: Path) -> None:
    pad = _kept_pad(root, "mods")
    (pad / "node_modules").mkdir()
    (pad / "node_modules" / "pkg.js").write_text("x\n")
    result = _pass(root)
    assert not (pad / "node_modules").exists()
    assert [(row.session, row.reason, row.classes) for row in result.content] == [
        ("mods", "build shapes", ("build shapes",))
    ]


def test_content_inside_a_kept_tree_is_never_touched(root: Path) -> None:
    pad = _kept_pad(root, "held")
    tree = _merged_tree(pad, "clone", root)
    (tree / ".gitignore").write_text("node_modules/\n")
    _git(tree, "add", ".gitignore")
    _git(tree, "commit", "-qm", "ignore")
    _git(tree, "push", "-q", "origin", "HEAD:feature")
    (tree / "node_modules").mkdir()
    (tree / "node_modules" / "pkg.js").write_text("x\n")
    result = _pass(root)
    assert result.content == []
    assert (tree / "node_modules" / "pkg.js").exists()
    assert result.content_kept == [("held", "clone: HEAD is not merged into the remote trunk")]


def test_a_dot_git_entry_is_never_taken_by_shape(root: Path) -> None:
    pad = _kept_pad(root, "gitroot")
    (pad / ".git").mkdir()
    (pad / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (pad / "notes.md").write_text("kept\n")
    result = _pass(root)
    assert (pad / ".git" / "HEAD").exists() and (pad / "notes.md").exists()
    assert result.content == []
    assert result.content_kept == [("gitroot", "the scratchpad root is itself a git tree")]


def test_a_build_named_directory_with_a_gitdir_is_judged_as_a_tree(root: Path) -> None:
    pad = _kept_pad(root, "treeshape")
    build = pad / "build"
    build.mkdir()
    (build / ".git").mkdir()
    (build / "junk.txt").write_text("x\n")
    loose = pad / "out"
    loose.mkdir()
    (loose / "payload.bin").write_text("y\n")
    result = _pass(root)
    assert build.exists() and (build / ".git").exists() and (build / "junk.txt").exists()
    assert not loose.exists()
    assert [row.reason for row in result.content] == ["build shapes"]
    assert (
        "treeshape",
        "build: HEAD does not resolve (or the gitdir link is broken)",
    ) in result.content_kept


def test_a_symlink_entry_is_skipped_not_followed(root: Path) -> None:
    pad = _kept_pad(root, "linked")
    outside = root / "outside"
    outside.mkdir()
    _stale_file(outside / "big.log")
    os.symlink(os.fspath(outside), os.fspath(pad / "node_modules"))
    os.symlink(os.fspath(outside / "big.log"), os.fspath(pad / "copy.log"))
    # The DRY RUN is the discriminating surface (review round 5, R5-4): a real
    # run also refuses a symlink at the removal layer, so "nothing was removed"
    # alone would pass even if the planner had classified the link as a shape
    # directory. The plan itself must name nothing.
    dry = _pass(root, dry_run=True)
    assert dry.content == []
    result = _pass(root)
    assert result.content == []
    assert (outside / "big.log").exists()
    assert (pad / "node_modules").is_symlink() and (pad / "copy.log").is_symlink()


def test_a_read_only_tree_is_reclaimed_through_the_widen_path(root: Path) -> None:
    pad = _kept_pad(root, "husk")
    tree = pad / "node_modules"
    tree.mkdir()
    (tree / "pkg.js").write_text("x\n")
    os.chmod(tree / "pkg.js", 0o444)
    os.chmod(tree, 0o555)
    result = _pass(root)
    assert not tree.exists()
    assert len(result.content) == 1 and result.errors == 0


def test_an_unreadable_shape_tree_keeps_the_pad_rather_than_guessing(root: Path) -> None:
    """CHANGED WITH THE R4-3 BLOCKER, deliberately: this pad now survives.

    Removal itself would still succeed — ``rmtree`` needs write on the PARENT and
    only read on the tree's own entries — and that is what made the old rule look
    safe: the pass deleted a shape it could not inspect at all. The recency floor
    must never be silently blind, so an unreadable subtree is now a pad abort:
    kept, counted, and named. The trade-off is stated plainly here because it is
    a policy change, not a bug fix: one unreadable ``node_modules`` now keeps its
    whole pad for an operator to look at.
    """
    pad = _kept_pad(root, "husk0")
    tree = pad / "node_modules"
    tree.mkdir()
    (tree / "pkg.js").write_text("x\n")
    os.chmod(tree, 0o000)
    try:
        result = _pass(root)
    finally:
        os.chmod(tree, 0o700)
    assert tree.exists()
    assert result.content == []
    assert result.errors == 1
    reason = dict(result.content_kept)["husk0"]
    assert "could not be looked at completely" in reason
    assert "node_modules" in reason


def test_a_failed_file_removal_keeps_the_file_and_counts_an_error(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pad = _kept_pad(root, "stuck")
    holder = pad / "holder"
    holder.mkdir()
    big = _stale_file(holder / "big.log")
    os.chmod(holder, 0o555)  # readable, not writable: the unlink fails
    with caplog.at_level(logging.WARNING):
        result = _pass(root)
    assert big.exists()
    assert result.content == [] and result.errors == 1
    assert ("stuck", "scratchpad/holder/big.log: cannot be removed") in result.content_kept
    assert any("cannot remove" in message for message in caplog.messages)


def test_the_content_drain_batches_and_the_second_pass_is_idempotent(root: Path) -> None:
    for name in ("c1", "c2", "c3"):
        _stale_file(_kept_pad(root, name) / "big.log")
    first = _pass(root, batch_size=1, budget_s=0.0)
    assert [row.session for row in first.content] == ["c1"]
    assert first.content_remaining == 2 and first.content_budget_exhausted
    second = _pass(root, batch_size=1, budget_s=60.0)
    assert [row.session for row in second.content] == ["c2", "c3"]
    assert second.content_remaining == 0 and not second.content_budget_exhausted
    third = _pass(root)
    assert third.content == [] and third.content_remaining == 0


def test_a_content_reclaim_writes_one_receipt_pair_per_pad(root: Path) -> None:
    pad = _kept_pad(root, "rowy")
    big = _stale_file(pad / "desktop-suite.log")
    size = big.stat().st_size
    _pass(root)
    rows = [
        json.loads(line) for line in (root / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()
    ]
    # TWO rows per pad, keyed by ``phase``: the planned receipt is written
    # BEFORE the first removal (fail closed), the completed row after it. A
    # reader pairs them; a crash between them leaves the planned half.
    assert [row["phase"] for row in rows] == ["planned", "completed"]
    planned, row = rows
    assert planned["completed"] is False and row["completed"] is True
    assert planned["session"] == row["session"] == "rowy"
    assert planned["policy"] == row["policy"] == "delegated_scratchpad"
    assert planned["method"] == "planned" and row["method"] == "remove"
    assert planned["paths"] == [str(big)] and planned["paths_total"] == 1
    assert planned["bytes"] == size and planned["entries"] == 1
    assert row["policy"] == "delegated_scratchpad"
    assert row["reason"] == "stale output"
    assert row["bytes"] == size and row["entries"] == 1
    assert row["title"] == "" and row["actor"] == "startup"
    assert row["classes"] == ["stale output"]
    # Provenance: the aggregate row points at a manifest that names the path.
    assert row["trigger"] == "startup"
    assert row["paths"] == 1
    assert 99.0 < row["activity_age_hours"] < 101.0
    manifest = Path(row["manifest"])
    assert manifest.parent == root / "sessions" / dr.CONTENT_MANIFEST_DIRNAME
    assert manifest.is_file() and manifest.name.endswith("-rowy.json")
    body = json.loads(manifest.read_text())
    assert body["schema"] == dr.CONTENT_MANIFEST_SCHEMA
    assert body["session"] == "rowy" and body["origin"] == "subagent"
    assert body["actor"] == "startup" and body["trigger"] == "startup"
    assert body["policy"] == "delegated_scratchpad"
    assert body["planned"] == [
        {"path": str(big), "bytes": size, "class": "stale output", "method": "remove"}
    ]
    assert body["completed"] == body["planned"]
    assert body["bytes"] == size and body["entries"] == 1


def test_a_held_session_is_kept_by_both_the_record_and_content_passes(root: Path) -> None:
    """A hold is the operator's statement; neither pass may work around it."""
    from local_operator.session.cleanup import set_hold

    directory = _mk(root, "heldgate", age_h=100)
    pad = directory / "scratchpad"
    pad.mkdir()
    big = _stale_file(pad / "desktop-suite.log")
    assert set_hold(
        root / "sessions", "heldgate", reason="evidence in a case", by="operator", kind="evidence"
    )

    result = _pass(root)

    assert directory.is_dir() and big.exists()
    assert "heldgate" not in result.removed
    assert ("heldgate", "held by the operator") in result.content_kept
    assert [row for row in result.content if row.session == "heldgate"] == []


def test_a_pad_whose_receipt_cannot_be_written_is_not_touched(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The planned row is the gate: no durable receipt, no removal."""
    pad = _kept_pad(root, "noreceipt")
    big = _stale_file(pad / "desktop-suite.log")
    monkeypatch.setattr(dr, "_append_cleanup_log", lambda *_args, **_kwargs: False)

    result = _pass(root)

    assert big.exists(), "a pad whose receipt cannot be written must survive intact"
    assert ("noreceipt", "cannot write the removal receipt") in result.content_kept
    assert result.content == []
    assert not (root / "sessions" / CLEANUP_LOG_NAME).exists()


def test_a_manifest_store_failure_keeps_the_content(root: Path) -> None:
    """A regular file at .cleanup-manifests is a portable, real write failure."""
    pad = _kept_pad(root, "nomanifest")
    big = _stale_file(pad / "desktop-suite.log")
    (root / "sessions" / dr.CONTENT_MANIFEST_DIRNAME).write_text("not a directory\n")

    result = _pass(root)

    assert big.exists(), "no durable planned manifest means no removal"
    assert result.content == []
    assert any(sid == "nomanifest" and "manifest" in reason for sid, reason in result.content_kept)
    log = root / "sessions" / CLEANUP_LOG_NAME
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    assert not any(row.get("phase") == "completed" for row in rows)


def test_a_manifest_without_planned_paths_keeps_the_content(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful write call is not a receipt unless the paths are durable."""
    pad = _kept_pad(root, "emptymalifest")
    big = _stale_file(pad / "desktop-suite.log")

    def empty_manifest(path: Path, _payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(dr, "_write_cleanup_manifest", empty_manifest)
    result = _pass(root)

    assert big.exists()
    assert result.content == []
    assert any(
        sid == "emptymalifest" and "manifest" in reason for sid, reason in result.content_kept
    )


def test_a_failed_completed_rewrite_still_names_the_taken_paths(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review m1: planned write OK, completed rewrite fails.

    The manifest exists, but its ``completed`` list is empty while the files are
    gone. Pointing the log row at it alone would lose path-level provenance, so
    the row must carry the taken paths itself.
    """
    pad = _kept_pad(root, "halfmanifest")
    big = _stale_file(pad / "desktop-suite.log")
    real = dr._write_cleanup_manifest
    calls: list[int] = []

    def flaky(path: Path, payload: dict[str, Any]) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        real(path, payload)

    monkeypatch.setattr(dr, "_write_cleanup_manifest", flaky)
    _pass(root)
    assert not big.exists(), "the completed-rewrite failure must not undo the removal"
    row = json.loads((root / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()[-1])
    assert row["phase"] == "completed"
    assert row["manifest"] != "" and row["manifest_error"].startswith("completed: OSError")
    assert row["paths"] == [str(big)] and row["paths_total"] == 1
    body = json.loads(Path(row["manifest"]).read_text())
    assert body["planned"] and body["completed"] == []


def test_an_unreadable_ask_log_keeps_the_record_and_the_content(root: Path) -> None:
    """QA Q-1: ``chmod 000`` on asks.jsonl must fail closed, not read as no asks.

    ``asks.store.read_events`` deliberately swallows an unreadable log into
    ``[]``; without the explicit readability probe, both passes would treat this
    as "no asks" and delete an ask the user can still answer.
    """
    from local_operator.asks import store as ask_store

    directory = _mk(root, "asklocked", age_h=100)  # no roster: the RECORD is at risk
    pad = directory / "scratchpad"
    pad.mkdir()
    shaped = pad / "build"
    shaped.mkdir()
    (shaped / "out.o").write_bytes(b"x" * 4096)
    stamp = ask_store.now_ms()
    assert ask_store.append_event(
        directory,
        {
            "ask_id": "ask-locked",
            "kind": ask_store.EVENT_QUEUED,
            "at": stamp,
            "expires_at": stamp + 600_000,
            "timeout_s": 600,
        },
    )
    asks = directory / "asks.jsonl"
    asks.chmod(0o000)
    try:
        result = _pass(root)
    finally:
        asks.chmod(0o600)
    assert result.removed == [], "the unreadable ask must keep the RECORD"
    assert result.content == []
    assert ("asklocked", "has open asks") in result.content_kept
    assert shaped.exists() and directory.exists()


def test_content_totals_land_in_the_state_file_without_touching_the_notice_keys(
    root: Path,
) -> None:
    state = root / "sessions" / dr.STATE_NAME
    state.write_text(
        json.dumps(
            {
                "removed_total": 5,
                "first_removal_at": "2026-10-01T00:00:00+0000",
                "notice_acknowledged": False,
            }
        )
    )
    _stale_file(_kept_pad(root, "stated") / "big.log")
    _pass(root)
    data = json.loads(state.read_text())
    assert data["removed_total"] == 5, "content reclaims remove no sessions"
    assert data["first_removal_at"] == "2026-10-01T00:00:00+0000"
    assert data["content_reclaimed_total"] == 1
    assert data["content_freed_bytes_estimate"] >= 11 * 1024 * 1024
    assert "content_last_removal_at" in data


def test_a_dry_run_lists_the_content_it_would_take_and_writes_nothing(root: Path) -> None:
    pad = _kept_pad(root, "drypad")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    _git(tree, "checkout", "-q", "main")
    _stale_file(pad / "desktop-suite.log")
    result = _pass(root, dry_run=True)
    assert [row.session for row in result.content] == ["drypad"]
    row = result.content[0]
    assert row.classes == ("merged-clean clone", "stale output")
    assert row.rescue_bundle.endswith("reap-rescue-clone.bundle")
    assert row.paths_total == 2
    assert set(row.paths) == {str(tree), str(pad / "desktop-suite.log")}
    assert row.manifest == "", "a dry run writes no manifest"
    assert not (root / "sessions" / dr.CONTENT_MANIFEST_DIRNAME).exists()
    assert tree.exists() and (pad / "desktop-suite.log").exists()
    assert not (pad / "reap-rescue-clone.bundle").exists(), "a dry run writes no bundle"
    assert not (root / "sessions" / CLEANUP_LOG_NAME).exists()
    assert not (root / "sessions" / dr.STATE_NAME).exists()


def test_unique_sidebar_refs_are_rescued_into_a_bundle_before_the_tree_goes(
    root: Path,
) -> None:
    pad = _kept_pad(root, "strayrefs")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    (tree / "a.txt").write_text("held aside\n")
    _git(tree, "stash", "push", "-q", "-m", "held")
    _git(tree, "checkout", "-q", "main")
    result = _pass(root)
    assert not tree.exists()
    row = result.content[0]
    assert row.reason == "merged-clean clone"
    bundle = Path(row.rescue_bundle)
    assert bundle == pad / "reap-rescue-clone.bundle"
    assert bundle.exists()
    assert row.rescue_bundle_bytes == bundle.stat().st_size and row.rescue_bundle_bytes > 0
    heads = _git_stdout("bundle", "list-heads", os.fspath(bundle))
    assert "refs/heads/stray" in heads and "refs/stash" in heads
    assert "refs/heads/main" not in heads, "a pushed ref needs no rescue"
    log_row = json.loads((root / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()[-1])
    assert log_row["rescue_bundle"] == os.fspath(bundle)


def test_a_tree_over_the_uniqueness_cap_is_kept(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = _kept_pad(root, "capped")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    for name in ("b", "c"):
        (tree / f"{name}.txt").write_text(f"{name}\n")
        _git(tree, "add", f"{name}.txt")
        _git(tree, "commit", "-qm", name)
    _git(tree, "checkout", "-q", "main")
    monkeypatch.setattr(dr, "CONTENT_MAX_UNIQUE_COMMITS", 1)
    result = _pass(root)
    assert tree.exists() and result.content == []
    assert result.content_kept == [
        ("capped", "clone: more unique commits than the rescue check will list")
    ]


def test_a_bundle_failure_keeps_the_tree_and_counts_an_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = _kept_pad(root, "rescuefail")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    _git(tree, "checkout", "-q", "main")

    def _fail(repo: Path, bundle_path: Path, refnames: list[str]) -> str:
        return "git bundle create failed for clone"

    monkeypatch.setattr(dr, "_write_rescue_bundle", _fail)
    result = _pass(root)
    assert tree.exists()
    assert result.content == [] and result.errors == 1
    assert result.content_kept == [("rescuefail", "clone: git bundle create failed for clone")]


def test_a_stale_bundle_lock_does_not_block_the_next_pass(root: Path) -> None:
    pad = _kept_pad(root, "locky")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    _git(tree, "checkout", "-q", "main")
    # A killed earlier attempt leaves git's lock file behind; without the
    # self-heal, "File exists" blocks every retry (measured on the acceptance
    # copy: a 5 s bound firing mid-create did exactly that).
    (pad / "reap-rescue-clone.bundle.lock").write_text("")
    result = _pass(root)
    assert not tree.exists()
    bundle = pad / "reap-rescue-clone.bundle"
    assert bundle.exists() and not (pad / "reap-rescue-clone.bundle.lock").exists()
    assert result.content and result.errors == 0


def test_a_merged_clean_linked_worktree_is_removed_not_bundled(root: Path) -> None:
    from local_operator.guardrails.removals import history

    pad = _kept_pad(root, "wtpad")
    owner = _worktree_owner(root, "owner1")
    tree = _linked_worktree(owner, pad / "lo-before")
    result = _pass(root)
    assert not tree.exists(), "a merged-clean worktree is reclaimed through the owner"
    listed = _git_stdout("-C", os.fspath(owner), "worktree", "list", "--porcelain")
    assert "lo-before" not in listed, "the registration is pruned by the removal itself"
    assert [(row.session, row.reason) for row in result.content] == [
        ("wtpad", "merged-clean clone")
    ]
    row = result.content[0]
    assert row.method == "worktree-remove" and row.rescue_bundle == ""
    assert not (
        pad / "reap-rescue-lo-before.bundle"
    ).exists(), "a worktree's objects are the shared store's; nothing is bundled"
    assert list(pad.iterdir()) == [], "no bundle, no leftovers"
    (receipt,) = history(tree, state_root=root)
    assert receipt["source"] == "session_cleanup" and receipt["guard_decision"] == "allow:policy"
    assert receipt["dirty"] is receipt["untracked"] is False


def test_a_worktree_copy_whose_pointer_escapes_is_kept(root: Path) -> None:
    # A recursive copy keeps the .git FILE, so it still names the ORIGINAL's
    # gitdir while its own path is not registered anywhere: the belt must
    # refuse, and the registered original must come out of the pass untouched.
    # ``shutil.copytree``, not ``cp -Rc``: the reflink flag is macOS-only and
    # fails on the Linux CI runners (no reflink support).
    pad = _kept_pad(root, "copied")
    owner = _worktree_owner(root, "owner2")
    source = _linked_worktree(owner, root / "worktrees" / "outside")
    copy = pad / "lo-before"
    shutil.copytree(os.fspath(source), os.fspath(copy), symlinks=True)
    git_file = copy / ".git"
    assert git_file.is_file(), "the copy keeps the .git FILE, not a directory"
    recorded = git_file.read_text().strip()
    target = Path(recorded.removeprefix("gitdir:").strip())
    assert target == owner / ".git" / "worktrees" / "outside", recorded
    result = _pass(root)
    assert copy.exists() and (copy / "a.txt").exists()
    assert source.exists(), "the registered original is untouched"
    listed = _git_stdout("-C", os.fspath(owner), "worktree", "list", "--porcelain")
    assert "outside" in listed, "the registration is not acted on through a copy"
    assert result.content == []
    assert result.content_kept == [
        ("copied", "lo-before: not registered in the shared repository's worktree list")
    ]


def test_a_dirty_linked_worktree_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "wtdirty")
    owner = _worktree_owner(root, "owner3")
    tree = _linked_worktree(owner, pad / "wt")
    (tree / "a.txt").write_text("changed\n")
    result = _pass(root)
    assert tree.exists() and (tree / "a.txt").read_text() == "changed\n"
    assert result.content_kept == [("wtdirty", "wt: uncommitted changes")]


def test_a_dry_run_does_not_remove_a_linked_worktree(root: Path) -> None:
    pad = _kept_pad(root, "wtdry")
    owner = _worktree_owner(root, "owner4")
    _linked_worktree(owner, pad / "wt")
    before = _git_stdout("-C", os.fspath(owner), "worktree", "list", "--porcelain")
    result = _pass(root, dry_run=True)
    assert (pad / "wt" / "a.txt").exists()
    after = _git_stdout("-C", os.fspath(owner), "worktree", "list", "--porcelain")
    assert after == before, "a dry run performs no worktree operation"
    assert [row.session for row in result.content] == ["wtdry"]
    assert result.content[0].method == "worktree-remove"
    assert result.content[0].rescue_bundle == ""
    assert not (pad / "reap-rescue-wt.bundle").exists()


def test_a_submodule_gitdir_link_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "submod")
    tree = pad / "wtsub"
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /elsewhere/.git/modules/foo/worktrees/wtsub\n")
    (tree / "keep.txt").write_text("x\n")
    result = _pass(root)
    assert tree.exists() and (tree / "keep.txt").exists()
    assert result.content_kept == [("submod", "wtsub: a submodule pointer (never touched)")]


def test_a_dangling_worktree_pointer_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "dangling")
    tree = pad / "gone"
    tree.mkdir()
    (tree / ".git").write_text("gitdir: /nonexistent/repo/.git/worktrees/gone\n")
    result = _pass(root)
    assert tree.exists()
    reason = dict(result.content_kept)["dangling"]
    assert "HEAD does not resolve" in reason


def test_a_malformed_git_file_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "malformed")
    tree = pad / "weird"
    tree.mkdir()
    (tree / ".git").write_text("not a pointer\n")
    result = _pass(root)
    assert tree.exists()
    assert result.content_kept == [("malformed", "weird: the .git link is malformed")]


def test_a_symlinked_git_entry_is_kept(root: Path) -> None:
    pad = _kept_pad(root, "symgit")
    owner = _worktree_owner(root, "owner5")
    tree = pad / "linked"
    tree.mkdir()
    (tree / ".git").symlink_to(owner / ".git")
    result = _pass(root)
    assert tree.exists()
    assert result.content_kept == [("symgit", "linked: the .git entry is a symlink")]


def test_evidence_paths_are_never_taken_by_the_shape_arm(root: Path) -> None:
    pad = _kept_pad(root, "evidence")
    cache = pad / "r3" / "be" / "docs" / "evidence" / "session-load-central-cache"
    cache.mkdir(parents=True)
    (cache / "README.md").write_text("evidence\n")
    (cache / "bench_ab.json").write_text("{}\n")
    _stale_file(cache / "session-load.log")
    archive = pad / "docs" / "evidence"
    archive.mkdir(parents=True)
    (archive / "bundle.tar.gz").write_text("x\n")
    own_name = pad / "r3" / "evidence-build"
    own_name.mkdir()
    (own_name / "keep.bin").write_text("x\n")
    sibling = pad / "r3" / "deep-cache"
    sibling.mkdir()
    (sibling / "blob.bin").write_text("x\n")
    result = _pass(root)
    assert not sibling.exists(), "a plain shape match still goes"
    assert cache.exists() and (cache / "README.md").exists()
    assert not (
        cache / "session-load.log"
    ).exists(), "an exempted dir is still walked: rule (a) carries no evidence exemption"
    assert (archive / "bundle.tar.gz").exists()
    assert own_name.exists() and (own_name / "keep.bin").exists()
    assert [(row.session, row.reason) for row in result.content] == [
        ("evidence", "build shapes + stale output")
    ]
    reasons = [reason for session, reason in result.content_kept if session == "evidence"]
    assert any("session-load-central-cache: evidence path" in r for r in reasons)
    assert any("evidence-build: evidence path" in r for r in reasons)
    assert any("docs/evidence/bundle.tar.gz: evidence path" in r for r in reasons)


def _head_sha(repo: Path) -> str:
    """The commit ``repo``'s HEAD points at (for tip-recovery assertions)."""
    done = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT},
        timeout=60,
    )
    return done.stdout.strip()


def test_two_reclaimable_clones_get_one_bundle_each_and_both_tips_recover(
    root: Path,
) -> None:
    # Review F1: with ONE bundle slot per pad, the second tree's unique refs
    # were silently dropped and both trees removed. Per-tree bundles make each
    # tip recoverable from its own bundle, and each tree goes only after ITS
    # bundle verifies.
    pad = _kept_pad(root, "two-clones")
    tips: dict[str, str] = {}
    for name in ("clone-a", "clone-b"):
        tree = _merged_tree(pad, name, root)
        _git(tree, "checkout", "-qb", "stray")
        (tree / f"{name}.txt").write_text(f"{name}\n")
        _git(tree, "add", f"{name}.txt")
        _git(tree, "commit", "-qm", "stray")
        tips[name] = _head_sha(tree)
        _git(tree, "checkout", "-q", "main")
    result = _pass(root)
    assert not (pad / "clone-a").exists() and not (pad / "clone-b").exists()
    a = pad / "reap-rescue-clone-a.bundle"
    b = pad / "reap-rescue-clone-b.bundle"
    assert a.exists() and b.exists(), sorted(entry.name for entry in pad.iterdir())
    assert result.errors == 0
    assert result.content and len(result.content[0].rescue_bundles) == 2
    for name, bundle in (("clone-a", a), ("clone-b", b)):
        heads = _git_stdout("bundle", "list-heads", os.fspath(bundle))
        assert "refs/heads/stray" in heads and tips[name] in heads
        dest = root / f"recovered-{name}"
        _git_stdout("clone", "-q", "-b", "stray", os.fspath(bundle), os.fspath(dest))
        assert (dest / f"{name}.txt").read_text() == f"{name}\n"


def test_a_tag_only_unique_commit_is_bundled_before_the_tree_goes(root: Path) -> None:
    # Review F2: tags are durable refs. A tagged checkpoint whose branch was
    # deleted was invisible to the walk, and the tree went with no bundle.
    pad = _kept_pad(root, "tagged")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "checkpoint")
    (tree / "keepme.txt").write_text("checkpoint\n")
    _git(tree, "add", "keepme.txt")
    _git(tree, "commit", "-qm", "checkpoint")
    _git(tree, "tag", "keepme")
    _git(tree, "checkout", "-q", "main")
    _git(tree, "branch", "-qD", "checkpoint")
    result = _pass(root)
    assert not tree.exists()
    bundle = pad / "reap-rescue-clone.bundle"
    assert bundle.exists()
    heads = _git_stdout("bundle", "list-heads", os.fspath(bundle))
    assert "refs/tags/keepme" in heads
    dest = root / "tag-recovered"
    _git_stdout("clone", "-q", "-b", "keepme", os.fspath(bundle), os.fspath(dest))
    assert (dest / "keepme.txt").read_text() == "checkpoint\n"
    assert result.errors == 0


def _blob(tree: Path, payload: str = "local-only blob\n") -> str:
    """A blob written into ``tree``'s object store and referenced by nothing."""
    done = subprocess.run(
        ["git", "-C", str(tree), "hash-object", "-w", "--stdin"],
        input=payload,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT},
        timeout=60,
    )
    return done.stdout.strip()


def test_a_lone_non_commit_tag_ref_keeps_the_tree(root: Path) -> None:
    # Review F2b / QA Q1: the commit walk silently ignores a tag on a blob or
    # tree, so with that ref as the tree's ONLY local-unique one the walk was
    # empty and the tree was reclaimed with NO bundle (the blob lost). The
    # listing now runs BEFORE the empty-walk return.
    shapes = ("light", "annotated", "tree", "mixed")
    for name in shapes:
        pad = _kept_pad(root, f"nc-{name}")
        # One origin per pad: ``_merged_tree`` keys the bare origin on the tree
        # name, so a shared name would make the second pad's push a
        # non-fast-forward.
        tree = _merged_tree(pad, f"clone-{name}", root)
        if name == "tree":
            tree_sha = subprocess.run(
                ["git", "-C", str(tree), "rev-parse", "HEAD^{tree}"],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, **_GIT},
                timeout=60,
            ).stdout.strip()
            _git(tree, "tag", "snap", tree_sha)
        elif name == "annotated":
            _git(tree, "tag", "-a", "-m", "snap", "snap", _blob(tree))
        else:
            _git(tree, "tag", "snap", _blob(tree))
        if name == "mixed":
            _git(tree, "checkout", "-qb", "stray")
            (tree / "b.txt").write_text("b\n")
            _git(tree, "add", "b.txt")
            _git(tree, "commit", "-qm", "two")
            _git(tree, "checkout", "-q", "main")
    result = _pass(root)
    kept = dict(result.content_kept)
    for name in shapes:
        assert kept[f"nc-{name}"] == (f"clone-{name}: a local ref points at a non-commit object")
        assert (root / "sessions" / f"nc-{name}" / "scratchpad" / f"clone-{name}").exists()
    assert result.content == []


def test_a_clone_with_registered_worktrees_is_kept_whole(root: Path) -> None:
    # Review F3: the clone arm ignored worktree registrations, so removing the
    # store destroyed the worktrees' objects (including a worktree the same
    # pass kept). Fail closed: keep the clone, touch nothing.
    pad = _kept_pad(root, "ownerpad")
    owner = _merged_tree(pad, "owner", root)
    inside = pad / "inside-wt"
    outside = root / "worktrees" / "outside-wt"
    outside.parent.mkdir(parents=True, exist_ok=True)
    for target, label in ((inside, "inside"), (outside, "outside")):
        _git(owner, "checkout", "-qb", f"tmp-{label}")
        (owner / f"{label}.txt").write_text(f"{label}\n")
        _git(owner, "add", f"{label}.txt")
        _git(owner, "commit", "-qm", label)
        sha = _head_sha(owner)
        _git(owner, "checkout", "-q", "main")
        _git(owner, "branch", "-qD", f"tmp-{label}")
        _git(owner, "worktree", "add", "--detach", str(target), sha)
    result = _pass(root)
    assert owner.exists() and (owner / "a.txt").exists()
    assert (inside / "inside.txt").exists() and (outside / "outside.txt").exists()
    kept = [reason for session, reason in result.content_kept if session == "ownerpad"]
    assert any(reason.startswith("owner: has registered worktrees") for reason in kept), kept
    assert any(reason.startswith("inside-wt: HEAD is not merged") for reason in kept), kept
    assert result.content == []


def test_content_only_confines_the_phase_to_the_previewed_names(root: Path) -> None:
    # Review F4: the apply re-runs the pass, so without confinement a pad that
    # became eligible after the preview would be reclaimed unseen.
    for name in ("pad-a", "pad-b"):
        pad = _kept_pad(root, name)
        _stale_file(pad / "desktop-suite.log")
    preview = _pass(root, dry_run=True)
    assert sorted(row.session for row in preview.content) == ["pad-a", "pad-b"]
    result = _pass(root, content_only=["pad-a"])
    assert [row.session for row in result.content] == ["pad-a"]
    assert not (root / "sessions" / "pad-a" / "scratchpad" / "desktop-suite.log").exists()
    assert (root / "sessions" / "pad-b" / "scratchpad" / "desktop-suite.log").exists()


def test_an_entry_cap_abort_keeps_the_pad_and_counts_an_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = _kept_pad(root, "capped")
    log = _stale_file(pad / "desktop-suite.log")
    for index in range(5):
        (pad / f"note-{index}.txt").write_text("x\n")
    monkeypatch.setattr(dr, "CONTENT_MAX_ENTRIES", 3)
    result = _pass(root)
    assert log.exists(), "an aborted pad takes nothing"
    assert result.errors == 1
    assert any("more than 3 entries" in reason for _, reason in result.content_kept)


def test_a_repo_cap_abort_keeps_the_pad_and_counts_an_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = _kept_pad(root, "repocap")
    tree = _merged_tree(pad, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    _git(tree, "checkout", "-q", "main")
    monkeypatch.setattr(dr, "CONTENT_MAX_REPOS", 0)
    result = _pass(root)
    assert tree.exists()
    assert result.errors == 1
    assert any("more than 0 git repositories" in reason for _, reason in result.content_kept)


def test_an_unreadable_subtree_aborts_the_pad_and_takes_nothing(root: Path) -> None:
    pad = _kept_pad(root, "lockedpad")
    log = _stale_file(pad / "desktop-suite.log")
    locked = pad / "locked-dir"
    locked.mkdir()
    (locked / "inner.txt").write_text("x\n")
    os.chmod(locked, 0)
    try:
        result = _pass(root)
    finally:
        os.chmod(locked, 0o755)
    assert log.exists(), "an aborted pad takes nothing"
    assert result.errors == 1
    assert any("cannot be read" in reason for _, reason in result.content_kept)


def test_a_spent_budget_stops_the_content_loop_between_batches(root: Path) -> None:
    for name in ("budget-a", "budget-b"):
        pad = _kept_pad(root, name)
        _stale_file(pad / "desktop-suite.log")
    result = _pass(root, batch_size=1, budget_s=0.0)
    assert [row.session for row in result.content] == ["budget-a"]
    assert result.content_budget_exhausted is True
    assert result.content_remaining == 1
    assert not (root / "sessions" / "budget-a" / "scratchpad" / "desktop-suite.log").exists()
    assert (root / "sessions" / "budget-b" / "scratchpad" / "desktop-suite.log").exists()


def test_the_content_guard_re_stat_mirrors_rule_six(root: Path) -> None:
    # Review N1: a session that moved AFTER the scan is inside the window
    # again — the content guard must re-read the clock like the record pass's
    # rule 6, not trust the scan's snapshot.
    directory = _mk(root, "moved", origin="subagent", age_h=100)
    transcript = directory / "transcript.jsonl"
    os.utime(transcript, (NOW, NOW))
    cand = dr._Cand(directory, clock=NOW - 100 * HOUR, has_transcript=True)
    guard = dr._content_guard(
        cand, config_dir=root, now=NOW, cutoff=NOW - 48 * HOUR, live_resolved=None
    )
    assert guard.reason == "active since the scan"
    assert guard.age_hours(NOW) == 0.0


def test_content_of_a_young_session_is_kept_whole_inside_the_retention_window(
    root: Path,
) -> None:
    """The age gate is back (2026-10-19): live-adjacent content is not ours.

    The reversed policy reclaimed a build shape from a transcript touched an
    hour ago as long as no claim/lease/wake was visible. A pad whose activity is
    inside the record window is being worked in; its build shape survives, the
    guard's kept reason says why, and the RECORD stays too.
    """
    young = _mk(root, "young", age_h=1)
    pad = young / "scratchpad"
    pad.mkdir()
    shaped = pad / "build"
    shaped.mkdir()
    (shaped / "out.o").write_bytes(b"x" * 4096)
    notes = pad / "notes.md"
    notes.write_text("keep me\n")
    result = _pass(root)
    assert result.content == []
    assert ("young", "inside the retention window") in result.content_kept
    assert shaped.exists(), "a build shape inside the window is NOT reclaimed"
    assert notes.read_text() == "keep me\n"
    assert young.exists(), "the RECORD stays: the age window governs it"
    assert result.removed == []


def test_content_of_a_pad_with_no_activity_clock_is_kept(root: Path) -> None:
    """No clock is not old: the content guard fails closed like rule 1."""
    directory = _mk(root, "clockless", age_h=None)
    pad = directory / "scratchpad"
    pad.mkdir()
    shaped = pad / "build"
    shaped.mkdir()
    (shaped / "out.o").write_bytes(b"x" * 4096)
    result = _pass(root)
    assert result.content == []
    assert ("clockless", "no activity clock") in result.content_kept
    assert shaped.exists()


def test_content_of_a_live_claimed_session_is_untouched(root: Path) -> None:
    pad = _kept_pad(root, "livemod")
    _stale_file(pad / "big.log")
    (root / "sessions" / "livemod" / ".session.pid").write_text(str(os.getpid()))
    result = _pass(root)
    assert result.content == []
    assert result.content_kept == [("livemod", "claimed by a live process")]
    assert (pad / "big.log").exists()


def test_content_of_a_wake_armed_session_is_untouched(root: Path) -> None:
    pad = _kept_pad(root, "woken")
    _stale_file(pad / "big.log")
    wakes = root / "wakes"
    wakes.mkdir()
    (wakes / "woken.json").write_text(json.dumps({"schedules": [{"id": "w1"}]}))
    result = _pass(root)
    assert result.content == []
    assert result.content_kept == [("woken", "armed wake for this session")]
    assert (pad / "big.log").exists()


def test_content_of_a_monitored_session_is_untouched(root: Path) -> None:
    pad = _kept_pad(root, "watched")
    _stale_file(pad / "big.log")
    (root / "monitors").mkdir()
    (root / "monitors" / "watched.json").write_text(
        json.dumps({"monitors": [{"id": "m1", "every_ms": 60000}]})
    )
    result = _pass(root)
    assert result.content == []
    assert result.content_kept == [("watched", "armed monitor for this session")]
    assert (pad / "big.log").exists()


def test_content_of_a_pad_with_unread_spooled_mail_is_untouched(root: Path) -> None:
    """A question the user has not seen outranks reclaiming cache bytes."""
    pad = _kept_pad(root, "mailed")
    _stale_file(pad / "big.log")
    (pad.parent / "inbox.jsonl").write_text('{"x":1}\n')
    # Backdate the spool: a mailbox touched NOW is "active since the scan"
    # (mail is part of the activity clock), which would keep the pad before the
    # dedicated mail guard is consulted.
    os.utime(pad.parent / "inbox.jsonl", (NOW - 100 * HOUR, NOW - 100 * HOUR))
    result = _pass(root)
    assert result.content == []
    assert result.content_kept == [("mailed", "has unread spooled mail")]
    assert (pad / "big.log").exists()


def test_content_of_a_pad_with_an_open_ask_is_untouched(root: Path) -> None:
    """An answerable ask is live conversation, whatever the transcript age."""
    from local_operator.asks import store as ask_store

    pad = _kept_pad(root, "asking")
    _stale_file(pad / "big.log")
    stamp = ask_store.now_ms()
    assert ask_store.append_event(
        pad.parent,
        {
            "ask_id": "ask-1",
            "kind": ask_store.EVENT_QUEUED,
            "at": stamp,
            "expires_at": stamp + 600_000,
            "timeout_s": 600,
        },
    )
    result = _pass(root)
    assert result.content == []
    assert result.content_kept == [("asking", "has open asks")]
    assert (pad / "big.log").exists()


def test_record_guards_do_not_block_content_the_project_case(root: Path) -> None:
    directory = _mk(root, "kid")
    pad = directory / "scratchpad"
    pad.mkdir()
    _stale_file(pad / "big.log")
    _project(root, "proj", "active", ["kid"])
    result = _pass(root)
    assert "kid" in _kept(result), "the record is kept by the open project"
    assert [row.session for row in result.content] == ["kid"]


def test_the_scratchpad_remover_refuses_outside_paths_and_keeps_its_contract(
    root: Path,
) -> None:
    pad = _kept_pad(root, "guarded")
    sessions = root / "sessions"
    entry = pad / "junk"
    entry.mkdir()
    (entry / "x.txt").write_text("x\n")
    assert remove_scratchpad_entry(entry, config_dir=None, sessions_dir=sessions) is True
    assert not entry.exists()
    piece = pad / "keepme"
    piece.mkdir()
    assert remove_scratchpad_entry(pad, config_dir=None, sessions_dir=sessions) is False
    assert (
        remove_scratchpad_entry(sessions / "guarded", config_dir=None, sessions_dir=sessions)
        is False
    )
    victim = root / "victim.txt"
    victim.write_text("x")
    assert remove_scratchpad_entry(victim, config_dir=None, sessions_dir=sessions) is False
    symlinked = pad / "link"
    os.symlink(os.fspath(victim), os.fspath(symlinked))
    assert remove_scratchpad_entry(symlinked, config_dir=None, sessions_dir=sessions) is False
    assert piece.exists() and victim.exists() and symlinked.is_symlink()


def test_a_parent_users_pad_is_never_content_reclaimed(root: Path) -> None:
    """The audit reports both classes; the CONTENT layer takes from one.

    A parent (user) directory is not in the delegated pool at all, so its build
    tree survives however old and however shaped — and that is the promise the
    module docstring makes about the user's own conversations.
    """
    user = _mk(root, "mine", origin=None, age_h=100)
    pad = user / "scratchpad"
    pad.mkdir()
    shaped = pad / "build"
    shaped.mkdir()
    (shaped / "bundle.js").write_bytes(b"x" * 4096)
    notes = pad / "notes.md"
    notes.write_text("keep me\n")

    result = _pass(root)

    assert result.content == []
    assert shaped.exists() and notes.exists()
    assert user.exists()


def test_an_agent_workstream_pad_is_never_in_the_content_pool(root: Path) -> None:
    """Visible parent-class work is audit-only, however shaped and however old.

    ``agent-workstream`` is the user-facing parent class; the content pool is
    built from ``_is_deletable_dir`` candidates only, so its build tree is not
    even a content candidate.
    """
    directory = _mk(root, "flowpad", origin="agent-workstream", age_h=100)
    pad = directory / "scratchpad"
    pad.mkdir()
    shaped = pad / "build"
    shaped.mkdir()
    (shaped / "out.o").write_bytes(b"x" * 4096)
    result = _pass(root)
    assert result.content == []
    assert shaped.exists()


def test_a_live_subagents_scratchpad_and_record_survive_the_full_pass(root: Path) -> None:
    """Liveness and the age window are the content gates — so the full pass
    (record AND content) must leave a live child's pad and its transcript
    exactly where they were, even though the record is well past the window."""
    directory = _mk(root, "livemod", age_h=100)
    (directory / ".session.pid").write_text(str(os.getpid()))
    pad = directory / "scratchpad"
    pad.mkdir()
    shaped = pad / "build"
    shaped.mkdir()
    (shaped / "out.o").write_bytes(b"x" * 4096)
    notes = pad / "notes.md"
    notes.write_text("keep me\n")

    result = _pass(root)

    assert result.removed == []
    assert directory.exists() and (directory / dr.TRANSCRIPT_FILENAME).exists()
    assert shaped.exists() and notes.exists()
    assert ("livemod", "claimed by a live process") in result.content_kept


def test_a_spent_budget_stops_even_when_no_pad_has_reclaimable_content(root: Path) -> None:
    """Minor 1: the pre-fix deadline check ran only at a 100-removal/100-failure
    batch boundary, so a pool of pads with nothing to reclaim walked to the end
    and never set ``content_budget_exhausted``. The per-pad check must stop after
    the one-pad progress guarantee."""
    for name in ("plain-a", "plain-b", "plain-c"):
        pad = _kept_pad(root, name)
        (pad / "notes.md").write_text("keep\n")

    result = _pass(root, batch_size=100, budget_s=0.0)

    assert result.content == []
    assert result.content_budget_exhausted is True
    assert result.content_remaining == 2


# --------------------------------------------------------------------------
# The non-git COPY arm (content rule (d))
# --------------------------------------------------------------------------

#: The candidate floor is 50 MiB and the proof hash-reads every byte, so these
#: tests build a real 55 MiB file rather than patching the constant: the module
#: binds ``min_bytes`` as a default argument, and a patched global would prove
#: nothing about the shipped floor.
COPY_MB = 55


def _big_file(path: Path, *, fill: bytes = b"\0", size_mb: int = COPY_MB) -> Path:
    """A real file of ``size_mb``; ``fill`` changes the last byte (and the blob)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.seek(size_mb * 1024 * 1024 - 1)
        handle.write(fill[-1:])
    return path


def _copy_reference(root: Path, name: str = "source") -> Path:
    """A reference repo with a bare origin, kept OUTSIDE every pad."""
    origin = root / "copy-origins" / f"{name}.git"
    origin.parent.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "--bare", "-b", "main", os.fspath(origin))
    repo = root / "copy-refs" / name
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "remote", "add", "origin", os.fspath(origin))
    return repo


def _publish(repo: Path) -> None:
    """Commit everything and publish ``main`` as the merged trunk."""
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "content")
    _git(repo, "push", "-q", "origin", "HEAD:main")
    _git(repo, "fetch", "-q", "origin")
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")


def _copy_tree(source: Path, dest: Path) -> Path:
    """Copy every working-tree file of ``source`` to ``dest`` (never ``.git``)."""
    dest.mkdir(parents=True)
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if ".git" in relative.parts:
            continue
        if path.is_dir():
            (dest / relative).mkdir(parents=True, exist_ok=True)
        else:
            (dest / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest / relative)
    return dest


def _copy_policy(references: tuple[Path, ...] = (), **kwargs: Any) -> CleanupPolicy:
    return CleanupPolicy(
        delegated_enabled=True,
        delegated_scratchpad_enabled=True,
        delegated_non_git_copies_enabled=True,
        delegated_non_git_copy_references=tuple(os.fspath(path) for path in references),
        **kwargs,
    )


def _copy_provider(*references: Path, **kwargs: Any):
    """``run_delegated_pass`` takes a provider, not a policy instance."""
    policy = _copy_policy(references, **kwargs)
    return lambda: policy


def _published_source(root: Path) -> Path:
    source = _copy_reference(root)
    _big_file(source / "payload")
    (source / "sub").mkdir()
    (source / "sub" / "a.txt").write_text("alpha\n")
    _publish(source)
    return source


def test_a_fully_reproducible_copy_is_reclaimed_file_by_file(root: Path) -> None:
    """Every byte exists at the same path in a merged tree: the files go."""
    source = _published_source(root)
    pad = _kept_pad(root, "copied")
    copy = _copy_tree(source, pad / "copy")
    total = sum(path.stat().st_size for path in copy.rglob("*") if path.is_file())

    result = _pass(root, policy=_copy_provider(source))

    assert not (copy / "payload").exists()
    assert not (copy / "sub" / "a.txt").exists()
    assert copy.exists(), "only matched FILES are removed; the directory stays"
    assert [(row.session, row.classes, row.entries) for row in result.content] == [
        ("copied", ("non-git copy",), 2)
    ]
    assert result.content[0].bytes == total
    assert result.copy_candidates == 1
    assert result.copy_candidate_bytes == total
    assert result.copy_reclaimed_bytes == total
    assert result.copy_skipped is None
    assert result.errors == 0


def test_a_copy_with_unique_files_keeps_only_them(root: Path) -> None:
    """Path+blob mismatch is a keep: session artifacts are never proof."""
    source = _published_source(root)
    pad = _kept_pad(root, "partial")
    copy = _copy_tree(source, pad / "copy")
    artifact = copy / "artifact.log"
    artifact.write_text("only this run produced it\n")

    result = _pass(root, policy=_copy_provider(source))

    assert artifact.exists()
    assert not (copy / "payload").exists() and not (copy / "sub" / "a.txt").exists()
    assert [(name, "unmatched file(s)" in reason) for name, reason in result.content_kept] == [
        ("partial", True)
    ]
    assert "artifact.log" in result.content_kept[0][1]


def test_a_copy_below_the_share_threshold_keeps_everything(root: Path) -> None:
    """0% matched is a refusal of the WHOLE candidate, with the share named."""
    source = _published_source(root)
    pad = _kept_pad(root, "foreign")
    copy = pad / "copy"
    _big_file(copy / "payload", fill=b"x")  # same name, different bytes
    (copy / "sub").mkdir()
    (copy / "sub" / "a.txt").write_text("alpha\n")

    result = _pass(root, policy=_copy_provider(source))

    assert (copy / "payload").exists() and (copy / "sub" / "a.txt").exists()
    assert result.content == []
    assert result.copy_reclaimed_bytes == 0
    reason = dict(result.content_kept)["foreign"]
    # A nonzero share that truncates to zero reads as "<1%", never "0%" beside
    # 6 bytes (design C4): the earlier spelling made the instrument look broken.
    assert "only <1% of its bytes" in reason and "match a merged tree" in reason


def test_a_copy_with_no_reference_repository_is_kept(root: Path) -> None:
    """No configured reference and none in the pad: nothing can be proved."""
    pad = _kept_pad(root, "unprovable")
    copy = pad / "copy"
    _big_file(copy / "payload")

    result = _pass(root, policy=lambda: _copy_policy())

    assert (copy / "payload").exists()
    assert result.content == []
    assert result.copy_candidates == 0
    assert result.copy_skipped == "no reference repository"


def test_a_nested_git_refuses_the_copy_and_the_git_arm_still_sees_it(root: Path) -> None:
    """The copy arm must never delete a repository arm (c) would keep."""
    source = _published_source(root)
    pad = _kept_pad(root, "nested")
    copy = _copy_tree(source, pad / "code")
    nested = copy / "project"
    nested.mkdir()
    _git(nested, "init", "-q", "-b", "main")
    (nested / "f").write_text("x")
    _git(nested, "add", "f")
    _git(nested, "commit", "-qm", "c")  # no remote: unmerged

    result = _pass(root, policy=_copy_provider(source))

    assert (copy / "payload").exists(), "a nested repository blocks this arm below it"
    reasons = [reason for name, reason in result.content_kept if name == "nested"]
    assert any("contains a git repository" in reason for reason in reasons)
    assert any("project:" in reason for reason in reasons), reasons
    assert result.copy_reclaimed_bytes == 0


def test_an_unmerged_reference_does_not_qualify(root: Path) -> None:
    """A repo with no remote trunk proves nothing, however matching it looks."""
    source = _published_source(root)
    unmerged = root / "copy-refs" / "unmerged"
    unmerged.mkdir(parents=True)
    _git(unmerged, "init", "-q", "-b", "main")
    _big_file(unmerged / "payload")
    _git(unmerged, "add", "payload")
    _git(unmerged, "commit", "-qm", "c")
    pad = _kept_pad(root, "nostrunk")
    copy = _copy_tree(source, pad / "copy")

    result = _pass(root, policy=_copy_provider(unmerged))

    assert (copy / "payload").exists()
    assert result.copy_candidates == 0
    reasons = [reason for name, reason in result.content_kept if name == "nostrunk"]
    assert any("no qualifying reference repository" in reason for reason in reasons), reasons


def test_an_empty_directory_scaffold_is_not_an_error(root: Path) -> None:
    """Measured: a scratch HOME's empty ``Library`` has entries and zero bytes."""
    pad = _kept_pad(root, "scaffold")
    (pad / "review-home" / "Library" / "Caches").mkdir(parents=True)

    report = _report(root / "sessions", min_store_bytes=1)

    assert report.errors == 0 and report.candidates == []

    result = _pass(root, policy=_copy_provider(_published_source(root)))
    assert result.errors == 0
    assert not any("zero files" in reason for _, reason in result.content_kept)


def test_zero_files_with_real_bytes_is_still_an_impossible_result(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard needs a SECOND source; its contradiction is what it reports."""
    pad = _kept_pad(root, "vacuouscopy")
    scaffold = pad / "link-only"
    scaffold.mkdir()
    os.symlink("/nonexistent", scaffold / "link")
    # The walk sees one entry and no regular files; the independent measure
    # reports bytes, which is the measured "0 files in a 1.0 GB copy" shape.
    monkeypatch.setattr(dr, "_bounded_dir_stats", lambda *a, **k: (4096, 1))

    with pytest.raises(dr.NonGitCopyScanError, match="zero files from a non-empty tree"):
        dr._prove_copy(scaffold, trees=())

    report = _report(root / "sessions", min_store_bytes=1)
    assert report.errors == 1
    assert report.candidates[0].error is True
    assert "zero files" in report.candidates[0].reason

    result = _pass(root, policy=_copy_provider(_published_source(root)))
    assert result.errors == 1
    assert any("zero files" in reason for _, reason in result.content_kept)


def test_the_store_guard_means_could_not_see_the_store(root: Path) -> None:
    """Both directions of the vacuous guard, measured (review B3b).

    A store whose PADS WERE SCANNED and hold no plain copies is an honest
    empty report; only a store with no reachable scratchpad directory over the
    floor is the instrument failing.
    """
    session = root / "sessions" / "fileonly"
    (session / "scratchpad").mkdir(parents=True)
    (session / "scratchpad" / "notes.txt").write_text("x")
    honest = _report(root / "sessions", min_store_bytes=1)
    assert honest.candidates == [] and honest.count == 0

    # No scratchpad directory at all, over a store that holds bytes: the scan
    # could not see the class, so it must not read as "nothing to reclaim".
    blind = root / "blind-store" / "sessions"
    (blind / "transcript-only").mkdir(parents=True)
    (blind / "transcript-only" / "transcript.jsonl").write_text("x" * 64)
    with pytest.raises(dr.NonGitCopyScanError, match="could not see any scratchpad"):
        _report(blind, min_store_bytes=1)

    empty = root / "empty-store" / "sessions"
    empty.mkdir(parents=True)
    assert _report(empty, min_store_bytes=1).candidates == []


def test_an_unreadable_store_raises_instead_of_reporting_empty(root: Path) -> None:
    """An unlistable store is never "nothing to reclaim" (review B3a)."""
    not_a_store = root / "sessions-is-a-file"
    not_a_store.write_text("not a directory")
    with pytest.raises(dr.NonGitCopyScanError, match="store cannot be read"):
        _report(not_a_store)


def test_an_unreadable_file_aborts_the_whole_pad(root: Path) -> None:
    """R5-1: a mode-000 fixture inside a real candidate keeps the ENTIRE pad.

    Measured before this change: the candidate was kept, an earlier sibling's
    removal still ran, and 8,192 bytes of the pad went. "Could not look" is keep,
    for the pad — the same answer the pad's own walk gives for its own entries.
    """
    source = _published_source(root)
    # The reference must hold the SAME path, or the proof would never open the
    # file (a path no tree has is unmatched without a read) and the test would
    # prove nothing about the unreadable case.
    (source / "sub" / "private.txt").write_text("published\n")
    _publish(source)
    pad = _kept_pad(root, "private")
    copy = _copy_tree(source, pad / "copy")
    private = copy / "sub" / "private.txt"
    private.write_text("secret\n")
    os.chmod(private, 0o000)
    # The pad's other arm planned a removal first (``big.log`` sorts before the
    # copy and is stale enough to take): the abort must withdraw it too.
    other = _stale_file(pad / "big.log")

    try:
        dry = _pass(root, dry_run=True, policy=_copy_provider(source))
        result = _pass(root, policy=_copy_provider(source))
    finally:
        os.chmod(private, 0o600)

    assert dry.content == []
    assert (copy / "payload").exists(), "the whole candidate is kept"
    assert other.exists(), "the earlier shape/stale removal is withdrawn"
    reasons = [reason for name, reason in result.content_kept if name == "private"]
    assert any("could not be looked at completely" in reason for reason in reasons), reasons


def test_a_report_lists_both_provable_and_withheld_copies(root: Path) -> None:
    """``would reclaim now`` and ``proof ok, inside the window`` are separate."""
    source = _published_source(root)
    old_pad = _kept_pad(root, "oldcopy")
    _copy_tree(source, old_pad / "copy")
    # A KEPT record that is nevertheless young: the parent's roster keeps the
    # session, while its own 1 h transcript clock puts it inside the window.
    _mk(root, "parent-youngcopy", None, age_h=10, roster=["youngcopy"])
    young_pad = _mk(root, "youngcopy", age_h=1) / "scratchpad"
    young_pad.mkdir()
    _copy_tree(source, young_pad / "copy")

    report = _report(root / "sessions", references=(os.fspath(source),), now=NOW, window_hours=48)

    rows = {row.session: row for row in report.candidates}
    assert rows["oldcopy"].proof_ok and rows["oldcopy"].would_reclaim
    assert rows["youngcopy"].proof_ok and not rows["youngcopy"].would_reclaim
    assert "inside the 48h window" in rows["youngcopy"].reason
    assert report.reclaimable_sessions == 1 and report.within_window_sessions == 1
    assert rows["youngcopy"].waiting is True and rows["oldcopy"].waiting is False
    assert report.reclaimable_bytes == rows["oldcopy"].matched_bytes
    assert rows["oldcopy"].proved_by == (os.path.realpath(source),)


def test_the_report_counts_sessions_not_provable_subtrees(root: Path) -> None:
    """One session with two provable siblings is ONE session (design D2)."""
    source = _published_source(root)
    pad = _kept_pad(root, "twocopies")
    _copy_tree(source, pad / "a")
    _copy_tree(source, pad / "b")

    report = _report(root / "sessions", references=(os.fspath(source),), now=NOW, window_hours=48)

    assert report.count == 2, "both top-level directories are candidates"
    assert report.reclaimable_sessions == 1
    assert report.reclaimable_bytes == sum(
        row.matched_bytes for row in report.candidates if row.would_reclaim
    )


def test_a_dry_run_lists_the_copy_and_removes_nothing(root: Path) -> None:
    source = _published_source(root)
    pad = _kept_pad(root, "drycopy")
    copy = _copy_tree(source, pad / "copy")
    total = sum(path.stat().st_size for path in copy.rglob("*") if path.is_file())

    result = _pass(root, policy=_copy_provider(source), dry_run=True)

    assert (copy / "payload").exists()
    assert [(row.classes, row.bytes) for row in result.content] == [(("non-git copy",), total)]
    assert result.copy_reclaimed_bytes == total


def test_the_hash_budget_defers_a_candidate(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _published_source(root)
    pad = _kept_pad(root, "budgeted")
    copy = _copy_tree(source, pad / "copy")
    monkeypatch.setattr(dr, "NON_GIT_COPY_HASH_BUDGET_BYTES", 1)

    result = _pass(root, policy=_copy_provider(source))

    assert (copy / "payload").exists()
    assert result.copy_budget_exhausted is True
    assert result.copy_candidates == 1 and result.copy_reclaimed_bytes == 0
    assert "hash budget" in dict(result.content_kept)["budgeted"]


def test_the_copy_arm_off_leaves_the_copy_alone(root: Path) -> None:
    """The switch is the gate: no proof runs and nothing under the copy moves."""
    source = _published_source(root)
    pad = _kept_pad(root, "offcopy")
    copy = _copy_tree(source, pad / "copy")

    result = _pass(
        root,
        policy=lambda: CleanupPolicy(delegated_enabled=True, delegated_scratchpad_enabled=True),
    )

    assert (copy / "payload").exists()
    assert result.content == []
    assert result.copy_candidates == 0
    assert result.copy_skipped == "disabled"


def test_a_refused_removal_keeps_the_file_and_counts_an_error(root: Path) -> None:
    source = _published_source(root)
    pad = _kept_pad(root, "stuckcopy")
    copy = _copy_tree(source, pad / "copy")
    os.chmod(copy, 0o555)  # readable, not writable: the unlink fails
    try:
        result = _pass(root, policy=_copy_provider(source))
    finally:
        os.chmod(copy, 0o755)

    assert (copy / "payload").exists(), "the refused file is kept"
    assert result.errors == 1
    assert all(row.bytes == 6 for row in result.content), "only sub/a.txt was removable"
    # THE PASS COUNTER IS WHAT WAS TAKEN, NOT WHAT WAS PLANNED (review B2):
    # the planned 55 MB payload never left, so only its sibling's 6 bytes count.
    assert result.copy_reclaimed_bytes == 6
    assert any("cannot be removed" in reason for _, reason in result.content_kept)


def test_a_polluted_git_dir_cannot_redirect_the_proof(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduced: ``GIT_DIR=<repoB>/.git`` made ``_merged_tree(repoA)`` list B."""
    first = _published_source(root)
    second = _copy_reference(root, "other")
    (second / "payload").write_text("a different payload\n")
    _publish(second)

    monkeypatch.setenv("GIT_DIR", os.fspath(second / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", os.fspath(second))
    merged = dr._merged_tree(os.fspath(first))

    assert merged is not None
    payload = first / "payload"
    assert merged[1]["payload"] == dr._blob_sha1(payload, payload.stat().st_size)
    assert merged[1]["payload"] != dr._blob_sha1(
        second / "payload", (second / "payload").stat().st_size
    )


def test_in_pad_references_are_capped_and_sorted(root: Path) -> None:
    """A pad with many repos contributes at most CONTENT_MAX_REPOS, in name order."""
    pad = _kept_pad(root, "manyrepos")
    for index in range(10):
        repo = pad / f"repo-{index}"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")

    repos = dr._repos_in(pad)

    assert len(repos) == dr.CONTENT_MAX_REPOS
    assert [path.name for path in repos] == sorted(path.name for path in repos)


def test_a_pad_with_no_copy_shaped_directory_resolves_no_references(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The arm must not walk for repos in a pad it could never prove anything in."""
    pad = _kept_pad(root, "nothingtoprove")
    (pad / "notes.txt").write_text("not a copy\n")
    source = _published_source(root)
    calls: list[Path] = []

    def counted(path: Path) -> list[Path]:
        calls.append(path)
        return []

    monkeypatch.setattr(dr, "_repos_in", counted)
    result = _pass(root, policy=_copy_provider(source))

    assert calls == []
    assert result.content == [] and result.copy_candidates == 0


def test_a_hash_cache_hit_is_not_charged_to_the_budget(root: Path) -> None:
    """A refused parent re-offers files its child will hash; only reads cost."""
    source = _published_source(root)
    pad = _kept_pad(root, "cached")
    copy = _copy_tree(source, pad / "copy")
    merged = dr._merged_tree(os.fspath(source))
    assert merged is not None
    trees = ((os.path.realpath(source), merged[1]),)
    cache = dr._HashCache()

    first = dr._prove_copy(copy, trees=trees, cache=cache)
    second = dr._prove_copy(copy, trees=trees, cache=cache)

    assert first.ok and second.ok
    assert first.hashed_bytes > 0
    assert second.hashed_bytes == 0


def test_the_report_keeps_a_copy_the_pass_would_refuse(root: Path) -> None:
    """Both pad-root guards the pass applies must reach the report (review B1)."""
    source = _published_source(root)
    root_git = _kept_pad(root, "rootgit")
    _copy_tree(source, root_git / "copy")
    (root_git / ".git").write_text("gitdir: elsewhere\n")
    session_git = _kept_pad(root, "sessiongit")
    _copy_tree(source, session_git / "copy")
    (session_git.parent / ".git").write_text("gitdir: elsewhere\n")

    report = _report(
        root / "sessions",
        references=(os.fspath(source),),
        now=NOW,
        window_hours=48,
    )

    rows = {row.session: row for row in report.candidates}
    assert rows["rootgit"].would_reclaim is False
    assert rows["rootgit"].reason == "the scratchpad root is itself a git tree"
    assert rows["sessiongit"].would_reclaim is False
    assert rows["sessiongit"].reason == "the session directory is itself a git tree"
    assert report.reclaimable_sessions == 0
    assert report.kept_candidates == 2


def test_a_sha256_reference_is_refused_with_its_object_format(root: Path) -> None:
    """A SHA-256 repo silently matches nothing; say WHY it is unusable (D4)."""
    source = _published_source(root)
    sha = root / "copy-refs" / "sha256"
    sha.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "-q", "--object-format=sha256", "-b", "main", str(sha)],
        check=True,
        capture_output=True,
        env={**os.environ, **_GIT},
    )
    _big_file(sha / "payload")
    origin = root / "copy-origins" / "sha256.git"
    subprocess.run(
        [
            "git",
            "init",
            "-q",
            "--bare",
            "--object-format=sha256",
            "-b",
            "main",
            str(origin),
        ],
        check=True,
        capture_output=True,
        env={**os.environ, **_GIT},
    )
    _git(sha, "remote", "add", "origin", str(origin))
    _git(sha, "add", "-A")
    _git(sha, "commit", "-qm", "content")
    _git(sha, "push", "-q", "origin", "HEAD:main")
    _git(sha, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    pad = _kept_pad(root, "sha256ref")
    copy = _copy_tree(source, pad / "copy")

    report = _report(root / "sessions", references=(os.fspath(sha),), now=NOW, window_hours=48)

    rows = [row for row in report.candidates if row.session == "sha256ref"]
    assert rows, "the candidate must still be reported"
    assert all("reference object format is sha256" in row.reason for row in rows)
    assert not any(row.would_reclaim for row in rows)
    assert (copy / "payload").exists()


def test_the_early_refusal_uses_the_one_merged_tree_phrase(root: Path) -> None:
    """One refusal phrase in both bounds; no "at a merged-tree path" variant."""
    source = _published_source(root)
    pad = _kept_pad(root, "earlybound")
    copy = _copy_tree(source, pad / "copy")
    _big_file(copy / "run-only.bin", fill=b"y")  # a path no merged tree has

    result = _pass(root, policy=_copy_provider(source))

    reason = dict(result.content_kept)["earlybound"]
    assert "at most" in reason and "match a merged tree" in reason
    assert "merged-tree path" not in reason
    assert (copy / "payload").exists(), "the whole candidate is kept"


def test_candidates_are_recursive_and_the_largest_provable_subtree_wins(root: Path) -> None:
    """``qa-1232/`` matches nothing; its ``base-repo/`` child matches nearly all."""
    source = _published_source(root)
    pad = _kept_pad(root, "qacopy")
    run = pad / "qa-1232"
    run.mkdir()
    (run / "notes.md").write_text("session artifacts\n")
    copy = _copy_tree(source, run / "base-repo")

    report = _report(root / "sessions", references=(os.fspath(source),), now=NOW, window_hours=48)
    rows = {row.path: row for row in report.candidates}
    parent = rows["qacopy/scratchpad/qa-1232"]
    child = rows["qacopy/scratchpad/qa-1232/base-repo"]
    assert parent.top_level and not parent.proof_ok
    assert not child.top_level and child.proof_ok
    assert report.count == 1, "the summary counts the top-most attempt only"

    result = _pass(root, policy=_copy_provider(source))
    assert not (copy / "payload").exists()
    assert result.copy_candidates == 1
    assert result.copy_reclaimed_bytes > 0


def test_an_evidence_named_refused_segment_is_reached_by_the_arm(root: Path) -> None:
    """The gate matches the walk: ``evidence-build`` is kept but DESCENDED into."""
    source = _published_source(root)
    pad = _kept_pad(root, "evidencecopy")
    copy = _copy_tree(source, pad / "evidence-build" / "base-repo")
    from local_operator.scratchpad import _is_refused_segment

    assert _is_refused_segment("evidence-build"), "the fixture must be a refused name"

    report = _report(root / "sessions", references=(os.fspath(source),), now=NOW, window_hours=48)
    rows = {row.path: row for row in report.candidates}
    row = rows["evidencecopy/scratchpad/evidence-build/base-repo"]
    assert row.proof_ok and row.would_reclaim
    assert report.count == 1, "the copy under the evidence name is a top-level attempt"

    result = _pass(root, policy=_copy_provider(source))
    assert not (copy / "payload").exists()
    assert result.copy_candidates == 1 and result.copy_reclaimed_bytes > 0


def test_a_missing_store_is_an_honest_empty_report(root: Path) -> None:
    """A fresh install has no ``sessions/``: empty report, not exit 3 (review 2)."""
    missing = root / "fresh-install" / "sessions"

    report = _report(missing, min_store_bytes=1)

    assert report.candidates == [] and report.errors == 0
    assert report.skipped == "no store"


def test_an_unreadable_pad_is_counted_as_an_error(root: Path) -> None:
    """A pad the scan cannot list must be loud, not a silent zero (review 3)."""
    pad = _kept_pad(root, "unreadablepad")
    (pad / "copy").mkdir()
    (pad / "copy" / "payload").write_bytes(b"x" * 64)
    os.chmod(pad, 0o000)
    try:
        report = _report(root / "sessions", min_store_bytes=1)
    finally:
        os.chmod(pad, 0o755)

    assert report.errors == 1
    assert any(row.error and "scratchpad cannot be read" in row.reason for row in report.candidates)


def test_a_non_delegated_proof_is_not_reported_as_waiting(root: Path) -> None:
    """Waiting means the PASS would act once the window passes (review 4)."""
    source = _published_source(root)
    session = root / "sessions" / "usercopy"
    session.mkdir()
    (session / "transcript.jsonl").write_text('{"type": "message"}\n')
    os.utime(session / "transcript.jsonl", (NOW - 1 * 3600, NOW - 1 * 3600))
    pad = session / "scratchpad"
    pad.mkdir()
    _copy_tree(source, pad / "copy")

    report = _report(root / "sessions", references=(os.fspath(source),), now=NOW, window_hours=48)

    row = next(row for row in report.candidates if row.session == "usercopy")
    assert row.proof_ok is True
    assert row.waiting is False
    assert row.reason == "not a delegated session"
    assert report.within_window_sessions == 0


def test_the_proof_is_a_union_across_reference_repositories(root: Path) -> None:
    """A file proves when ANY reference has it: one repo per half is enough."""
    first = _copy_reference(root, "first")
    _big_file(first / "payload")
    _publish(first)
    second = _copy_reference(root, "second")
    (second / "sub").mkdir()
    (second / "sub" / "a.txt").write_text("alpha\n")
    _publish(second)
    pad = _kept_pad(root, "unioned")
    copy = _copy_tree(first, pad / "copy")
    (copy / "sub").mkdir()
    (copy / "sub" / "a.txt").write_text("alpha\n")

    report = _report(
        root / "sessions",
        references=(os.fspath(first), os.fspath(second)),
        now=NOW,
        window_hours=48,
    )
    row = report.candidates[0]
    assert row.proof_ok and row.matched_bytes >= COPY_MB * 1024 * 1024
    assert set(row.proved_by) == {
        os.path.realpath(first),
        os.path.realpath(second),
    }


def test_an_operator_hold_refuses_a_provable_copy_in_both_surfaces(root: Path) -> None:
    """A hold outranks proof: the held pad takes nothing, its sibling still goes."""
    source = _published_source(root)
    held_pad = _kept_pad(root, "heldcopy")
    held_copy = _copy_tree(source, held_pad / "copy")
    free_pad = _kept_pad(root, "freecopy")
    free_copy = _copy_tree(source, free_pad / "copy")

    report = _report(
        root / "sessions",
        references=(os.fspath(source),),
        holds=("heldcopy",),
        now=NOW,
        window_hours=48,
    )
    rows = {row.session: row for row in report.candidates}
    assert rows["heldcopy"].would_reclaim is False
    assert rows["heldcopy"].reason == "operator hold"
    assert rows["freecopy"].would_reclaim is True and rows["freecopy"].reason == ""

    result = _pass(
        root,
        policy=_copy_provider(source, delegated_non_git_copy_holds=("heldcopy",)),
    )

    assert (held_copy / "payload").exists(), "the held copy is untouched"
    assert not (free_copy / "payload").exists(), "its unheld sibling is reclaimed"
    assert any(
        name == "heldcopy" and "operator hold" in reason for name, reason in result.content_kept
    )
    assert result.copy_candidates == 1, "only the unheld sibling was attempted"


def test_unreadable_holds_skip_the_arm_entirely(root: Path) -> None:
    """An unparseable hold list is "I cannot tell", never "nothing is held"."""
    source = _published_source(root)
    pad = _kept_pad(root, "unreadableholds")
    copy = _copy_tree(source, pad / "copy")
    policy = _copy_policy((source,), delegated_non_git_copy_holds_unreadable=True)

    result = _pass(root, policy=lambda: policy)

    assert (copy / "payload").exists(), "a skipped arm takes nothing"
    assert result.copy_skipped == "holds unreadable"
    assert result.copy_candidates == 0

    report = _report(root / "sessions", references=(os.fspath(source),), holds=None, now=NOW)
    assert report.skipped == "holds unreadable" and report.candidates == []


def test_a_sub_threshold_parent_is_descended_into(root: Path) -> None:
    """The measured shape: the copy sits under a small run dir (``r3/normal-prev``)."""
    source = _published_source(root)
    pad = _kept_pad(root, "nestedrun")
    run = pad / "r3"  # a few bytes of artifacts, far below the 50 MiB floor
    run.mkdir()
    (run / "notes.md").write_text("run artifacts\n")
    copy = _copy_tree(source, run / "normal-prev")

    result = _pass(root, policy=_copy_provider(source))

    assert not (copy / "payload").exists()
    assert result.copy_reclaimed_bytes > 0


# --------------------------------------------------------------------------
# Pad recency floor: a transcript's age is not the pad's age
# --------------------------------------------------------------------------


def test_a_nested_write_inside_the_grace_keeps_the_whole_pad(root: Path) -> None:
    """A 60 h-old transcript must not make a one-minute-old nested file disposable.

    The other process/session is modelled by writing by absolute path after the
    pad was built; the transcript is deliberately untouched. Before the floor,
    the build-shape arm takes ``build/`` whole without checking its contents.
    """
    pad = _kept_pad(root, "pad-recency-incident")
    _age(
        root / "sessions" / "pad-recency-incident" / "transcript.jsonl",
        NOW - 60 * HOUR,
    )
    shape = pad / "build"
    shape.mkdir()
    stale = _stale_file(shape / "old-output.bin")
    moment = time.time()
    _age(
        stale,
        moment - 24 * HOUR,
    )
    # NON-SHAPE parent: the planner descends here, unlike the build shape.
    nested = pad / "worker" / "current"
    nested.mkdir(parents=True)
    touched = nested / "hand-edit.txt"
    touched.write_text("another process owns this write\n")
    moment = touched.stat().st_mtime + 60
    _age(
        touched,
        moment - 60,
    )
    for directory in (shape, pad / "worker", nested):
        _age(
            directory,
            moment - 3 * 24 * HOUR,
        )
    _age(
        pad,
        moment - 3 * 24 * HOUR,
    )
    cand = dr._Cand(
        root / "sessions" / "pad-recency-incident",
        clock=NOW - 60 * HOUR,
        has_transcript=True,
    )
    result = dr._reclaim_pad_content(
        cand,
        config_dir=root,
        now=moment,
        cutoff=moment - 48 * HOUR,
        live_resolved=None,
        sessions_dir=root / "sessions",
        dry_run=False,
        actor="cli",
        trigger="manual",
    )
    assert touched.exists(), "a nested write one minute old must survive"
    assert stale.exists(), "a fresh nested write keeps the whole pad, not one file"
    assert result.row is None
    assert result.kept == [dr.CONTENT_PAD_RECENT_REASON], result.kept


def _age(path: Path, stamp: float) -> None:
    """Set one file or directory's atime and mtime together (pyright-typed)."""
    os.utime(path, (stamp, stamp))


def _old_pad(root: Path, name: str, *, moment: float) -> Path:
    """A pad with an old transcript and a stale build shape, outside the grace."""
    pad = _kept_pad(root, name)
    # _kept_pad creates the parent's directory after the transcript, so its
    # directory mtime is fresh; age it after every fixture operation.
    parent = pad.parent
    _age(
        root / "sessions" / name / "transcript.jsonl",
        moment - 60 * HOUR,
    )
    shape = pad / "build"
    shape.mkdir()
    _stale_file(shape / "old.bin", age_h=72)
    for path in (shape / "old.bin",):
        _age(
            path,
            moment - 48 * HOUR,
        )
    _age(
        shape,
        moment - 48 * HOUR,
    )
    # The test's `now` is deliberately ahead of the filesystem clock used while
    # building the fixture; parent mtimes must be aged against that same clock.
    _age(
        pad.parent,
        moment - 48 * HOUR,
    )
    _age(
        pad,
        moment - 48 * HOUR,
    )
    _age(
        parent,
        moment - 48 * HOUR,
    )
    return pad


def _old_copy_pad(root: Path, name: str, *, moment: float) -> tuple[Path, Path]:
    source = _published_source(root)
    pad = _kept_pad(root, name)
    parent = pad.parent
    _age(
        root / "sessions" / name / "transcript.jsonl",
        moment - 60 * HOUR,
    )
    copy = _copy_tree(source, pad / "copy")
    for path in copy.rglob("*"):
        _age(
            path,
            moment - 48 * HOUR,
        )
    _age(
        copy,
        moment - 48 * HOUR,
    )
    _age(
        pad,
        moment - 48 * HOUR,
    )
    _age(
        pad.parent,
        moment - 48 * HOUR,
    )
    _age(
        parent,
        moment - 48 * HOUR,
    )
    return source, copy


def test_an_old_pad_is_still_reclaimed_after_the_grace(root: Path) -> None:
    """The floor is a guard, not a disable switch for the content layer."""
    moment = time.time() + 60
    pad = _old_pad(root, "old-pad", moment=moment)
    result = _pass(root, idle=False, now=moment)
    assert not (pad / "build" / "old.bin").exists()
    assert result.content and result.content[0].classes == (dr.CONTENT_CLASS_BUILD,)


def test_a_recent_entry_mtime_inside_a_shape_keeps_the_pad(root: Path) -> None:
    """A shape directory's own mtime is honoured without descending into it."""
    moment = time.time() + 60
    pad = _old_pad(root, "recent-shape", moment=moment)
    _age(
        pad / "build",
        moment - 60,
    )
    result = _pass(root, idle=False, now=moment)
    assert (pad / "build" / "old.bin").exists()
    assert result.content == []
    assert ("recent-shape", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


def test_an_unreadable_entry_inside_a_copy_aborts_the_whole_pad(root: Path) -> None:
    """R5-1: an unreadable file in ONE candidate must not spare its sibling.

    ``build/`` sorts before ``copy/``, so the shape removal is planned first;
    the copy proof then hits a file it cannot read. Keeping only that candidate
    left ``build/`` scheduled and the real run deleted it (QA measured 8,192
    bytes gone). "Could not look" is keep, for the PAD.
    """
    moment = time.time() + 60
    source = _published_source(root)
    pad = _kept_pad(root, "halfread")
    _age(root / "sessions" / "halfread" / "transcript.jsonl", moment - 60 * HOUR)
    shape = pad / "build"
    shape.mkdir()
    _stale_file(shape / "old.bin")
    copy = _copy_tree(source, pad / "copy")
    unreadable = copy / "payload"
    os.chmod(unreadable, 0o000)
    for path in [shape, *shape.glob("*"), *pad.rglob("*")]:
        _age(path, moment - 72 * 3600)
    _age(pad, moment - 72 * 3600)
    try:
        dry = _pass(root, idle=False, now=moment, dry_run=True, policy=_copy_provider(source))
        assert dry.content == []
        assert any("could not be looked at completely" in reason for _, reason in dry.content_kept)
        result = _pass(root, idle=False, now=moment, policy=_copy_provider(source))
        assert (shape / "old.bin").exists()
        assert result.content == []
        assert any(
            "could not be looked at completely" in reason for _, reason in result.content_kept
        )
    finally:
        os.chmod(unreadable, 0o644)


def test_the_report_and_the_planner_agree_when_only_the_pad_root_is_recent(
    root: Path,
) -> None:
    """R5-2: the workspace root's own mtime keeps the pad on BOTH surfaces."""
    moment = time.time() + 60
    source = _published_source(root)
    pad = _kept_pad(root, "rootonly")
    _age(root / "sessions" / "rootonly" / "transcript.jsonl", moment - 60 * HOUR)
    copy = _copy_tree(source, pad / "copy")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    # ONLY the pad root is recent: a rename in place updates it without touching
    # any child's own mtime.
    _age(pad, moment - 60)

    # ``idle=False``: this store's freshness IS the pad root, and the fixture
    # normalisation would backdate exactly the thing under test.
    report = _report(root / "sessions", idle=False, references=(os.fspath(source),), now=moment)
    row = next(row for row in report.candidates if row.session == "rootonly")
    assert not row.would_reclaim
    assert row.reason == dr.CONTENT_PAD_RECENT_REASON
    assert copy.exists()
    result = _pass(root, idle=False, now=moment, policy=_copy_provider(source))
    assert result.content == []
    assert ("rootonly", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


def _shape_fresh_copy_pad(
    root: Path, name: str, *, moment: float, fresh: bool
) -> tuple[Path, Path]:
    """A pad with a PROVABLE old copy candidate and a shape directory.

    ``fresh`` puts a one-minute-old file at ``build/nested/edit.txt`` and ages
    every enclosing directory, so only that file can make the pad recent — the
    reviewers' repro, and the case the report's outer walk used to skip.
    """
    source = _published_source(root)
    pad = _kept_pad(root, name)
    _age(root / "sessions" / name / "transcript.jsonl", moment - 60 * HOUR)
    _copy_tree(source, pad / "copy")
    nested = pad / "build" / "nested"
    nested.mkdir(parents=True)
    edit = nested / "edit.txt"
    edit.write_text("hand edit\n")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    _age(pad, moment - 72 * HOUR)
    if fresh:
        _age(edit, moment - 60)
    return source, pad


def test_the_report_keeps_a_pad_whose_only_recent_entry_is_inside_a_shape(
    root: Path,
) -> None:
    """Round 7: the two surfaces cannot disagree about a shape interior.

    The report's outer walk skips refused-segment subtrees, which is exactly
    where the planner looks hardest. Both now take ONE pad-wide verdict from the
    planner's own strict scan.
    """
    moment = time.time() + 60
    source, pad = _shape_fresh_copy_pad(root, "shapefresh", moment=moment, fresh=True)

    report = _report(root / "sessions", idle=False, references=(os.fspath(source),), now=moment)
    row = next(row for row in report.candidates if row.session == "shapefresh")
    assert not row.would_reclaim
    assert row.reason == dr.CONTENT_PAD_RECENT_REASON
    assert report.reclaimable_bytes == 0
    dry = _pass(root, idle=False, now=moment, dry_run=True, policy=_copy_provider(source))
    assert dry.content == []
    assert ("shapefresh", dr.CONTENT_PAD_RECENT_REASON) in dry.content_kept
    assert (pad / "build" / "nested" / "edit.txt").exists()


def test_the_report_still_reclaims_the_same_pad_when_nothing_is_recent(
    root: Path,
) -> None:
    """The control: the pad-wide verdict must not disarm the report."""
    moment = time.time() + 60
    source, pad = _shape_fresh_copy_pad(root, "shapecold", moment=moment, fresh=False)

    report = _report(root / "sessions", idle=False, references=(os.fspath(source),), now=moment)
    row = next(row for row in report.candidates if row.session == "shapecold")
    assert row.would_reclaim
    assert report.reclaimable_bytes > 0
    dry = _pass(root, idle=False, now=moment, dry_run=True, policy=_copy_provider(source))
    assert dry.content, "the idle pad is still planned"
    assert not any(name == "shapecold" for name, _ in dry.content_kept)


# --------------------------------------------------------------------------
# The RECORD pass honours the pad recency floor (transcript-idle != pad-idle)
# --------------------------------------------------------------------------
#
# Live evidence: a session was removed WHOLE with its transcript 50.6 h idle while
# pad files (a headless run's sqlite library, a status file, a pid file) had been
# edited 5.4-8.7 h earlier. The floor only covered the content layer.


def _record_pad(
    root: Path, name: str, *, nested: str = "notes.txt", idle: bool = True
) -> tuple[Path, Path]:
    """A delegated session, 60 h idle by its transcript, with a pad file at ``nested``.

    With ``idle`` (the default) every pad entry under ``root`` is aged to the idle
    stamp through the explicit :func:`_idle_pads`; callers then freshen exactly
    the thing the test is about. A test that builds SEVERAL pads passes
    ``idle=False`` and calls ``_idle_pads`` once after the last: idling again
    would also reset a file an earlier pad had just been freshened with.
    Returns ``(session_dir, file)``.
    """
    directory = _mk(root, name, age_h=60)
    target = directory / "scratchpad" / nested
    target.parent.mkdir(parents=True)
    target.write_text("work\n")
    if idle:
        _idle_pads(root)
    return directory, target


def _logged(root: Path) -> list[str]:
    log = root / "sessions" / CLEANUP_LOG_NAME
    return log.read_text().splitlines() if log.exists() else []


def test_a_pad_file_touched_an_hour_ago_keeps_the_whole_session(root: Path) -> None:
    directory, target = _record_pad(root, "livepad")
    _age(target, NOW - HOUR)

    dry = _pass(root, idle=False, dry_run=True)
    assert dry.removed == [] and dry.chosen == []
    assert _kept(dry)["livepad"] == dr.CONTENT_PAD_RECENT_REASON
    result = _pass(root, idle=False)
    assert result.removed == [] and result.errors == 0
    assert _kept(result)["livepad"] == dr.CONTENT_PAD_RECENT_REASON
    assert directory.exists() and target.exists()
    assert _logged(root) == [], "a kept session leaves no log row"


def test_a_fresh_file_two_levels_deep_keeps_the_whole_session(root: Path) -> None:
    directory, target = _record_pad(root, "deepfile", nested="first-paint/config/library.sqlite3")
    _age(target, NOW - 5.4 * HOUR)  # the live evidence: 5.4 h, directories older

    result = _pass(root, idle=False)
    assert result.removed == []
    assert _kept(result)["deepfile"] == dr.CONTENT_PAD_RECENT_REASON
    assert directory.exists() and target.exists()
    assert _logged(root) == []


def test_a_fresh_file_inside_a_shape_directory_keeps_the_whole_session(root: Path) -> None:
    """The content layer's shape arm is not the only way a ``build/`` dies: the
    record removal takes it with everything else, so the scan must look in it."""
    directory, target = _record_pad(root, "shapefile", nested="build/nested/edit.txt")
    _age(target, NOW - 60)

    result = _pass(root, idle=False)
    assert result.removed == []
    assert _kept(result)["shapefile"] == dr.CONTENT_PAD_RECENT_REASON
    assert target.exists() and _logged(root) == []


def test_an_unreadable_pad_subtree_keeps_the_session_and_counts_the_error(root: Path) -> None:
    """Mode 0400: the directory LISTS but its entries cannot be statted.

    That is the case the pad floor owns. A 0000 directory is caught EARLIER by
    the existing git-hazard guard (see the next test), which would hide whether
    the new code ran at all.
    """
    directory, target = _record_pad(root, "blindpad", nested="secret/draft.txt")
    locked = target.parent
    os.chmod(locked, 0o400)
    record_only = _provider(
        CleanupPolicy(
            delegated_enabled=True, delegated_max_age_hours=48, delegated_scratchpad_enabled=False
        )
    )
    try:
        dry = _pass(root, idle=False, dry_run=True)
        both_layers = _pass(root, idle=False)
        alone = _pass(root, idle=False, policy=record_only)
    finally:
        os.chmod(locked, 0o700)
    assert dry.removed == [] and both_layers.removed == [] and alone.removed == []
    reason = _kept(alone)["blindpad"]
    assert "could not be looked at completely" in reason and "draft.txt" in reason
    # With the content layer OFF the record layer's count is the only one: could
    # not look is counted, never silent. With it ON, the content layer reaches
    # the same kept pad and aborts on the same subtree, so ONE unreadable pad
    # counts twice - existing behaviour of that layer, not changed here; the
    # session is kept and both counts are about the same condition.
    assert alone.errors == 1
    assert both_layers.errors == 2
    assert directory.exists() and target.exists() and _logged(root) == []


def test_a_wholly_unreadable_pad_subtree_is_kept_by_whichever_guard_sees_it_first(
    root: Path,
) -> None:
    """Mode 0000 is refused by the older hazard guard before the floor runs; the
    contract is only that the session is KEPT and its files survive."""
    directory, target = _record_pad(root, "lockedpad", nested="secret/draft.txt")
    locked = target.parent
    os.chmod(locked, 0o000)
    try:
        result = _pass(root, idle=False)
    finally:
        os.chmod(locked, 0o700)
    assert result.removed == [] and "lockedpad" in _kept(result)
    assert directory.exists() and target.exists() and _logged(root) == []


def test_a_pad_too_large_to_prove_idle_keeps_the_session(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dr, "CONTENT_RECENCY_MAX_ENTRIES", 6)
    directory, _target = _record_pad(root, "hugepad")
    for index in range(20):
        (directory / "scratchpad" / f"part-{index:02d}.txt").write_text("")
    _idle_pads(root)

    result = _pass(root, idle=False)
    assert result.removed == []
    assert "too large to prove idle" in _kept(result)["hugepad"]
    assert directory.exists()


def test_an_all_old_pad_is_still_removed_with_one_log_row(root: Path) -> None:
    """The control: the floor is a guard, not a switch that disables the pass."""
    directory, _target = _record_pad(root, "coldpad", nested="a/b/old.txt")

    result = _pass(root, idle=False)
    assert [c.session for c in result.removed] == ["coldpad"]
    assert not directory.exists()
    assert len(_logged(root)) == 1


def test_the_pad_floor_is_inclusive_at_exactly_the_grace(root: Path) -> None:
    inside_dir, inside = _record_pad(root, "atgrace", idle=False)
    outside_dir, outside = _record_pad(root, "pastgrace", idle=False)
    _idle_pads(root)
    _age(inside, NOW - dr.CONTENT_PAD_GRACE_S)
    _age(outside, NOW - dr.CONTENT_PAD_GRACE_S - 60)

    result = _pass(root, idle=False)
    assert _kept(result)["atgrace"] == dr.CONTENT_PAD_RECENT_REASON
    assert [c.session for c in result.removed] == ["pastgrace"]
    assert inside_dir.exists() and not outside_dir.exists()


def test_a_write_after_the_preview_still_keeps_the_session(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-asked at removal time, like the pin: the sizing walk and the decision
    are a gap another process can write into."""
    directory, target = _record_pad(root, "latewrite")
    real = dr.bounded_dir_bytes

    def write_then_size(path: Path, *args: Any, **kwargs: Any) -> int:
        _age(target, time.time())  # the write lands between decision and removal
        return real(path, *args, **kwargs)

    monkeypatch.setattr(dr, "bounded_dir_bytes", write_then_size)
    result = _pass(root, idle=False, now=time.time())
    assert result.removed == [] and result.chosen == []
    assert _kept(result)["latewrite"] == dr.CONTENT_PAD_RECENT_REASON
    assert directory.exists() and target.exists() and _logged(root) == []


def test_the_other_guards_still_name_themselves_before_the_pad_floor(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh pad does not rewrite the reason of a guard that already matched."""
    live, live_file = _record_pad(root, "livefresh", idle=False)
    (live / ".session.pid").write_text(str(os.getpid()))
    _rostered, rostered_file = _record_pad(root, "rostered", idle=False)
    _mk(root, "parent-rostered", None, age_h=1, roster=["rostered"])
    _pinned, pinned_file = _record_pad(root, "pinnedfresh", idle=False)
    monkeypatch.setattr(dr, "pinned_session_ids", lambda _config: frozenset({"pinnedfresh"}))
    _bare, bare_file = _record_pad(root, "barefresh", idle=False)
    # Idle ONCE, then freshen every pad: each guard must win with a genuinely
    # fresh pad behind it, or "the guard names itself first" would pass vacuously.
    _idle_pads(root)
    for fresh_file in (live_file, rostered_file, pinned_file, bare_file):
        _age(fresh_file, NOW - HOUR)

    result = _pass(root, idle=False)
    kept = _kept(result)
    assert kept["livefresh"] == "claimed by a live process"
    assert kept["rostered"] == "parent session still active"
    assert kept["pinnedfresh"] == dr.PINNED_REASON
    assert kept["barefresh"] == dr.CONTENT_PAD_RECENT_REASON  # nothing earlier matched
    assert result.removed == []


def _guard_project(root: Path, directory: Path) -> None:
    _project(root, "open-p", "active", [directory.name])


def _guard_hold(root: Path, directory: Path) -> None:
    from local_operator.session.cleanup import set_hold

    assert set_hold(
        root / "sessions", directory.name, reason="evidence", by="operator", kind="evidence"
    )


def _guard_git_hazard(root: Path, directory: Path) -> None:
    # An unborn, dirty repo in the pad: kept by the older hazard guard. It is
    # created BEFORE the fixture ages the pad, so only the guard under test and
    # the pad's own freshness (set after) differ between sessions.
    repo = directory / "scratchpad" / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "f").write_text("x")


@pytest.mark.parametrize(
    ("guard", "reason"),
    [
        (_guard_project, "linked to an open project"),
        (_guard_hold, "held by the operator"),
        (_guard_git_hazard, "scratchpad git repo has uncommitted/unpushed work"),
    ],
    ids=["project", "hold", "git-hazard"],
)
def test_project_hold_and_git_hazard_name_themselves_before_the_pad_floor(
    root: Path, guard: Any, reason: str
) -> None:
    """M2: the same ordering contract as the claim/roster/pin test, for the rest.

    Each session has a genuinely FRESH pad (touched an hour ago) AND a guard that
    matches earlier in ``_evaluate``; the reason must be the guard's own. A
    control session with only the fresh pad proves the pad reason would
    otherwise have fired, so the assertion cannot pass vacuously.
    """
    guarded, guarded_file = _record_pad(root, "guarded", idle=False)
    guard(root, guarded)
    _bare, bare_file = _record_pad(root, "barepad", idle=False)
    _idle_pads(root)
    _age(guarded_file, NOW - HOUR)
    _age(bare_file, NOW - HOUR)

    result = _pass(root, idle=False)
    kept = _kept(result)
    assert kept["guarded"] == reason
    assert kept["barepad"] == dr.CONTENT_PAD_RECENT_REASON
    assert result.removed == []


def test_a_pad_probe_that_raises_keeps_that_session_and_the_pass_carries_on(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: the ``scratchpad`` existence probe sits INSIDE the guarded region.

    ``Path.is_symlink``/``is_dir`` re-raise anything but ENOENT-class errors, so
    a pad that goes unreadable between the scan and the decision (a race, a
    permission flip) used to raise out of ``run_delegated_pass`` and skip the
    progress write for every OTHER session the pass had already removed. The
    contract: that one session is kept as "could not be looked at completely",
    the error is counted, the remaining candidates are still processed, and the
    progress record is still written.
    """
    boom, boom_file = _record_pad(root, "boom", idle=False)
    _record_pad(root, "cold-a", idle=False)
    _record_pad(root, "cold-b", idle=False)
    _idle_pads(root)
    real = Path.is_symlink

    def flaky(self: Path) -> bool:
        if self.name == dr.PAD_DIRNAME and self.parent.name == "boom":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, "is_symlink", flaky)
    # Both layers on, as in production: the CONTENT layer reaches the same pad
    # and has its own probe, which is not what this test is about.
    record_only = _provider(
        CleanupPolicy(
            delegated_enabled=True, delegated_max_age_hours=48, delegated_scratchpad_enabled=False
        )
    )
    result = _pass(root, idle=False, policy=record_only)

    assert "could not be looked at completely" in _kept(result)["boom"]
    assert "Permission denied" in _kept(result)["boom"]
    assert result.errors == 1, "could not look is counted, never silent"
    assert {c.session for c in result.removed} == {"cold-a", "cold-b"}
    assert boom.exists() and boom_file.exists()
    state = json.loads((root / "sessions" / dr.STATE_NAME).read_text())
    assert state["removed_total"] == 2, "the progress write still happened"


def test_an_unstattable_file_inside_a_shape_keeps_the_whole_pad(root: Path) -> None:
    """R4-3: the recency signal must never be silently blind.

    A directory that can be LISTED but not SEARCHED (mode 0400) has scandir
    succeed while ``entry.stat()`` fails with EACCES — the real shape of any
    entry that disappears between listing and stat, without needing a race. The
    non-strict walk skipped it, called the shape idle, and the real run deleted
    the fresh file with ``errors=0``.
    """
    moment = time.time() + 60
    pad = _kept_pad(root, "blindstat")
    _age(root / "sessions" / "blindstat" / "transcript.jsonl", moment - 60 * HOUR)
    locked = pad / "build" / "locked"
    locked.mkdir(parents=True)
    fresh = locked / "notes.txt"
    fresh.write_text("work\n")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    _age(pad, moment - 72 * HOUR)
    os.chmod(locked, 0o400)
    try:
        dry = _pass(root, idle=False, now=moment, dry_run=True)
        assert dry.content == []
        reason = dict(dry.content_kept)["blindstat"]
        assert "could not be looked at completely" in reason
        assert "notes.txt" in reason
        result = _pass(root, idle=False, now=moment)
    finally:
        # Permissions restored BEFORE the existence checks: ``Path.exists()``
        # raises rather than answering under a non-searchable parent.
        os.chmod(locked, 0o700)
    assert fresh.exists()
    assert result.content == []


def test_an_unreadable_subtree_inside_a_shape_keeps_the_whole_pad(root: Path) -> None:
    """R4-3, the scandir half: an unreadable subtree is keep, not "no changes"."""
    moment = time.time() + 60
    pad = _kept_pad(root, "blindsub")
    _age(root / "sessions" / "blindsub" / "transcript.jsonl", moment - 60 * HOUR)
    secret = pad / "build" / "secret"
    secret.mkdir(parents=True)
    (secret / "draft.txt").write_text("work\n")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    _age(pad, moment - 72 * HOUR)
    os.chmod(secret, 0o000)
    try:
        dry = _pass(root, idle=False, now=moment, dry_run=True)
        assert dry.content == []
        reason = dict(dry.content_kept)["blindsub"]
        assert "could not be looked at completely" in reason
        assert "secret" in reason
        result = _pass(root, idle=False, now=moment)
    finally:
        os.chmod(secret, 0o700)
    assert (secret / "draft.txt").exists()
    assert result.content == []


def test_a_fresh_file_past_the_byte_cap_inside_a_shape_keeps_the_pad(root: Path) -> None:
    """R5-3a: the recency look is wider than the 2,000-entry SIZING cap.

    QA's repro: a shape directory with 2,500 entries, the fresh one beyond the
    sizing bound, deleted with no warning anywhere.
    """
    moment = time.time() + 60
    pad = _kept_pad(root, "deepshape")
    _age(root / "sessions" / "deepshape" / "transcript.jsonl", moment - 60 * HOUR)
    shape = pad / "build"
    shape.mkdir()
    for index in range(2_500):
        (shape / f"chunk-{index:05d}.txt").write_text("")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    _age(pad, moment - 72 * HOUR)
    # THE FRESH ENTRY MUST BE BEYOND THE 2,000-ENTRY CAP IN THE ORDER THE WALK
    # ACTUALLY SEES. Directory order is not sorted, so a named "last" file can
    # land inside the first 2,000 and make the repro pass by luck: take the
    # LAST entry of a live scandir instead — with 2,500 entries it cannot be
    # among the first 2,000 whatever the order is.
    with os.scandir(shape) as entries:
        beyond_cap = Path(entries.__iter__().__next__().path)
        for entry in entries:
            beyond_cap = Path(entry.path)
    assert len(list(shape.iterdir())) == 2_500
    _age(beyond_cap, moment - 60)

    dry = _pass(root, idle=False, now=moment, dry_run=True)
    assert dry.content == []
    assert ("deepshape", dr.CONTENT_PAD_RECENT_REASON) in dry.content_kept


def test_a_shape_directory_too_large_to_prove_idle_keeps_the_pad(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5-3b: past the recency bound the pass fails CLOSED, and says why."""
    # ``raising=False`` keeps this test meaningful on a head that predates the
    # constant: there it is simply unused, which is the defect under test.
    monkeypatch.setattr(dr, "CONTENT_RECENCY_MAX_ENTRIES", 8, raising=False)
    moment = time.time() + 60
    pad = _kept_pad(root, "hugeshape")
    _age(root / "sessions" / "hugeshape" / "transcript.jsonl", moment - 60 * HOUR)
    shape = pad / "build"
    shape.mkdir()
    for index in range(40):
        (shape / f"part-{index:02d}.txt").write_text("")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    _age(pad, moment - 72 * HOUR)

    dry = _pass(root, idle=False, now=moment, dry_run=True)
    assert dry.content == []
    reasons = dict(dry.content_kept)
    assert "too large to prove idle" in reasons["hugeshape"]
    assert str(dr.CONTENT_RECENCY_MAX_ENTRIES) in reasons["hugeshape"]
    result = _pass(root, idle=False, now=moment)
    assert (shape / "part-00.txt").exists()
    assert "too large to prove idle" in dict(result.content_kept)["hugeshape"]


def test_a_small_idle_shape_still_reclaims_with_the_same_byte_figure(root: Path) -> None:
    """R5-3c: the guard is not a disable switch, and the figure is unchanged."""
    moment = time.time() + 60
    pad = _kept_pad(root, "smallshape")
    _age(root / "sessions" / "smallshape" / "transcript.jsonl", moment - 60 * HOUR)
    shape = pad / "build"
    shape.mkdir()
    for index in range(10):
        (shape / f"part-{index}.txt").write_bytes(b"x" * 1024)
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, moment - 72 * HOUR)
    _age(pad, moment - 72 * HOUR)

    result = _pass(root, idle=False, now=moment)
    assert not shape.exists()
    assert [(row.session, row.bytes, row.entries) for row in result.content] == [
        ("smallshape", 10 * 1024, 10)
    ]


def test_a_fresh_file_nested_inside_a_shape_keeps_the_whole_pad(root: Path) -> None:
    """QA round 3's repro: the thing that was edited is INSIDE the shape.

    ``build/`` is taken whole on NAME. Every DIRECTORY here is older than the
    grace, so only the file's own mtime can save it — which means the sizing walk
    the removal already pays for must report it. Without that fold the dry run
    plans ``build/`` and a real run deletes a file written 60 s ago.
    """
    moment = time.time() + 60
    pad = _old_pad(root, "shape-nested", moment=moment)
    nested = pad / "build" / "nested"
    nested.mkdir(parents=True, exist_ok=True)
    written = nested / "edit.txt"
    written.write_text("someone was working here\n")
    _age(written, moment - 60)
    # Deliberately age every containing directory: a fresh DIRECTORY mtime would
    # keep the pad for the wrong reason and hide a broken fold of the file's own.
    for directory in (nested, pad / "build", pad):
        _age(directory, moment - 72 * HOUR)

    dry = _pass(root, idle=False, now=moment, dry_run=True)
    assert dry.content == []
    assert ("shape-nested", dr.CONTENT_PAD_RECENT_REASON) in dry.content_kept
    result = _pass(root, idle=False, now=moment)
    assert (pad / "build" / "nested" / "edit.txt").exists()
    assert result.content == []
    assert ("shape-nested", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


def test_exactly_at_the_grace_boundary_keeps_the_pad(root: Path) -> None:
    """The floor is inclusive: exactly 12 h is still inside the safe window."""
    moment = time.time() + 60
    pad = _old_pad(root, "boundary-pad", moment=moment)
    _age(
        pad / "build",
        moment - dr.CONTENT_PAD_GRACE_S,
    )
    result = _pass(root, idle=False, now=moment)
    assert (pad / "build" / "old.bin").exists()
    assert ("boundary-pad", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


def test_just_outside_the_grace_boundary_reclaims_the_pad(root: Path) -> None:
    moment = time.time() + 60
    pad = _old_pad(root, "outside-boundary", moment=moment)
    _age(
        pad / "build",
        moment - dr.CONTENT_PAD_GRACE_S - 1,
    )
    result = _pass(root, idle=False, now=moment)
    assert not (pad / "build" / "old.bin").exists()
    assert result.content


def test_a_recent_copy_is_kept_and_not_counted_as_reclaimed(root: Path) -> None:
    """The copy arm shares the floor and reports a keep, not a copy reclaim."""
    moment = time.time() + 60
    source, copy = _old_copy_pad(root, "recent-copy", moment=moment)
    _age(
        copy / "payload",
        moment - 60,
    )
    result = _pass(root, idle=False, now=moment, policy=_copy_provider(source))
    assert (copy / "payload").exists()
    assert result.content == []
    assert result.copy_candidates == 0
    assert result.copy_reclaimed_bytes == 0
    assert ("recent-copy", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


def test_an_old_copy_is_still_reclaimed(root: Path) -> None:
    moment = time.time() + 60
    source, copy = _old_copy_pad(root, "old-copy", moment=moment)
    result = _pass(root, idle=False, now=moment, policy=_copy_provider(source))
    assert not (copy / "payload").exists()
    assert result.content and result.content[0].classes == (dr.CONTENT_CLASS_COPY,)


def test_the_copy_report_does_not_advertise_a_recent_copy(root: Path) -> None:
    moment = time.time() + 60
    source, copy = _old_copy_pad(root, "recent-report", moment=moment)
    _age(
        copy / "payload",
        moment - 60,
    )
    report = _report(root / "sessions", idle=False, references=(os.fspath(source),), now=moment)
    row = next(row for row in report.candidates if row.session == "recent-report")
    assert not row.would_reclaim
    assert row.reason == dr.CONTENT_PAD_RECENT_REASON


def test_a_dry_run_reports_the_recent_keep_and_no_reclaim_rows(root: Path) -> None:
    """The dry-run result and --json's source result must not hide the keep."""
    moment = time.time() + 60
    pad = _old_pad(root, "recent-dry", moment=moment)
    _age(
        pad / "build",
        moment - 60,
    )
    result = _pass(root, idle=False, now=moment, dry_run=True)
    assert result.content == []
    assert ("recent-dry", dr.CONTENT_PAD_RECENT_REASON) in result.content_kept


# ---------------------------------------------------------------------------
# PR 2: Leaked-subagent bug fixes, 24h/6h retention & 14d parent safe-arm hygiene
# ---------------------------------------------------------------------------


def test_empty_scratchpad_with_fresh_mtime_does_not_hold_stale_subagent(root: Path) -> None:
    """Bug 1 regression: an empty scratchpad/ whose mtime is NOW must never hold a dead subagent."""
    directory = _mk(root, "emptypad", age_h=160)
    pad = directory / "scratchpad"
    pad.mkdir()
    # Stamp scratchpad/ mtime to NOW (simulating entry removal self-touch).
    _age(pad, NOW)

    keep_reason, unreadable = dr._record_pad_floor(directory, now=NOW)
    assert keep_reason is None and not unreadable

    result = _pass(root, idle=False, now=NOW)
    assert [c.session for c in result.removed] == ["emptypad"]
    assert not directory.exists()


def test_future_mtime_scratchpad_entry_does_not_pin_dead_subagent_forever(root: Path) -> None:
    """Bug 2 regression: synthetic >24h future st_mtime clamps to st_ctime_ns."""
    real_now = time.time()
    eval_now = real_now + 60 * HOUR  # 60h after file creation -> st_ctime is 60h old
    directory = root / "sessions" / "futurebug"
    directory.mkdir(parents=True)
    (directory / "origin.json").write_text(json.dumps({"origin": "subagent"}))
    transcript = directory / "transcript.jsonl"
    transcript.write_text('{"type":"message"}\n')
    _age(transcript, eval_now - 160 * HOUR)
    pad = directory / "scratchpad"
    pad.mkdir()
    note = pad / "notes.txt"
    note.write_text("synthetic qa fixture\n")
    # Stamp +688h ahead of eval_now (the measured e96d765c0b5a fixture bug).
    _age(note, eval_now + 688 * HOUR)
    _age(pad, eval_now - 160 * HOUR)

    keep_reason, unreadable = dr._record_pad_floor(directory, now=eval_now)
    assert keep_reason is None and not unreadable

    result = _pass(root, idle=False, now=eval_now)
    assert [c.session for c in result.removed] == ["futurebug"]
    assert not directory.exists()


def test_default_24h_policy_reaps_30h_subagent_and_keeps_12h_record(root: Path) -> None:
    """Default delegated retention threshold is 24h (down from 48h)."""
    _mk(root, "sub30h", age_h=30)
    _mk(root, "sub12h", age_h=12)

    result = _pass(root, policy=lambda: CleanupPolicy())
    assert result.hours == 24
    assert [c.session for c in result.removed] == ["sub30h"]
    assert not (root / "sessions" / "sub30h").exists()
    assert (root / "sessions" / "sub12h").is_dir()


def test_settled_unpaused_subagent_reclaims_only_safe_scratchpad_at_6h_keeping_transcript(
    root: Path,
) -> None:
    """At 6h only proven-safe shapes go; notes, JSONL and arbitrary work stay."""
    # Settled parent (child record has numeric settled_at and paused=False).
    parent = _mk(root, "parent", origin=None, age_h=8)
    sub = _mk(root, "settled8h", age_h=8)
    (parent / dr.ROSTER_NAME).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {
                        "session_dir": str(sub),
                        "settled_at": NOW - 8 * HOUR,
                        "paused": False,
                    }
                ],
            }
        )
    )
    pad = sub / "scratchpad"
    pad.mkdir()
    build = pad / "build"
    build.mkdir()
    (build / "out.o").write_bytes(b"object" * 100)
    artifact = pad / "dump.txt"
    artifact.write_text("intermediate output\n")
    subdir = pad / "work"
    subdir.mkdir()
    (subdir / "data.txt").write_text("user data\n")
    series = pad / "asvc-watch" / "02xx-series.jsonl"
    series.parent.mkdir()
    series.write_text('{"night":"2026-12-18"}\n')
    for p in sorted(pad.rglob("*"), reverse=True):
        _age(p, NOW - 8 * HOUR)
    _age(pad, NOW - 8 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    assert result.removed == [], "record must stay until 24h for hub peek/resume"
    assert sub.is_dir() and (sub / dr.TRANSCRIPT_FILENAME).is_file()
    assert pad.is_dir() and not build.exists(), "the recognized build shape is reclaimable"
    assert artifact.read_text() == "intermediate output\n"
    assert (subdir / "data.txt").read_text() == "user data\n"
    assert series.read_text() == '{"night":"2026-12-18"}\n'
    assert len(result.content) == 1
    row = result.content[0]
    assert row.session == "settled8h"
    assert row.policy == dr.DELEGATED_SCRATCHPAD_POLICY
    assert row.classes == (dr.CONTENT_CLASS_BUILD,)
    assert row.manifest and Path(row.manifest).is_file()
    log_rows = [
        json.loads(line)
        for line in (root / "sessions" / CLEANUP_LOG_NAME).read_text().splitlines()
        if line.strip()
    ]
    assert any(r["session"] == "settled8h" and r["phase"] == "planned" for r in log_rows)
    assert any(r["session"] == "settled8h" and r["phase"] == "completed" for r in log_rows)


def test_6h_settled_subagent_scratchpad_reclaim_respects_all_guards(root: Path) -> None:
    """Paused, in-flight, <6h, fresh-pad, git-hazard, and project-linked subagents keep pads."""
    parent = _mk(root, "parent", origin=None, age_h=2)

    paused_sub = _mk(root, "paused8h", age_h=8)
    inflight_sub = _mk(root, "inflight8h", age_h=8)
    young_sub = _mk(root, "young4h", age_h=4)
    fresh_pad_sub = _mk(root, "freshpad8h", age_h=8)
    dirty_sub = _mk(root, "dirty8h", age_h=8)
    proj_sub = _mk(root, "proj8h", age_h=8)

    (parent / dr.ROSTER_NAME).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {
                        "session_dir": str(paused_sub),
                        "settled_at": NOW - 8 * HOUR,
                        "paused": True,
                    },
                    {
                        "session_dir": str(inflight_sub),
                        "settled_at": None,
                        "paused": False,
                    },
                ],
            }
        )
    )
    _project(root, "openp", "active", ["proj8h"])

    for sub in (paused_sub, inflight_sub, young_sub, fresh_pad_sub, proj_sub):
        pad = sub / "scratchpad"
        pad.mkdir()
        f = pad / "keep.txt"
        f.write_text("keep\n")
        build = pad / "build"
        build.mkdir()
        output = build / "out.o"
        output.write_bytes(b"object")
        stamp = NOW - 3 * HOUR if sub is fresh_pad_sub else NOW - 8 * HOUR
        for path in (f, output, build):
            _age(path, stamp)
        _age(pad, stamp)

    dirty_pad = dirty_sub / "scratchpad"
    dirty_pad.mkdir()
    dirty_build = dirty_pad / "build"
    dirty_build.mkdir()
    (dirty_build / "out.o").write_bytes(b"object")
    repo = dirty_pad / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "wip.txt").write_text("unsaved\n")
    for p in sorted(dirty_pad.rglob("*"), reverse=True):
        _age(p, NOW - 8 * HOUR)
    _age(dirty_pad, NOW - 8 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    assert result.content == []
    for sub in (paused_sub, inflight_sub, young_sub, fresh_pad_sub, proj_sub):
        assert (sub / "scratchpad" / "keep.txt").is_file(), f"{sub.name} pad must stay"
        assert (
            sub / "scratchpad" / "build" / "out.o"
        ).is_file(), f"{sub.name} guard must veto an otherwise reclaimable shape"
    assert (dirty_sub / "scratchpad" / "repo" / "wip.txt").is_file()
    assert (dirty_build / "out.o").is_file(), "git hazard vetoes the whole settled pad"


def _seed_recent_parents(root: Path, count: int = 10) -> None:
    """Create ``count`` recent user sessions so older parents fall outside RECENT_KEEP."""
    for idx in range(count):
        _mk(root, f"recent{idx:02d}", origin=None, age_h=1 + idx * 0.1)


def test_inactive_parent_hygiene_preserves_arbitrary_content_at_any_age(root: Path) -> None:
    """Unprotected parents run only safe arms at >=14d; transcripts and notes stay."""
    _seed_recent_parents(root, 10)

    # 20d idle parent: build/ & stale log go, evidence/ & arbitrary notes stay.
    p20 = _mk(root, "parent20d", origin=None, age_h=20 * 24)
    pad20 = p20 / "scratchpad"
    (pad20 / "build").mkdir(parents=True)
    (pad20 / "build" / "out.o").write_bytes(b"x" * 1024)
    (pad20 / "evidence-cache").mkdir()
    (pad20 / "evidence-cache" / "bench.json").write_text("{}\n")
    _stale_file(pad20 / "old.log", age_h=20 * 24)
    (pad20 / "notes.md").write_text("user notes always stay\n")

    # 35d idle workstream: build/ goes, while arbitrary notes and artifacts stay.
    p35 = _mk(root, "parent35d", origin="agent-workstream", age_h=35 * 24)
    pad35 = p35 / "scratchpad"
    pad35.mkdir()
    (pad35 / "notes.md").write_text("user notes always stay\n")
    (pad35 / "artifacts").mkdir()
    (pad35 / "artifacts" / "frame.png").write_bytes(b"png")
    (pad35 / "build").mkdir()
    (pad35 / "build" / "out.o").write_bytes(b"object")

    # A dirty git repo keeps its own work; it does not authorize deleting notes.
    p35_dirty = _mk(root, "parent35d-dirty", origin=None, age_h=35 * 24)
    pad35_dirty = p35_dirty / "scratchpad"
    pad35_dirty.mkdir()
    (pad35_dirty / "notes.md").write_text("keep because dirty repo\n")
    dirty_repo = pad35_dirty / "repo"
    dirty_repo.mkdir()
    _git(dirty_repo, "init", "-q", "-b", "main")
    (dirty_repo / "dirty.txt").write_text("wip\n")

    # Age all pads past 12h grace.
    for pad in (pad20, pad35, pad35_dirty):
        for p in sorted(pad.rglob("*"), reverse=True):
            _age(p, NOW - 20 * 24 * HOUR)
        _age(pad, NOW - 20 * 24 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())

    # User conversations are NEVER deleted by delegated retention.
    assert p20.is_dir() and (p20 / dr.TRANSCRIPT_FILENAME).is_file()
    assert p35.is_dir() and (p35 / dr.TRANSCRIPT_FILENAME).is_file()
    assert p35_dirty.is_dir() and (p35_dirty / dr.TRANSCRIPT_FILENAME).is_file()

    # 20d parent: build & stale log gone, evidence & plain notes kept.
    assert not (pad20 / "build").exists()
    assert not (pad20 / "old.log").exists()
    assert (pad20 / "evidence-cache" / "bench.json").is_file()
    assert (pad20 / "notes.md").is_file()

    # Age never turns arbitrary user content into a build/cache shape.
    assert (pad35 / "notes.md").is_file()
    assert (pad35 / "artifacts" / "frame.png").is_file()
    assert not (pad35 / "build").exists()
    assert (pad35_dirty / "notes.md").is_file()
    assert (pad35_dirty / "repo" / "dirty.txt").is_file()

    by_session = {row.session: row for row in result.content}
    assert by_session["parent20d"].policy == dr.INACTIVE_PARENT_SCRATCHPAD_POLICY
    assert by_session["parent35d"].policy == dr.INACTIVE_PARENT_SCRATCHPAD_POLICY
    assert by_session["parent35d"].classes == (dr.CONTENT_CLASS_BUILD,)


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
        "mesh_move",
        "transcript_lock",
        "runtime_registry",
    ],
)
def test_60d_protected_parent_scratchpad_is_never_touched(root: Path, signal: str) -> None:
    """Set-and-forget: ANY must-retain signal vetoes parent safe-arm hygiene."""
    import fcntl

    _seed_recent_parents(root, 10)
    parent = _mk(root, "waker60d", origin=None, age_h=60 * 24)
    pad = parent / "scratchpad"
    (pad / "build").mkdir(parents=True)
    (pad / "build" / "out.o").write_bytes(b"x" * 1024)
    (pad / "notes.md").write_text("critical state for 60d wake\n")
    for p in sorted(pad.rglob("*"), reverse=True):
        _age(p, NOW - 60 * 24 * HOUR)
    _age(pad, NOW - 60 * 24 * HOUR)

    fds: list[int] = []
    sid = "waker60d"
    if signal == "wake_60d":
        (root / "wakes").mkdir(exist_ok=True)
        (root / "wakes" / f"{sid}.json").write_text(
            json.dumps(
                {
                    "session_id": sid,
                    "schedules": [
                        {"id": "cadence", "next_due_at": int((NOW + 60 * 24 * HOUR) * 1000)}
                    ],
                }
            )
        )
    elif signal == "wake_delivery":
        (root / "wakes" / "deliveries").mkdir(parents=True, exist_ok=True)
        (root / "wakes" / "deliveries" / f"{sid}.json").write_text(
            json.dumps({"schema_version": 1, "session_id": sid})
        )
    elif signal == "wake_trigger":
        (root / "wakes" / "triggers" / "pending").mkdir(parents=True, exist_ok=True)
        (root / "wakes" / "triggers" / "pending" / f"{sid}.json").write_text(
            json.dumps(
                {"schema_version": 1, "target": sid, "updated_at_ms": int((NOW - 3600) * 1000)}
            )
        )
    elif signal == "wake_spooled":
        (root / "wakes" / "spooled").mkdir(parents=True, exist_ok=True)
        (root / "wakes" / "spooled" / f"{sid}.json").write_text(
            json.dumps({"schema_version": 1, "session_id": sid})
        )
    elif signal == "relayed_ask_origin":
        from local_operator.asks import store as ask_store

        ask_store.append_event(
            root / "sessions" / "recent00",
            {
                "v": ask_store.EVENT_SCHEMA,
                "kind": ask_store.EVENT_RELAYED,
                "ask_id": "rel-60d",
                "at": int((NOW - 60) * 1000),
                "relay": {"session_id": sid, "ask_id": "orig-60d"},
            },
        )
    elif signal == "open_project":
        _project(root, "p60", "active", [sid])
    elif signal == "aida":
        (root / "aida").mkdir(exist_ok=True)
        (root / "aida" / "state.json").write_text(
            json.dumps({"schema_version": 1, "session_id": sid, "paused_at": int(NOW * 1000)})
        )
    elif signal == "librarian":
        (root / "librarian").mkdir(exist_ok=True)
        (root / "librarian" / "state.json").write_text(
            json.dumps({"schema_version": 1, "session_id": sid, "paused_at": int(NOW * 1000)})
        )
    elif signal == "team_bridge":
        from local_operator.team_bridge.store import OwnerReceipt, Store
        from local_operator.team_bridge.types import OwnerSnapshot

        Store(root).commit_enrollment(
            OwnerSnapshot(
                credential_id=1,
                account_id="acct-1",
                tenant_id="tenant-1",
                endpoint_id="ep-1",
                canonical_base_url="https://bridge.example.test",
                enrollment_generation=1,
            ),
            OwnerReceipt(consent_version="v1", consent_ref="ref-1"),
            cos_session_id=sid,
        )
    elif signal == "mesh_move":
        (root / "network" / "queue").mkdir(parents=True, exist_ok=True)
        (root / "network" / "queue" / f"move-{sid}.json").write_text(
            json.dumps({"session_id": sid, "phase": "paused"})
        )
    elif signal == "transcript_lock":
        fd = os.open(os.fspath(parent / ".transcript.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fds.append(fd)
    elif signal == "runtime_registry":
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SessionRecord

        run_dir = registry.ensure_run_dir(root)
        rec = SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=sid,
            conversation_name="Active",
            cwd=str(root),
            model_label="m",
            control_port=0,
            control_key="k",
            started_at=time.time(),
            heartbeat_at=time.time(),
        )
        (run_dir / f"{os.getpid()}.json").write_text(json.dumps(rec.to_json()))

    try:
        result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    finally:
        for fd in fds:
            os.close(fd)

    assert result.content == [], f"{signal} must veto parent scratchpad hygiene"
    assert (pad / "build" / "out.o").is_file()
    assert (pad / "notes.md").is_file()
    assert parent.is_dir()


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
        "mesh_move",
        "transcript_lock",
        "runtime_registry",
    ],
)
def test_every_must_retain_signal_blocks_delegated_deletion_and_6h_scratchpad_wipe(
    root: Path, signal: str
) -> None:
    """Every must-retain signal blocks BOTH 24h delegated reap AND 6h settled scratchpad wipe."""
    import fcntl

    old_sub = _mk(root, "sub40h", age_h=40)
    mid_sub = _mk(root, "sub10h", age_h=10)
    for sub in (old_sub, mid_sub):
        pad = sub / "scratchpad"
        pad.mkdir()
        f = pad / "state.txt"
        f.write_text("keep\n")
        _age(f, NOW - 10 * HOUR)
        _age(pad, NOW - 10 * HOUR)

    fds: list[int] = []
    # Apply the signal to BOTH old_sub (at risk of 24h deletion) and mid_sub (at risk of 6h wipe).
    # For single-slot signals (aida/librarian/team_bridge), test old_sub first then mid_sub.
    single_slot = signal in {"aida", "librarian", "team_bridge"}
    targets = [old_sub] if single_slot else [old_sub, mid_sub]

    def arm(target_dir: Path) -> None:
        sid = target_dir.name
        if signal == "wake_60d":
            (root / "wakes").mkdir(exist_ok=True)
            (root / "wakes" / f"{sid}.json").write_text(
                json.dumps(
                    {
                        "session_id": sid,
                        "schedules": [
                            {"id": "w60", "next_due_at": int((NOW + 60 * 24 * HOUR) * 1000)}
                        ],
                    }
                )
            )
        elif signal == "wake_delivery":
            (root / "wakes" / "deliveries").mkdir(parents=True, exist_ok=True)
            (root / "wakes" / "deliveries" / f"{sid}.json").write_text(
                json.dumps({"schema_version": 1, "session_id": sid})
            )
        elif signal == "wake_trigger":
            (root / "wakes" / "triggers" / "pending").mkdir(parents=True, exist_ok=True)
            (root / "wakes" / "triggers" / "pending" / f"{sid}.json").write_text(
                json.dumps(
                    {"schema_version": 1, "target": sid, "updated_at_ms": int((NOW - 3600) * 1000)}
                )
            )
        elif signal == "wake_spooled":
            (root / "wakes" / "spooled").mkdir(parents=True, exist_ok=True)
            (root / "wakes" / "spooled" / f"{sid}.json").write_text(
                json.dumps({"schema_version": 1, "session_id": sid})
            )
        elif signal == "relayed_ask_origin":
            from local_operator.asks import store as ask_store

            watcher = _mk(root, f"watcher-{sid}", origin=None, age_h=1)
            ask_store.append_event(
                watcher,
                {
                    "v": ask_store.EVENT_SCHEMA,
                    "kind": ask_store.EVENT_RELAYED,
                    "ask_id": f"rel-{sid}",
                    "at": int((NOW - 60) * 1000),
                    "relay": {"session_id": sid, "ask_id": f"orig-{sid}"},
                },
            )
        elif signal == "open_project":
            _project(root, f"p-{sid}", "active", [sid])
        elif signal == "aida":
            (root / "aida").mkdir(exist_ok=True)
            (root / "aida" / "state.json").write_text(
                json.dumps({"schema_version": 1, "session_id": sid, "paused_at": int(NOW * 1000)})
            )
        elif signal == "librarian":
            (root / "librarian").mkdir(exist_ok=True)
            (root / "librarian" / "state.json").write_text(
                json.dumps({"schema_version": 1, "session_id": sid, "paused_at": int(NOW * 1000)})
            )
        elif signal == "team_bridge":
            from local_operator.team_bridge.store import OwnerReceipt, Store
            from local_operator.team_bridge.types import OwnerSnapshot

            Store(root).commit_enrollment(
                OwnerSnapshot(
                    credential_id=1,
                    account_id="acct-1",
                    tenant_id="tenant-1",
                    endpoint_id="ep-1",
                    canonical_base_url="https://bridge.example.test",
                    enrollment_generation=1,
                ),
                OwnerReceipt(consent_version="v1", consent_ref="ref-1"),
                cos_session_id=sid,
            )
        elif signal == "mesh_move":
            (root / "network" / "queue").mkdir(parents=True, exist_ok=True)
            (root / "network" / "queue" / f"move-{sid}.json").write_text(
                json.dumps({"session_id": sid, "phase": "finishing"})
            )
        elif signal == "transcript_lock":
            fd = os.open(os.fspath(target_dir / ".transcript.lock"), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds.append(fd)
        elif signal == "runtime_registry":
            from local_operator.session.runtime import registry
            from local_operator.session.runtime.types import SessionRecord

            run_dir = registry.ensure_run_dir(root)
            rec = SessionRecord(
                pid=os.getpid(),
                kind="tui",
                session_id=sid,
                conversation_name="Active",
                cwd=str(root),
                model_label="m",
                control_port=0,
                control_key="k",
                started_at=time.time(),
                heartbeat_at=time.time(),
            )
            (run_dir / f"{sid}.json").write_text(json.dumps(rec.to_json()))

    for t in targets:
        arm(t)
    try:
        result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    finally:
        for fd in fds:
            os.close(fd)
        fds.clear()

    assert old_sub.is_dir(), f"{signal} must block 24h deletion of sub40h"
    assert (old_sub / "scratchpad" / "state.txt").is_file()
    if not single_slot:
        assert (mid_sub / "scratchpad" / "state.txt").is_file(), f"{signal} must block 6h wipe"
        assert [row for row in result.content if row.session in {"sub40h", "sub10h"}] == []
    else:
        # Also verify the single-slot signal protects mid_sub from 6h scratchpad wipe.
        mid2 = _mk(root, "sub10h_single", age_h=10)
        pad2 = mid2 / "scratchpad"
        pad2.mkdir()
        f2 = pad2 / "state.txt"
        f2.write_text("keep\n")
        _age(f2, NOW - 10 * HOUR)
        _age(pad2, NOW - 10 * HOUR)
        if signal == "team_bridge":
            from local_operator.team_bridge.store import Store

            store = Store(root)
            owner = store.active_owner_readonly()
            assert owner is not None
            store.update_designated_session(owner, mid2.name)
        else:
            arm(mid2)
        result2 = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy(), only=())
        assert (pad2 / "state.txt").is_file(), f"{signal} must block 6h wipe of single-slot target"
        assert [row for row in result2.content if row.session == mid2.name] == []


def test_6h_settled_subagent_never_rmtrees_linked_git_worktree(root: Path, tmp_path: Path) -> None:
    """M1: 6h settled reclaim routes linked worktrees through _plan_tree, never raw rmtree."""
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-q", "-b", "main")

    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    _git(main_repo, "init", "-q", "-b", "main")
    (main_repo / "README.md").write_text("root\n", encoding="utf-8")
    _git(main_repo, "add", "README.md")
    _git(main_repo, "commit", "-qm", "init")
    _git(main_repo, "remote", "add", "origin", str(bare))
    _git(main_repo, "push", "-qu", "origin", "main")

    sub = _mk(root, "settled-wt8h", age_h=8)
    pad = sub / "scratchpad"
    pad.mkdir()
    debris_dir = pad / "build"
    debris_dir.mkdir()
    debris = debris_dir / "out.o"
    debris.write_bytes(b"object\n")

    # 1. Clean pushed (unmerged) linked worktree: scratchpad_git_hazard is None,
    #    but _plan_tree must keep it cleanly rather than rmtree-ing it into a prunable state.
    wt_unmerged = pad / "wt-unmerged"
    _git(main_repo, "worktree", "add", "-q", "-b", "feat/unmerged", str(wt_unmerged))
    (wt_unmerged / "feature.txt").write_text("pushed feature\n", encoding="utf-8")
    _git(wt_unmerged, "add", "feature.txt")
    _git(wt_unmerged, "commit", "-qm", "feat work")
    _git(wt_unmerged, "push", "-qu", "origin", "feat/unmerged")

    # 2. Clean merged linked worktree nested under a subdir alongside build output:
    #    the output must be reclaimed, and the merged worktree must use ``git worktree remove``
    #    so main_repo has zero prunable entries and ``git checkout feat/merged`` succeeds!
    nested = pad / "nested"
    nested.mkdir()
    nested_build = nested / "build"
    nested_build.mkdir()
    nested_debris = nested_build / "out.o"
    nested_debris.write_bytes(b"1234" * 16)
    wt_merged = nested / "wt-merged"
    _git(main_repo, "worktree", "add", "-q", "-b", "feat/merged", str(wt_merged))
    (wt_merged / "merged.txt").write_text("merged feature\n", encoding="utf-8")
    _git(wt_merged, "add", "merged.txt")
    _git(wt_merged, "commit", "-qm", "merged work")
    _git(wt_merged, "push", "-qu", "origin", "feat/merged")
    _git(main_repo, "merge", "--ff-only", "-q", "feat/merged")
    _git(main_repo, "push", "-q", "origin", "main")

    for p in sorted(pad.rglob("*"), reverse=True):
        _age(p, NOW - 8 * HOUR)
    _age(pad, NOW - 8 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    assert result.removed == []
    assert not debris.exists(), "top-level build output should be reclaimed"
    assert not nested_debris.exists(), "sibling build output inside nested dir should go"
    assert wt_unmerged.is_dir(), "unmerged pushed linked worktree must stay intact (never rmtree'd)"
    assert not wt_merged.exists(), "merged linked worktree should go via git worktree remove"

    wt_list = subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "list", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT},
    ).stdout
    assert "prunable" not in wt_list, f"main repo left with prunable worktree:\n{wt_list}"
    # Main repo must be able to check out the branch whose merged worktree was removed.
    _git(main_repo, "checkout", "-q", "feat/merged")


def test_inactive_parent_preserves_notes_and_evidence_paths(
    root: Path,
) -> None:
    """Arbitrary notes and top-level/nested evidence survive inactive-parent hygiene."""
    _seed_recent_parents(root, 10)
    parent = _mk(root, "parent35d-ev", origin=None, age_h=35 * 24)
    pad = parent / "scratchpad"
    (pad / "evidence-cache").mkdir(parents=True)
    (pad / "evidence-cache" / "bench.json").write_text('{"ok": true}\n', encoding="utf-8")
    (pad / "docs" / "evidence").mkdir(parents=True)
    (pad / "docs" / "evidence" / "report.txt").write_text("keep evidence\n", encoding="utf-8")
    (pad / "docs" / "scratch.txt").write_text("keep sibling\n", encoding="utf-8")
    (pad / "notes.md").write_text("keep top-level\n", encoding="utf-8")
    for p in sorted(pad.rglob("*"), reverse=True):
        _age(p, NOW - 20 * 24 * HOUR)
    _age(pad, NOW - 20 * 24 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    assert (pad / "notes.md").is_file()
    assert (pad / "docs" / "scratch.txt").is_file()
    assert (pad / "evidence-cache" / "bench.json").is_file()
    assert (pad / "docs" / "evidence" / "report.txt").is_file()
    assert any(
        sid == "parent35d-ev" and "evidence-cache: evidence path" in reason
        for sid, reason in result.content_kept
    )


def test_scratchpads_only_reclaims_safe_shapes_monotonically_past_24h(root: Path) -> None:
    """--scratchpads-only keeps arbitrary files but reclaims safe shapes past 24h."""
    sub26 = _mk(root, "settled26h", age_h=26)
    pad26 = sub26 / "scratchpad"
    (pad26 / "build").mkdir(parents=True)
    (pad26 / "build" / "out.o").write_bytes(b"object")
    (pad26 / "artifact.txt").write_text("keep past 24h\n", encoding="utf-8")
    for p in sorted(pad26.rglob("*"), reverse=True):
        _age(p, NOW - 26 * HOUR)
    _age(pad26, NOW - 26 * HOUR)

    # Also verify the 6h floor (not 12h) still applies past 24h under --scratchpads-only.
    sub26_pad8 = _mk(root, "settled26h-pad8h", age_h=26)
    pad8 = sub26_pad8 / "scratchpad"
    (pad8 / "build").mkdir(parents=True)
    (pad8 / "build" / "out.o").write_bytes(b"object")
    (pad8 / "mid.txt").write_text("8h old user file\n", encoding="utf-8")
    for p in sorted(pad8.rglob("*"), reverse=True):
        _age(p, NOW - 8 * HOUR)
    _age(pad8, NOW - 8 * HOUR)

    # A 26h settled subagent with dirty git repo + build/ keeps the repo and reclaims build/.
    sub26_dirty = _mk(root, "settled26h-dirty", age_h=26)
    pad_dirty = sub26_dirty / "scratchpad"
    (pad_dirty / "build").mkdir(parents=True)
    (pad_dirty / "build" / "out.o").write_bytes(b"z" * 1024)
    dirty_repo = pad_dirty / "repo"
    dirty_repo.mkdir()
    _git(dirty_repo, "init", "-q", "-b", "main")
    (dirty_repo / "wip.txt").write_text("unsaved\n", encoding="utf-8")
    for p in sorted(pad_dirty.rglob("*"), reverse=True):
        _age(p, NOW - 26 * HOUR)
    _age(pad_dirty, NOW - 26 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy(), only=())
    assert result.removed == [], "--scratchpads-only must never delete session records"
    assert sub26.is_dir() and not (pad26 / "build").exists()
    assert (pad26 / "artifact.txt").is_file()
    assert sub26_pad8.is_dir() and not (pad8 / "build").exists()
    assert (pad8 / "mid.txt").is_file()
    assert (dirty_repo / "wip.txt").is_file()
    assert not (pad_dirty / "build").exists()
    by_session = {row.session: row for row in result.content}
    assert by_session["settled26h"].classes == (dr.CONTENT_CLASS_BUILD,)
    assert by_session["settled26h-pad8h"].classes == (dr.CONTENT_CLASS_BUILD,)
    assert by_session["settled26h-dirty"].classes == (dr.CONTENT_CLASS_BUILD,)


def test_inactive_parent_compressed_transcript_surfaces_title(root: Path) -> None:
    """m4: Compressed >14d inactive parent transcripts (.jsonl.gz) still surface their title."""
    import gzip

    _seed_recent_parents(root, 10)
    parent = root / "sessions" / "parent-gz-20d"
    parent.mkdir(parents=True)
    archive = parent / "transcript.jsonl.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "type": "message",
                    "payload": {
                        "role": "user",
                        "content": [{"type": "text", "text": "Quarterly Architecture Review"}],
                    },
                }
            )
            + "\n"
        )
    _age(archive, NOW - 20 * 24 * HOUR)
    pad = parent / "scratchpad"
    (pad / "build").mkdir(parents=True)
    (pad / "build" / "out.o").write_bytes(b"a" * 512)
    for p in sorted(pad.rglob("*"), reverse=True):
        _age(p, NOW - 20 * 24 * HOUR)
    _age(pad, NOW - 20 * 24 * HOUR)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())
    rows = [row for row in result.content if row.session == "parent-gz-20d"]
    assert len(rows) == 1
    assert rows[0].title == "Quarterly Architecture Review"
    assert not (pad / "build").exists()


def _settled_late_signal_pad(root: Path) -> tuple[Path, Path]:
    """One 8h settled subagent with two independent, recognized removal roots."""
    parent = _mk(root, "late-parent", origin=None, age_h=8)
    sub = _mk(root, "late-sub", age_h=8)
    (parent / dr.ROSTER_NAME).write_text(
        json.dumps(
            {
                "version": 1,
                "records": [
                    {
                        "session_dir": str(sub),
                        "settled_at": NOW - 8 * HOUR,
                        "paused": False,
                    }
                ],
            }
        )
    )
    pad = sub / "scratchpad"
    for name in ("build", "node_modules"):
        directory = pad / name
        directory.mkdir(parents=True)
        (directory / "out.o").write_bytes(b"object")
    for path in sorted(pad.rglob("*"), reverse=True):
        _age(path, NOW - 8 * HOUR)
    _age(pad, NOW - 8 * HOUR)
    return sub, pad


@pytest.mark.parametrize("when", ["after_planning", "before_second_removal"])
@pytest.mark.parametrize(
    ("signal", "expected"),
    [
        ("activity", "active since the scan"),
        ("wake", "armed wake"),
        ("project", "linked to an open project"),
        ("claim", "claimed by a live process"),
    ],
)
def test_protection_appearing_after_planning_fails_closed(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    signal: str,
    expected: str,
    when: str,
) -> None:
    """Real passes re-read activity/wake/project/claim before every removal root."""
    sub, pad = _settled_late_signal_pad(root)

    def arm() -> None:
        if signal == "activity":
            stamp = NOW + 60
            os.utime(sub / dr.TRANSCRIPT_FILENAME, (stamp, stamp))
        elif signal == "wake":
            (root / "wakes").mkdir(exist_ok=True)
            (root / "wakes" / f"{sub.name}.json").write_text(
                json.dumps({"schedules": [{"id": "late-wake"}]})
            )
        elif signal == "project":
            _project(root, "late-open-project", "active", [sub.name])
        elif signal == "claim":
            (sub / ".session.pid").write_text(str(os.getpid()))

    if when == "after_planning":
        real_plan = dr._plan_settled_subagent_pad

        def plan_then_arm(session_dir: Path, *, now: float) -> dr._PadPlan | None:
            plan = real_plan(session_dir, now=now)
            arm()
            return plan

        monkeypatch.setattr(dr, "_plan_settled_subagent_pad", plan_then_arm)
    else:
        real_remove = dr.remove_scratchpad_entry
        calls = 0

        def remove_then_arm(target: Path, *, config_dir: Path | None, sessions_dir: Path) -> bool:
            nonlocal calls
            calls += 1
            removed = real_remove(target, config_dir=config_dir, sessions_dir=sessions_dir)
            if calls == 1:
                # Arm after the first root has finished, so the NEXT iteration's
                # immediately-before-removal gate is the behavior under test.
                arm()
            return removed

        monkeypatch.setattr(dr, "remove_scratchpad_entry", remove_then_arm)

    result = _pass(root, idle=False, now=NOW, policy=lambda: CleanupPolicy())

    first = pad / "build"
    second = pad / "node_modules"
    if when == "after_planning":
        assert first.is_dir() and second.is_dir()
        assert result.content == []
    else:
        assert not first.exists(), "the first root was removed before the signal appeared"
        assert second.is_dir(), "the new signal must stop the next removal root"
    reasons = [reason for sid, reason in result.content_kept if sid == sub.name]
    assert any(expected in reason for reason in reasons), reasons
    # An evaluated protection signal is a REFUSAL, never a counted error.
    assert result.errors == 0


# --------------------------------------------------------------------------
# PR 5446 Wave-1 remediation. Every case below drives the REAL pass and the
# REAL remover over a synthetic ``tmp_path`` store with a fixed clock.
# --------------------------------------------------------------------------

SETTLED_AGE_H = 8
INACTIVE_AGE_H = 20 * 24


def _age_pad(pad: Path, stamp: float) -> None:
    """Backdate everything under ``pad`` (links by their OWN stat) and the pad root."""
    for path in sorted(pad.rglob("*"), reverse=True):
        os.utime(path, (stamp, stamp), follow_symlinks=False)
    os.utime(pad, (stamp, stamp), follow_symlinks=False)


def _two_root_pad(pad: Path) -> tuple[Path, Path]:
    """Two independent recognized removal roots: ``build/`` then ``node_modules/``."""
    roots: list[Path] = []
    for name in ("build", "node_modules"):
        directory = pad / name
        directory.mkdir(parents=True)
        (directory / "out.o").write_bytes(b"object")
        roots.append(directory)
    return roots[0], roots[1]


def _wrapper_session(root: Path, wrapper: str, name: str = "wrapped") -> tuple[Path, Path, float]:
    """A session whose pad the named planner wrapper owns: ``(session, pad, stamp)``.

    ``settled`` is an 8 h settled subagent (``_plan_settled_subagent_pad``);
    ``inactive`` is a 20 d idle parent session (``_plan_inactive_parent_pad``).
    """
    if wrapper == "settled":
        session = _mk(root, name, age_h=SETTLED_AGE_H)
        stamp = NOW - SETTLED_AGE_H * HOUR
    else:
        _seed_recent_parents(root, 10)
        session = _mk(root, name, origin=None, age_h=INACTIVE_AGE_H)
        stamp = NOW - INACTIVE_AGE_H * HOUR
    pad = session / "scratchpad"
    pad.mkdir()
    return session, pad, stamp


def _run_wrapper_pass(root: Path, now: float = NOW) -> dr.DelegatedResult:
    return _pass(root, idle=False, now=now, policy=lambda: CleanupPolicy())


def _seed_safe_controls(pad: Path) -> dict[str, Path]:
    """Special-free reclaimable shape + arbitrary user content (positive controls)."""
    build = pad / "build" / "deep"
    build.mkdir(parents=True)
    (build / "out.o").write_bytes(b"object")
    notes = pad / "notes.md"
    notes.write_text("user notes always stay\n")
    series = pad / "run.jsonl"
    series.write_text('{"night":"2026-12-18"}\n')
    return {"shape": pad / "build", "notes": notes, "series": series}


def _special_dirty_repo(pad: Path, root: Path) -> dict[str, Any]:
    """A dirty nested repository inside ``node_modules`` (the hazard scan skips it)."""
    repo = pad / "node_modules" / "pkg" / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    work = repo / "unique-work.txt"
    work.write_text("uncommitted work that exists nowhere else\n")
    return {"survive": [work, repo / ".git", repo, pad / "node_modules"], "kept": "repo"}


def _special_rescue_repo(pad: Path, root: Path) -> dict[str, Any]:
    """A clean merged nested clone with a unique local ref, so a bundle must be written."""
    holder = pad / "node_modules" / "pkg"
    holder.mkdir(parents=True)
    tree = _merged_tree(holder, "clone", root)
    _git(tree, "checkout", "-qb", "stray")
    (tree / "b.txt").write_text("b\n")
    _git(tree, "add", "b.txt")
    _git(tree, "commit", "-qm", "two")
    _git(tree, "checkout", "-q", "main")
    return {"survive": [], "gone": [tree], "bundle": True}


def _special_valid_bundle(pad: Path, root: Path) -> dict[str, Any]:
    """A real, verified rescue bundle under a shape directory."""
    source = root / "bundle-source"
    source.mkdir()
    _git(source, "init", "-q", "-b", "main")
    (source / "a.txt").write_text("a\n")
    _git(source, "add", "a.txt")
    _git(source, "commit", "-qm", "one")
    bundle = pad / "dist" / "reap-rescue-demo.bundle"
    bundle.parent.mkdir(parents=True)
    _git(source, "bundle", "create", os.fspath(bundle), "main")
    return {"survive": [bundle, bundle.parent], "bundle_bytes": bundle.read_bytes()}


def _special_symlink(pad: Path, root: Path) -> dict[str, Any]:
    """A symlink under a shape directory, pointing at a file OUTSIDE the session."""
    outside = root / "outside-target"
    outside.mkdir()
    target = outside / "precious.txt"
    target.write_text("only copy\n")
    link = pad / "dist" / "link"
    link.parent.mkdir(parents=True)
    try:
        os.symlink(os.fspath(target), os.fspath(link))
    except OSError as exc:  # pragma: no cover — a host without symlink rights
        pytest.skip(f"symlinks unavailable: {exc}")
    return {"survive": [target, link.parent], "link": link}


_SPECIALS = {
    "dirty-repo": _special_dirty_repo,
    "rescue-repo": _special_rescue_repo,
    "valid-bundle": _special_valid_bundle,
    "symlink": _special_symlink,
}


@pytest.mark.parametrize("special", sorted(_SPECIALS))
@pytest.mark.parametrize("wrapper", ["settled", "inactive"])
def test_a_nested_special_inside_a_shape_is_never_swallowed_by_whole_shape_removal(
    root: Path, wrapper: str, special: str
) -> None:
    """BLOCKER: a repo, rescue bundle or link under ``node_modules``/``dist`` survives.

    The shape arm takes a directory whole on NAME. Without the nested-special
    walk, ``node_modules/pkg/repo`` (a dirty repository, never judged by
    ``_plan_tree``), a verified rescue bundle and a symlink were all removed with
    their parent. Both planner wrappers must keep them, while a special-free
    sibling shape is still reclaimed and arbitrary notes/JSONL are untouched.
    """
    session, pad, stamp = _wrapper_session(root, wrapper)
    controls = _seed_safe_controls(pad)
    spec = _SPECIALS[special](pad, root)
    _age_pad(pad, stamp)

    result = _run_wrapper_pass(root)

    assert result.errors == 0, result.content_kept
    for path in spec["survive"]:
        assert os.path.lexists(path), f"{path} must survive whole-shape removal"
    if special == "dirty-repo":
        assert (spec["survive"][0]).read_text() == "uncommitted work that exists nowhere else\n"
        assert any(
            os.path.join("node_modules", "pkg", "repo") in reason
            for sid, reason in result.content_kept
        ), "the dirty repo is judged and refused by _plan_tree, observably"
    if special == "rescue-repo":
        (tree,) = spec["gone"]
        assert not tree.exists(), "the merged-clean nested clone goes through the repo path"
        (bundle,) = sorted(pad.glob("reap-rescue-*.bundle"))
        heads = _git_stdout("bundle", "list-heads", os.fspath(bundle))
        assert "refs/heads/stray" in heads, "the unique ref was rescued first"
        (row,) = [r for r in result.content if r.session == session.name]
        assert row.rescue_bundle == os.fspath(bundle)
    if special == "valid-bundle":
        bundle = spec["survive"][0]
        assert bundle.read_bytes() == spec["bundle_bytes"], "the bundle is byte-for-byte intact"
    if special == "symlink":
        assert os.path.islink(spec["link"]) and (root / "outside-target" / "precious.txt").is_file()
    # Positive controls on the SAME pad: safe-arm reclamation is not lost.
    assert not controls["shape"].exists(), "a special-free shape is still reclaimed"
    assert controls["notes"].read_text() == "user notes always stay\n"
    assert controls["series"].read_text() == '{"night":"2026-12-18"}\n'
    assert (session / dr.TRANSCRIPT_FILENAME).is_file()


@pytest.mark.parametrize("wrapper", ["settled", "inactive"])
def test_nested_worktrees_under_a_shape_are_kept_or_removed_by_git_not_rmtree(
    root: Path, tmp_path: Path, wrapper: str
) -> None:
    """A merged linked worktree under a shape goes via ``git worktree remove``; unmerged stays."""
    bare = tmp_path / "wt-origin.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-q", "-b", "main")
    main_repo = tmp_path / "wt-main"
    main_repo.mkdir()
    _git(main_repo, "init", "-q", "-b", "main")
    (main_repo / "README.md").write_text("root\n", encoding="utf-8")
    _git(main_repo, "add", "README.md")
    _git(main_repo, "commit", "-qm", "init")
    _git(main_repo, "remote", "add", "origin", str(bare))
    _git(main_repo, "push", "-qu", "origin", "main")

    session, pad, stamp = _wrapper_session(root, wrapper)
    controls = _seed_safe_controls(pad)
    holder = pad / "node_modules" / "ws"
    holder.mkdir(parents=True)
    wt_unmerged = holder / "wt-unmerged"
    _git(main_repo, "worktree", "add", "-q", "-b", "feat/unmerged", str(wt_unmerged))
    (wt_unmerged / "feature.txt").write_text("pushed feature\n", encoding="utf-8")
    _git(wt_unmerged, "add", "feature.txt")
    _git(wt_unmerged, "commit", "-qm", "feat work")
    _git(wt_unmerged, "push", "-qu", "origin", "feat/unmerged")
    wt_merged = holder / "wt-merged"
    _git(main_repo, "worktree", "add", "-q", "-b", "feat/merged", str(wt_merged))
    (wt_merged / "merged.txt").write_text("merged feature\n", encoding="utf-8")
    _git(wt_merged, "add", "merged.txt")
    _git(wt_merged, "commit", "-qm", "merged work")
    _git(wt_merged, "push", "-qu", "origin", "feat/merged")
    _git(main_repo, "merge", "--ff-only", "-q", "feat/merged")
    _git(main_repo, "push", "-q", "origin", "main")
    _age_pad(pad, stamp)

    result = _run_wrapper_pass(root)

    assert result.errors == 0, result.content_kept
    assert wt_unmerged.is_dir() and (wt_unmerged / "feature.txt").is_file()
    assert not wt_merged.exists(), "the merged linked worktree is removed by git, not rmtree"
    listed = _git_stdout("-C", os.fspath(main_repo), "worktree", "list", "--porcelain")
    assert "prunable" not in listed, listed
    assert "wt-merged" not in listed and "wt-unmerged" in listed
    assert not controls["shape"].exists()
    assert controls["notes"].is_file() and controls["series"].is_file()
    assert any(row.method == "worktree-remove" for row in result.content)


def test_a_top_level_dirty_repo_still_vetoes_the_whole_settled_pad(root: Path) -> None:
    """Control: the whole-pad git-hazard veto is intact beside the nested-special walk."""
    session, pad, stamp = _wrapper_session(root, "settled")
    controls = _seed_safe_controls(pad)
    repo = pad / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "wip.txt").write_text("unsaved\n")
    _age_pad(pad, stamp)

    result = _run_wrapper_pass(root)

    assert (repo / "wip.txt").is_file()
    assert controls["shape"].is_dir(), "a dirty repo keeps the whole settled pad"
    assert result.content == []


# ---- whole-pad 6 h recency floor (depth-independent, strict) ---------------


def _deep_file(pad: Path, *, levels: int = dr.CONTENT_MAX_DEPTH + 2) -> Path:
    """An arbitrary JSONL nested BELOW the planner's depth cutoff, old directories above it."""
    deep = pad.joinpath(*[f"d{index}" for index in range(levels)])
    deep.mkdir(parents=True)
    note = deep / "night.jsonl"
    note.write_text('{"night":"2026-12-18"}\n')
    return note


def _settled_floor_pad(root: Path) -> tuple[Path, Path, Path, Path]:
    """An 8 h settled pad: old ``build/`` + ``node_modules/`` and a deep arbitrary file."""
    session, pad, stamp = _wrapper_session(root, "settled", "floored")
    first, second = _two_root_pad(pad)
    note = _deep_file(pad)
    _age_pad(pad, stamp)
    return pad, first, second, note


def _stamp_ns(path: Path, ns: int) -> None:
    os.utime(path, ns=(ns, ns), follow_symlinks=False)


def test_a_fresh_file_below_the_depth_cutoff_keeps_the_whole_settled_pad(root: Path) -> None:
    """MAJOR: a 1 h-old file deeper than CONTENT_MAX_DEPTH must still fire the 6 h floor."""
    pad, first, second, note = _settled_floor_pad(root)
    os.utime(note, (NOW - HOUR, NOW - HOUR))  # only the leaf is fresh; every directory is old

    result = _run_wrapper_pass(root)

    assert first.is_dir() and second.is_dir(), "old shapes must not go while the pad is live"
    assert note.is_file()
    assert result.content == []
    assert result.errors == 0
    assert [r for sid, r in result.content_kept if sid == "floored"] == [
        dr.SETTLED_SUBAGENT_PAD_RECENT_REASON
    ]


def test_a_fresh_pad_root_mtime_alone_keeps_the_settled_pad(root: Path) -> None:
    pad, first, second, _note = _settled_floor_pad(root)
    os.utime(pad, (NOW - HOUR, NOW - HOUR))  # an in-place rename updates only the root

    result = _run_wrapper_pass(root)

    assert first.is_dir() and second.is_dir() and result.content == []
    assert (
        "floored",
        dr.SETTLED_SUBAGENT_PAD_RECENT_REASON,
    ) in result.content_kept


def test_the_six_hour_floor_is_inclusive_and_one_second_outside_reclaims(
    root: Path,
) -> None:
    """Boundary: exactly 6 h counts as recent; one second further out does not.

    The pass clock is a WHOLE second and the stamps are exact integer
    nanoseconds, so the planner's float comparison (``_pad_recent``) is exact at
    the boundary instead of depending on sub-microsecond rounding.
    """
    now = float(int(NOW))
    boundary = (int(now) - 6 * 3600) * 1_000_000_000
    pad, first, second, note = _settled_floor_pad(root)
    _stamp_ns(note, boundary)

    kept = _run_wrapper_pass(root, now=now)

    assert first.is_dir() and second.is_dir(), "a file edited exactly 6 h ago is recent"
    assert ("floored", dr.SETTLED_SUBAGENT_PAD_RECENT_REASON) in kept.content_kept

    outside = boundary - 1_000_000_000
    for directory in (note, *note.parents):
        _stamp_ns(directory, outside)
        if directory == pad:
            break

    reclaimed = _run_wrapper_pass(root, now=now)

    assert (
        not first.exists() and not second.exists()
    ), f"just outside the floor, shapes go: {reclaimed.content_kept}"
    assert note.is_file(), "arbitrary content is never reclaimed"
    assert reclaimed.errors == 0


def test_a_pad_too_large_to_prove_idle_keeps_its_old_shapes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Entry cap on the strict whole-pad scan: keep, name the reason, no error."""
    session, pad, stamp = _wrapper_session(root, "settled", "toolarge")
    first, second = _two_root_pad(pad)  # four entries in all; each shape alone holds one
    _age_pad(pad, stamp)
    monkeypatch.setattr(dr, "CONTENT_RECENCY_MAX_ENTRIES", 3)

    result = _run_wrapper_pass(root)

    assert first.is_dir() and second.is_dir()
    assert result.content == [] and result.errors == 0
    reasons = [r for sid, r in result.content_kept if sid == "toolarge"]
    assert len(reasons) == 1 and "too large to prove idle" in reasons[0], reasons


def test_a_strict_scan_failure_on_the_settled_pad_keeps_it_and_counts_one_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad, first, second, note = _settled_floor_pad(root)
    real_scan = dr._bounded_dir_scan
    seen_roots: list[str] = []

    def failing_scan(directory: Path, *args: Any, **kwargs: Any):
        if os.fspath(directory) == os.fspath(pad):
            seen_roots.append(os.fspath(directory))
            raise dr.cleanup_module.DirScanIncomplete(os.fspath(directory), "cannot be read")
        return real_scan(directory, *args, **kwargs)

    monkeypatch.setattr(dr, "_bounded_dir_scan", failing_scan)

    result = _run_wrapper_pass(root)

    assert seen_roots, "the strict whole-pad scan must be what fails"
    assert first.is_dir() and second.is_dir() and note.is_file()
    assert result.content == []
    assert result.errors == 1


def test_a_pad_root_stat_failure_keeps_the_settled_pad_and_counts_one_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad, first, second, note = _settled_floor_pad(root)
    real_stat = Path.stat

    def failing_stat(self: Path, *args: Any, **kwargs: Any):
        if os.fspath(self) == os.fspath(pad) and kwargs.get("follow_symlinks") is False:
            raise OSError(5, "Input/output error")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)

    result = _run_wrapper_pass(root)

    assert first.is_dir() and second.is_dir() and note.is_file()
    assert result.content == []
    assert result.errors == 1


# ---- removal-time parent closure (fresh edges, cache bypassed) -------------

_PARENT_STILL_ACTIVE = "parent session still active"


def _roster_record(session: Path, *, in_flight: bool) -> dict[str, Any]:
    return {
        "session_dir": str(session),
        "settled_at": None if in_flight else NOW - 8 * HOUR,
        "paused": False,
    }


def _write_roster(owner: Path, records: list[dict[str, Any]]) -> None:
    (owner / dr.ROSTER_NAME).write_text(json.dumps({"version": 1, "records": records}))


def _flip_roster_edge(owner: Path, child: Path, *, in_flight: bool) -> None:
    _write_roster(owner, [_roster_record(child, in_flight=in_flight)])


def _arm_after(
    monkeypatch: pytest.MonkeyPatch, wrapper: str, when: str, arm: Callable[[], None]
) -> None:
    """Run ``arm`` after the plan is built, or after the first removal root finished."""
    if when == "after_planning":
        name = "_plan_settled_subagent_pad" if wrapper == "settled" else "_plan_inactive_parent_pad"
        real_plan = getattr(dr, name)

        def plan_then_arm(session_dir: Path, **kwargs: Any) -> dr._PadPlan | None:
            plan = real_plan(session_dir, **kwargs)
            arm()
            return plan

        monkeypatch.setattr(dr, name, plan_then_arm)
        return
    real_remove = dr.remove_scratchpad_entry
    calls = 0

    def remove_then_arm(target: Path, *, config_dir: Path | None, sessions_dir: Path) -> bool:
        nonlocal calls
        calls += 1
        removed = real_remove(target, config_dir=config_dir, sessions_dir=sessions_dir)
        if calls == 1:
            arm()
        return removed

    monkeypatch.setattr(dr, "remove_scratchpad_entry", remove_then_arm)


def _closure_fixture(root: Path, wrapper: str) -> tuple[Path, Path, Path, Path]:
    """``(owner_of_roster, candidate, first_root, second_root)`` with a settled edge."""
    session, pad, stamp = _wrapper_session(root, wrapper, "edge-child")
    first, second = _two_root_pad(pad)
    _age_pad(pad, stamp)
    if wrapper == "settled":
        owner = _mk(root, "edge-parent", origin=None, age_h=SETTLED_AGE_H)
    else:
        owner = root / "sessions" / "recent00"  # a recent, in-window parent from the seeding
    _flip_roster_edge(owner, session, in_flight=False)
    return owner, session, first, second


@pytest.mark.parametrize("when", ["after_planning", "before_second_removal"])
@pytest.mark.parametrize("wrapper", ["settled", "inactive"])
def test_a_roster_edge_that_turns_in_flight_after_opening_refuses_the_next_root(
    root: Path, monkeypatch: pytest.MonkeyPatch, wrapper: str, when: str
) -> None:
    """MAJOR: the removal gate recomputes the parent closure; it never reuses the opening set."""
    owner, session, first, second = _closure_fixture(root, wrapper)
    _arm_after(
        monkeypatch, wrapper, when, lambda: _flip_roster_edge(owner, session, in_flight=True)
    )

    result = _run_wrapper_pass(root)

    if when == "after_planning":
        assert first.is_dir() and second.is_dir(), "no root may go once a parent names it"
        assert result.content == []
    else:
        assert not first.exists(), "the first root went before the edge changed"
        assert second.is_dir(), "the edge that appeared must stop the NEXT root"
    reasons = [r for sid, r in result.content_kept if sid == session.name]
    assert any(_PARENT_STILL_ACTIVE in r for r in reasons), reasons
    assert result.errors == 0, "an evaluated protection signal is a refusal, not an error"


def test_a_transitive_edge_through_a_settled_intermediary_is_found_at_removal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """active source -> settled intermediary still on disk -> target: traversed, not skipped."""
    session, pad, stamp = _wrapper_session(root, "settled", "chain-target")
    first, second = _two_root_pad(pad)
    _age_pad(pad, stamp)
    # The intermediary is OLD (past the 48 h window) and kept by an open project, so
    # it survives the record pass; only the live source's roster reaches it.
    middle = _mk(root, "chain-middle", age_h=100)
    source = _mk(root, "chain-source", origin=None, age_h=2)
    _write_roster(source, [_roster_record(middle, in_flight=False)])
    _write_roster(middle, [_roster_record(session, in_flight=False)])
    _project(root, "chain-project", "active", ["chain-middle"])
    _arm_after(
        monkeypatch,
        "settled",
        "after_planning",
        lambda: _write_roster(middle, [_roster_record(session, in_flight=True)]),
    )

    result = _run_wrapper_pass(root)

    assert first.is_dir() and second.is_dir()
    assert any(_PARENT_STILL_ACTIVE in r for sid, r in result.content_kept if sid == session.name)
    assert result.errors == 0


@pytest.mark.parametrize("wrapper", ["settled", "inactive"])
def test_a_same_size_mtime_preserving_roster_rewrite_bypasses_the_file_cache(
    root: Path, monkeypatch: pytest.MonkeyPatch, wrapper: str
) -> None:
    """The stat-keyed cache cannot see this rewrite; the gate's refresh must."""
    owner, session, first, second = _closure_fixture(root, wrapper)
    roster = owner / dr.ROSTER_NAME
    settled_text = roster.read_text()
    flipped = json.dumps({"version": 1, "records": [_roster_record(session, in_flight=True)]})
    assert len(flipped) <= len(settled_text), "fixture must be able to match the size"
    flipped = flipped + " " * (len(settled_text) - len(flipped))
    assert len(flipped) == len(settled_text)

    def rewrite_in_place() -> None:
        before = roster.stat()
        roster.write_text(flipped)
        os.utime(roster, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = roster.stat()
        assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)

    _arm_after(monkeypatch, wrapper, "after_planning", rewrite_in_place)

    result = _run_wrapper_pass(root)

    assert first.is_dir() and second.is_dir(), "a cache hit would have read the OLD settled edge"
    assert any(_PARENT_STILL_ACTIVE in r for sid, r in result.content_kept if sid == session.name)
    assert result.errors == 0


def test_refresh_reads_the_roster_from_disk_but_ordinary_reads_stay_cached(
    root: Path,
) -> None:
    """Unit contract of the opt-in flag: default keeps the cache, ``refresh`` bypasses it."""
    owner = _mk(root, "cache-owner", origin=None, age_h=2)
    child = _mk(root, "cache-child")
    roster = owner / dr.ROSTER_NAME
    _flip_roster_edge(owner, child, in_flight=False)
    dr._FILE_CACHE.clear()
    assert dr.roster_children(roster) == set()
    text = roster.read_text()
    flipped = json.dumps({"version": 1, "records": [_roster_record(child, in_flight=True)]})
    flipped = flipped + " " * (len(text) - len(flipped))
    before = roster.stat()
    roster.write_text(flipped)
    os.utime(roster, ns=(before.st_atime_ns, before.st_mtime_ns))

    assert dr.roster_children(roster) == set(), "an ordinary read is cached on (mtime, size)"
    assert dr.roster_children(roster, refresh=True) == {child.name}
    assert dr.roster_children(roster) == {child.name}, "a refresh re-stores the fresh payload"


# ---- the planned manifest is validated against the COMPLETE payload --------


def _drop_key(key: str) -> Callable[[dict[str, Any]], None]:
    return lambda body: body.pop(key)


def _set_key(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    return lambda body: body.__setitem__(key, value)


def _entry_edit(
    index: int, edit: Callable[[dict[str, Any]], None]
) -> Callable[[dict[str, Any]], None]:
    return lambda body: edit(body["planned"][index])


def _path_only(body: dict[str, Any]) -> None:
    keep = {"schema": body["schema"], "completed": [], "planned": []}
    keep["planned"] = [{"path": entry["path"]} for entry in body["planned"]]
    body.clear()
    body.update(keep)


def _reorder(body: dict[str, Any]) -> None:
    body["planned"].reverse()


#: ``(id, mutation of the payload the writer was asked to persist)``. Every one
#: keeps the schema marker, an empty ``completed`` and the planned PATHS, which
#: is all the old read-back checked — except the two documented as controls.
_MANIFEST_MUTATIONS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("path-only", _path_only),
    *[
        (f"missing-{key}", _drop_key(key))
        for key in (
            "at",
            "session",
            "origin",
            "actor",
            "trigger",
            "policy",
            "reason",
            "classes",
            "bytes",
            "entries",
        )
    ],
    ("wrong-session", _set_key("session", "somebody-else")),
    ("wrong-actor", _set_key("actor", "forged")),
    ("wrong-policy", _set_key("policy", "other_policy")),
    ("wrong-reason", _set_key("reason", "merged-clean clone")),
    ("wrong-classes", _set_key("classes", ["merged-clean clone"])),
    ("bool-for-bytes", _set_key("bytes", True)),
    ("float-for-entries", lambda body: body.__setitem__("entries", float(body["entries"]))),
    ("float-for-bytes", lambda body: body.__setitem__("bytes", float(body["bytes"]))),
    ("extra-top-level", _set_key("unexpected", 1)),
    ("missing-entry-bytes", _entry_edit(0, lambda e: e.pop("bytes"))),
    ("missing-entry-class", _entry_edit(0, lambda e: e.pop("class"))),
    ("missing-entry-method", _entry_edit(0, lambda e: e.pop("method"))),
    ("wrong-entry-class", _entry_edit(1, lambda e: e.__setitem__("class", "merged-clean clone"))),
    ("wrong-entry-method", _entry_edit(1, lambda e: e.__setitem__("method", "worktree-remove"))),
    ("wrong-entry-bytes", _entry_edit(0, lambda e: e.__setitem__("bytes", e["bytes"] + 1))),
    ("float-entry-bytes", _entry_edit(0, lambda e: e.__setitem__("bytes", float(e["bytes"])))),
    ("extra-entry-field", _entry_edit(0, lambda e: e.__setitem__("note", "x"))),
    ("reordered-paths", _reorder),
    ("non-empty-completed", lambda body: body.__setitem__("completed", body["planned"][:1])),
]


def _manifest_pad(root: Path, name: str = "manifested") -> tuple[Path, Path, Path]:
    session, pad, stamp = _wrapper_session(root, "settled", name)
    first, second = _two_root_pad(pad)
    _age_pad(pad, stamp)
    return session, first, second


def _assert_planned_manifest_refused(
    root: Path, result: dr.DelegatedResult, name: str, first: Path, second: Path
) -> None:
    assert first.is_dir() and second.is_dir(), "an invalid receipt removes nothing"
    assert result.content == [], "no content row for a refused pass"
    assert result.errors == 1
    assert (name, "cannot write the planned removal manifest") in result.content_kept
    log = root / "sessions" / CLEANUP_LOG_NAME
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    assert not any(row.get("phase") == "completed" for row in rows)
    planned = [row for row in rows if row.get("phase") == "planned" and row["session"] == name]
    assert len(planned) == 1 and planned[0]["manifest_error"].startswith("planned: OSError")
    assert planned[0]["manifest"] == ""


@pytest.mark.parametrize(
    "mutate", [m for _id, m in _MANIFEST_MUTATIONS], ids=[i for i, _m in _MANIFEST_MUTATIONS]
)
def test_a_nominally_successful_writer_with_a_wrong_receipt_removes_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch, mutate: Callable[[dict[str, Any]], None]
) -> None:
    """MAJOR: only the COMPLETE planned payload is a receipt, not just the path list."""
    _session, first, second = _manifest_pad(root)
    real = dr._write_cleanup_manifest
    calls: list[int] = []

    def lying_writer(path: Path, payload: dict[str, Any]) -> None:
        calls.append(1)
        body = copy.deepcopy(payload)
        if len(calls) == 1:  # the PLANNED write; the completed rewrite is never reached
            mutate(body)
        real(path, body)

    monkeypatch.setattr(dr, "_write_cleanup_manifest", lying_writer)

    result = _run_wrapper_pass(root)

    _assert_planned_manifest_refused(root, result, "manifested", first, second)
    assert calls == [1], "a refused planned manifest is never rewritten as completed"


def test_a_planned_manifest_with_duplicate_keys_removes_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``json.loads`` keeps the last duplicate; a strict reader must not accept either."""
    _session, first, second = _manifest_pad(root)

    def duplicate_writer(path: Path, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, sort_keys=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text[:-1] + ', "schema": ' + json.dumps(payload["schema"]) + "}")

    monkeypatch.setattr(dr, "_write_cleanup_manifest", duplicate_writer)

    result = _run_wrapper_pass(root)

    _assert_planned_manifest_refused(root, result, "manifested", first, second)


def test_a_complete_planned_manifest_still_removes_and_is_rewritten_as_completed(
    root: Path,
) -> None:
    """Positive control: the REAL writer's payload passes the strict read-back."""
    _session, first, second = _manifest_pad(root)

    result = _run_wrapper_pass(root)

    assert not first.exists() and not second.exists()
    assert result.errors == 0
    (row,) = result.content
    body = json.loads(Path(row.manifest).read_text())
    assert body["schema"] == dr.CONTENT_MANIFEST_SCHEMA
    assert [e["path"] for e in body["planned"]] == [str(first), str(second)]
    assert body["completed"] == body["planned"], "the completed rewrite still lands"


# ---- guard-evaluation failures are ERRORS, evaluated refusals are not ------


@pytest.mark.parametrize("when", ["before_receipts", "after_first_root"])
def test_a_protection_refresh_exception_counts_one_error_and_fails_closed(
    root: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """MAJOR: a guard that could not be evaluated is counted (module contract), not 'refused'."""
    session, pad, stamp = _wrapper_session(root, "settled", "guardfail")
    first, second = _two_root_pad(pad)
    _age_pad(pad, stamp)
    armed = {"on": False}
    real_build = dr.ProtectionSnapshot.build

    def build(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if armed["on"]:
            raise RuntimeError("protection store went away")
        return real_build(*args, **kwargs)

    monkeypatch.setattr(dr.ProtectionSnapshot, "build", classmethod(build))
    _arm_after(
        monkeypatch,
        "settled",
        "after_planning" if when == "before_receipts" else "before_second_removal",
        lambda: armed.__setitem__("on", True),
    )

    result = _run_wrapper_pass(root)

    assert result.errors == 1, "one counted error — not zero, and not once per gate"
    reasons = [r for sid, r in result.content_kept if sid == session.name]
    assert "guard failed: RuntimeError" in reasons, reasons
    if when == "before_receipts":
        assert first.is_dir() and second.is_dir()
        assert result.content == []
        assert not (root / "sessions" / CLEANUP_LOG_NAME).exists(), "no receipt before the gate"
    else:
        assert not first.exists(), "the removal that preceded the failure stands"
        assert second.is_dir(), "the failed gate keeps the current and later roots"
        (row,) = result.content
        assert row.paths_total == 1
        body = json.loads(Path(row.manifest).read_text())
        assert [e["path"] for e in body["completed"]] == [str(first)]
        assert [e["path"] for e in body["planned"]] == [str(first), str(second)]
