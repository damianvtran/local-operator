"""Cross-process session-list doorbell producers and ``_ROW_CACHE`` title freshness.

``title.json`` and ``attachment.json`` restore ``session_dir`` mtime after their
atomic replace, so neither ``sessions/`` mtime nor the child directory mtime
moves when another process renames a chat or changes its team/agent binding.
These tests pin the shared epoch stamp (``<root>/run/session_list_epoch``) that
rings ONLY on list-visible changes, and the ``_ROW_CACHE`` key that stops serving
a stale ``name`` on an un-appended transcript.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator import resume
from local_operator.harness.types import Message
from local_operator.resume import write_session_attachment, write_session_title
from local_operator.session import catalog
from local_operator.session.catalog import load_catalog
from local_operator.session.creation import CREATED_AT_NAME, ensure_session_created_at
from local_operator.session.transcript import Transcript

EPOCH_REL = Path("run") / "session_list_epoch"


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("LOCAL_OPERATOR_LOG_DIR", str(tmp_path / "logs"))
    catalog._ROW_CACHE.clear()
    yield
    catalog._ROW_CACHE.clear()


def _epoch_fp(root: Path) -> tuple[int, int, int] | None:
    path = root / EPOCH_REL
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _session_dir(root: Path, sid: str, *, transcript: bool = True) -> Path:
    directory = root / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    if transcript and not (directory / "transcript.jsonl").exists():
        (directory / "transcript.jsonl").write_text(
            '{"type":"message","role":"user","content":"opening question about billing"}\n',
            encoding="utf-8",
        )
    return directory


def test_write_session_title_rings_epoch_only_on_text_change(tmp_path: Path) -> None:
    root = tmp_path / "store"
    # Real stores always have <config>/run/ (run/host, run/mobile, run/attest).
    (root / "run").mkdir(parents=True, exist_ok=True)
    sdir = _session_dir(root, "s1")

    write_session_title(sdir, "  First   billing title ", user_set=False, past_names=[])
    first = _epoch_fp(root)
    assert first is not None, "first title write must publish the epoch stamp"
    assert (root / "sessions" / "run").exists() is False, "epoch stamp lives outside sessions/"

    # Identical (and whitespace-equivalent) rewrites are no-ops for the list.
    write_session_title(
        sdir, "First billing title", user_set=False, past_names=["First billing title"]
    )
    write_session_title(sdir, "First\tbilling\ntitle", user_set=False, past_names=[])
    assert _epoch_fp(root) == first, "identical text rewrite must NOT ring the doorbell"

    # A real rename rings again (different byte length guarantees size moves too).
    write_session_title(sdir, "A completely revised billing title", user_set=True, past_names=[])
    assert _epoch_fp(root) != first, "changed title text must ring the doorbell"

    # Both-empty title on a fresh sidecar-less row is a no-op.
    empty_dir = _session_dir(root, "s-empty", transcript=False)
    before_empty = _epoch_fp(root)
    write_session_title(empty_dir, "   ", user_set=False, past_names=[])
    assert _epoch_fp(root) == before_empty, "both empty -> no list-visible change"


def test_write_session_title_preserves_mtime_and_swallows_doorbell_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "store"
    (root / "run").mkdir(parents=True, exist_ok=True)
    sdir = _session_dir(root, "s1")
    os.utime(sdir, (1_700_000_000, 1_700_000_000))
    before_mtime = sdir.stat().st_mtime

    write_session_title(sdir, "Pinned mtime title", user_set=True, past_names=[])
    assert sdir.stat().st_mtime == before_mtime
    assert _epoch_fp(root) is not None

    from local_operator.session import list_signal

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("read-only run dir")

    monkeypatch.setattr(list_signal, "atomic_write_text", boom)
    write_session_title(sdir, "Still written despite doorbell outage", user_set=True, past_names=[])
    state = resume.read_title_state(sdir)
    assert state is not None and state.text == "Still written despite doorbell outage"
    assert sdir.stat().st_mtime == before_mtime


def test_write_session_attachment_rings_epoch_only_on_binding_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "store"
    (root / "run").mkdir(parents=True, exist_ok=True)
    sdir = _session_dir(root, "s1")
    os.utime(sdir, (1_700_000_100, 1_700_000_100))
    mtime = sdir.stat().st_mtime

    # Non-empty team/agent from an empty/missing sidecar is a binding change.
    write_session_attachment(
        sdir, team="lopdev", agent="coder", goal="", skill_manifest={"skill-a": "hash1"}
    )
    first = _epoch_fp(root)
    assert first is not None, "attaching a team/agent must ring the doorbell"
    assert sdir.stat().st_mtime == mtime

    # Identical rewrite (also differing only in goal or skill_manifest) must NOT ring.
    write_session_attachment(
        sdir, team="lopdev", agent="coder", goal="", skill_manifest={"skill-a": "hash1"}
    )
    write_session_attachment(
        sdir, team="lopdev", agent="coder", goal="ship the fix", skill_manifest={"skill-a": "hash2"}
    )
    write_session_attachment(
        sdir,
        team="lopdev",
        agent="coder",
        goal="ship the fix",
        skill_manifest={"skill-a": "hash3"},
        skill_manifest_pinned=True,
    )
    assert _epoch_fp(root) == first, "manifest-only / goal-only rewrites must NOT ring"

    # Team or agent change DOES ring.
    write_session_attachment(sdir, team="other-team", agent="coder", goal="ship the fix")
    second = _epoch_fp(root)
    assert second != first
    write_session_attachment(sdir, team="other-team", agent="reviewer", goal="ship the fix")
    assert _epoch_fp(root) != second
    assert sdir.stat().st_mtime == mtime

    # Detaching both back to empty is also list-visible.
    before_detach = _epoch_fp(root)
    write_session_attachment(sdir, team="", agent="", goal="keep this goal")
    assert _epoch_fp(root) != before_detach

    # Failed strict write raises and NEVER rings.
    import contextlib

    before_failed = _epoch_fp(root)
    real_atomic = resume.atomic_write_text

    def fail_on_sidecar(target: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        if str(target).endswith("attachment.json"):
            raise OSError("disk full")
        real_atomic(target, *args, **kwargs)

    monkeypatch.setattr(resume, "atomic_write_text", fail_on_sidecar)
    with pytest.raises(OSError), contextlib.suppress(AssertionError):
        write_session_attachment(sdir, team="never-written", agent="", goal="", strict=True)
        raise AssertionError("strict write should have raised OSError")
    assert _epoch_fp(root) == before_failed


def test_ensure_session_created_at_rings_only_on_first_publish(tmp_path: Path) -> None:
    root = tmp_path / "store"
    (root / "run").mkdir(parents=True, exist_ok=True)
    sdir = _session_dir(root, "birth1", transcript=False)

    got = ensure_session_created_at(sdir, 1_700_000_500.0)
    first = _epoch_fp(root)
    assert got == 1_700_000_500.0
    assert first is not None, "first created_at publish must ring epoch"

    # Repeat call preserves write-once value and does NOT ring again.
    assert ensure_session_created_at(sdir, 1_799_999_999.0) == 1_700_000_500.0
    assert _epoch_fp(root) == first

    # A failed hard-link publish (read-only volume) never rings.
    blocked_dir = _session_dir(root, "birth2", transcript=False)

    def deny_link(src: object, dst: object) -> None:
        raise OSError("read-only")

    orig_link = os.link
    os.link = deny_link  # type: ignore[assignment]
    try:
        ensure_session_created_at(blocked_dir, 123.0)
    finally:
        os.link = orig_link  # type: ignore[assignment]
    assert not (blocked_dir / CREATED_AT_NAME).exists()
    assert _epoch_fp(root) == first


def test_transcript_materialisation_rings_but_speculative_prewarm_does_not(tmp_path: Path) -> None:
    root = tmp_path / "store"
    (root / "run").mkdir(parents=True, exist_ok=True)
    warm_dir = root / "sessions" / "warm-preengage"
    warm_dir.mkdir(parents=True)

    warm = Transcript(warm_dir, defer_materialise=True)
    assert not (warm_dir / CREATED_AT_NAME).exists()
    assert _epoch_fp(root) is None, "speculative prewarm must not ring birth doorbell"

    born_dir = root / "sessions" / "real-birth"
    Transcript(born_dir)
    first = _epoch_fp(root)
    assert first is not None, "Transcript materialisation publishes created_at and rings"

    # Reopening the same transcript does not re-publish or ring.
    Transcript(born_dir)
    assert _epoch_fp(root) == first

    # Deferred transcript rings only when it actually materialises.
    warm_before = _epoch_fp(root)
    asyncio.run(warm.append_message(Message.user("materialise me")))
    assert (warm_dir / CREATED_AT_NAME).exists()
    assert _epoch_fp(root) != warm_before


def test_touch_session_list_epoch_helpers_and_error_tolerance(tmp_path: Path) -> None:
    from local_operator.session import list_signal

    root = tmp_path / "cfg"
    path = list_signal.session_list_epoch_path(root)
    assert path == root / "run" / list_signal.SESSION_LIST_EPOCH_NAME
    assert list_signal.SESSION_LIST_EPOCH_NAME == "session_list_epoch"
    assert list_signal.session_list_epoch_path_for_session(root / "sessions" / "abc") == path
    assert list_signal.session_list_root_for_session(root / "sessions" / "abc") == root
    assert list_signal.session_list_epoch_path_for_session(tmp_path / "plain") is None
    assert list_signal.session_list_root_for_session(tmp_path / "plain") is None

    # Existing run/ dir is required for any write; touching never creates it.
    list_signal.touch_session_list_epoch(root)
    assert _epoch_fp(root) is None
    assert not (root / "run").exists()
    (root / "run").mkdir(parents=True)

    list_signal.touch_session_list_epoch(root)
    fp1 = _epoch_fp(root)
    assert fp1 is not None
    list_signal.touch_session_list_epoch(root)
    assert _epoch_fp(root) != fp1

    (root / "sessions").mkdir(exist_ok=True)
    os.utime(root / "sessions", (1_600_000_000, 1_600_000_000))
    before_s_mtime = (root / "sessions").stat().st_mtime_ns
    before_names = set(os.listdir(root / "sessions"))
    list_signal.touch_session_list_epoch(root)
    assert (root / "sessions").stat().st_mtime_ns == before_s_mtime
    assert set(os.listdir(root / "sessions")) == before_names

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            list_signal,
            "atomic_write_text",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("bad payload")),
        )
        list_signal.touch_session_list_epoch(root)  # must swallow, never raise
    finally:
        monkeypatch.undo()


def test_touch_session_list_for_session_ignores_non_sessions_layouts(tmp_path: Path) -> None:
    from local_operator.session import list_signal

    # ``--train`` named-agent layout: Transcript boot publishes created_at.json via
    # ensure_session_created_at -> touch_session_list_for_session, which must NOT
    # create <root>/agents/run/ or ring any unwatched stamp.
    agent_dir = tmp_path / "agents" / "train-role"
    agent_dir.mkdir(parents=True)
    assert list_signal.session_list_root_for_session(agent_dir) is None
    assert list_signal.session_list_epoch_path_for_session(agent_dir) is None

    list_signal.touch_session_list_for_session(agent_dir)
    assert not (tmp_path / "agents" / "run").exists()
    assert not (tmp_path / "run").exists()

    Transcript(agent_dir)
    assert (agent_dir / CREATED_AT_NAME).exists()
    assert not (tmp_path / "agents" / "run").exists(), "agent store must not grow run/"
    assert not (tmp_path / "run").exists()

    # A bare directory under a shared parent must not ring that shared parent's run/.
    bare_dir = tmp_path / "bare-session"
    bare_dir.mkdir()
    list_signal.touch_session_list_for_session(bare_dir)
    assert not (tmp_path / "run").exists()

    # Positive control: <root>/sessions/<id> rings <root>/run/session_list_epoch
    # once <root>/run exists, and never creates run/ itself.
    store_root = tmp_path / "store"
    sdir = _session_dir(store_root, "real-session", transcript=False)
    list_signal.touch_session_list_for_session(sdir)
    assert _epoch_fp(store_root) is None
    assert not (store_root / "run").exists()
    (store_root / "run").mkdir(parents=True)
    list_signal.touch_session_list_for_session(sdir)
    assert _epoch_fp(store_root) is not None
    assert not (store_root / "sessions" / "run").exists()


def test_sidecar_and_birth_writes_never_create_missing_run_dir(tmp_path: Path) -> None:
    """Bare stores without a runtime ``run/`` dir must never grow one.

    Pins the attention run-record invariant broken in merge-gate run 52015097319:
    ``test_attention.py::test_stop_marker_event_order_has_no_process_identity_tolerance``
    constructs ``Transcript(tmp_path / "sessions" / sid)`` and asserts
    ``not (tmp_path / "run").exists()`` so no process run record exists.
    Doorbell touches on sidecar/birth writes must NEVER ``mkdir`` ``<root>/run``
    (nor any parent) or write anything outside ``sessions/``; only when
    ``<root>/run`` already exists (real host topology) do they publish/move the
    epoch stamp.
    """

    def _outside_sessions(root: Path) -> set[Path]:
        return {
            p.relative_to(root)
            for p in root.rglob("*")
            if p.relative_to(root).parts[0] != "sessions"
        }

    root = tmp_path
    assert _outside_sessions(root) == set()
    assert not (root / "run").exists()

    sdir = root / "sessions" / "barestore01"
    # Real Transcript construction publishes created_at -> doorbell touch.
    Transcript(sdir)
    ensure_session_created_at(sdir, 1_700_000_000.0)
    write_session_title(sdir, "First bare title", user_set=True, past_names=[])
    write_session_attachment(sdir, team="lopdev", agent="coder", goal="")

    assert not (root / "run").exists(), "doorbell touch must NEVER create <root>/run"
    assert (
        _outside_sessions(root) == set()
    ), f"doorbell must create zero files outside sessions/: {_outside_sessions(root)}"
    # Sanity: the sidecars/birth themselves did land inside sessions/<sid>/.
    assert (sdir / CREATED_AT_NAME).is_file()
    assert (sdir / resume.TITLE_SIDECAR_NAME).is_file()
    assert (sdir / "attachment.json").is_file()

    # Positive control: once <root>/run exists, subsequent title changes ring.
    (root / "run").mkdir()
    write_session_title(sdir, "Second bare title longer", user_set=True, past_names=[])
    first = _epoch_fp(root)
    assert first is not None, "existing run/ dir must receive the epoch stamp"

    write_session_title(sdir, "Third bare title even longer", user_set=True, past_names=[])
    assert _epoch_fp(root) != first, "subsequent title change must move the epoch file"
    assert _outside_sessions(root) == {Path("run"), EPOCH_REL}


def test_load_catalog_refreshes_title_from_row_cache_without_transcript_append(
    tmp_path: Path,
) -> None:
    root = tmp_path
    sdir = _session_dir(root, "cafe1234abcd", transcript=True)
    ensure_session_created_at(sdir, 1_700_000_000.0)

    # 1) Untitled row cached from transcript opener, then renamed on an idle chat.
    cold = {entry.id: entry for entry in load_catalog(root)}
    assert "cafe1234abcd" in cold, f"row must be listable: {cold}"
    cached_name = cold["cafe1234abcd"].row.name
    tpath = sdir / "transcript.jsonl"
    t_before = (tpath.stat().st_mtime_ns, tpath.stat().st_size)

    write_session_title(sdir, "Fresh Idle Rename", user_set=True, past_names=[])
    t_after = (tpath.stat().st_mtime_ns, tpath.stat().st_size)
    assert t_after == t_before, "fixture: title write must not touch transcript mtime/size"

    warm = {entry.id: entry for entry in load_catalog(root)}
    assert warm["cafe1234abcd"].row.name == "Fresh Idle Rename"
    assert warm["cafe1234abcd"].row.name != cached_name

    # 2) Already-titled row cached, then renamed again with transcript untouched.
    write_session_title(sdir, "Second Idle Rename Longer", user_set=True, past_names=[])
    warm2 = {entry.id: entry for entry in load_catalog(root)}
    assert warm2["cafe1234abcd"].row.name == "Second Idle Rename Longer"
    assert (tpath.stat().st_mtime_ns, tpath.stat().st_size) == t_before


def test_row_cache_key_and_load_catalog_see_same_size_replace_in_one_mtime_tick(
    tmp_path: Path,
) -> None:
    """Coarse-mtime filesystems (Linux jiffies) can replace ``title.json`` with a
    same-byte-length title inside one mtime tick; ``st_ino`` from the same stat()
    disambiguates because ``atomic_write_text`` publishes a fresh temp inode."""
    root = tmp_path
    sdir = _session_dir(root, "cafe1234abcd", transcript=True)
    ensure_session_created_at(sdir, 1_700_000_000.0)
    title_path = sdir / resume.TITLE_SIDECAR_NAME

    write_session_title(sdir, "AlphaA", user_set=True, past_names=[])
    cold = {entry.id: entry for entry in load_catalog(root)}
    assert cold["cafe1234abcd"].row.name == "AlphaA"

    st1 = title_path.stat()
    key1 = catalog._row_cache_key(sdir)
    assert key1 is not None and key1[1] == (st1.st_ino, st1.st_mtime_ns, st1.st_size)

    # Same-length replacement (6 ASCII chars, identical JSON shape and names count),
    # then pin mtime_ns back to the old value to simulate one coarse clock tick.
    write_session_title(sdir, "BravoB", user_set=True, past_names=[])
    os.utime(title_path, ns=(st1.st_atime_ns, st1.st_mtime_ns))

    st2 = title_path.stat()
    assert st2.st_ino != st1.st_ino, "atomic replace must publish a fresh inode"
    assert st2.st_size == st1.st_size, "fixture: replacement must be byte-identical in size"
    assert st2.st_mtime_ns == st1.st_mtime_ns, "fixture: mtime_ns must be pinned identical"
    assert resume.session_name(sdir) == "BravoB", "on-disk title is the new one"

    # Unit assertion: _row_cache_key changes with inode alone.
    key2 = catalog._row_cache_key(sdir)
    assert key2 is not None and key2 != key1
    assert key2[1] == (st2.st_ino, st2.st_mtime_ns, st2.st_size)

    # End-to-end: load_catalog serves the new title, never the _ROW_CACHE stale one.
    warm = {entry.id: entry for entry in load_catalog(root)}
    assert warm["cafe1234abcd"].row.name == "BravoB"


def test_row_cache_title_stat_cost_is_bounded_by_page_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm ``load_catalog`` pays one ``title.json`` stat per page candidate (5),
    never an extra store-wide scan beyond the candidates it already passed in,
    and still hydrates zero rows when nothing moved."""
    root = tmp_path
    for i in range(20):
        sdir = _session_dir(root, f"user{i:08x}")
        ensure_session_created_at(sdir, 1_700_000_000.0 + i)
    catalog._ROW_CACHE.clear()
    assert len(load_catalog(root, limit=20)) == 20

    key_calls: list[Path] = []
    hydrate_calls: list[str] = []
    real_key = catalog._row_cache_key
    real_hydrate = catalog._hydrated_row

    def spy_key(session_dir: Path) -> Any:
        key_calls.append(session_dir)
        return real_key(session_dir)

    def spy_hydrate_positional(
        directory: Path,
        session_id: str,
        mtime: float,
        origin: str,
        archived: bool,
        is_temporary: bool,
        session_dir: Path,
    ) -> Any:
        hydrate_calls.append(session_id)
        return real_hydrate(
            directory, session_id, mtime, origin, archived, is_temporary, session_dir
        )

    monkeypatch.setattr(catalog, "_row_cache_key", spy_key)
    monkeypatch.setattr(catalog, "_hydrated_row", spy_hydrate_positional)

    page = load_catalog(root, limit=5)
    assert len(page) == 5
    assert len(key_calls) == 5, "_row_cache_key runs only for the 5 page candidates"
    assert hydrate_calls == [], "warm rows must stay cache hits, not re-hydrate"
