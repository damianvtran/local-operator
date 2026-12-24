"""The fetch service: eligibility, the pass, failure posture, the read merge.

The adapters are replaced with fakes here — their network behaviour is tested
in ``test_adapters`` — so every case is deterministic and offline. The live
round-trips are in the PR body.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.code_requests import cache
from local_operator.code_requests import credentials as code_credentials
from local_operator.code_requests import ledger, service
from local_operator.code_requests.adapters import base, github, gitlab
from local_operator.code_requests.refs import Ref, parse_any


def _ref(url: str) -> Ref:
    """A parsed ref, typed: ``parse_any`` returns ``Ref | None`` and a module
    constant narrowed by an ``assert`` does not stay narrowed inside functions,
    which is exactly where these tests consume it."""
    ref = parse_any(url)
    assert ref is not None, url
    return ref


REF = _ref("https://github.com/o/r/pull/7")

ROW = {"key": REF.key, "ref": REF.to_payload(), "relation": "acted", "relations": ["acted"]}
LINK_ONLY_ROW = {
    "key": "bitbucket.org/t/r#9",
    "ref": {
        "key": "bitbucket.org/t/r#9",
        "forge": "bitbucket",
        "host": "bitbucket.org",
        "project": "t/r",
        "number": 9,
        "url": "https://bitbucket.org/t/r/pull-requests/9",
        "full": False,
        "reason": "Bitbucket is detect-and-link only in this slice.",
    },
    "relation": "mentioned",
    "relations": ["mentioned"],
}


@pytest.fixture(autouse=True)
def _clean():
    cache._reset_for_tests()
    yield
    cache._reset_for_tests()


@pytest.fixture(autouse=True)
def _fake_credentials(monkeypatch: pytest.MonkeyPatch):
    """A dummy token for every host, so no test can reach a real login.

    ``resolve`` is patched at the SERVICE's namespace (it imported the function
    by name). Without this, an isolated HOME has no gh/glab config and the
    service degrades to link-only before any fake fetch runs — which is the
    right PRODUCT behaviour, but not what these tests are exercising. The 401
    test overrides this patch itself, on purpose.
    """

    def fake(host, forge, *, home=None, config_dir=None, fresh=False):
        return code_credentials.Token(host=host, forge=forge, value="tok", source="test")

    monkeypatch.setattr(service, "resolve", fake)
    return fake


def _entry(checked_ago: float = 0.0, **extra: Any) -> dict[str, Any]:
    entry = {
        "pieces": {"summary": {"head_sha": "a" * 12, "title": "t"}},
        "validators": {},
        "summary": {"state": "open", "head_sha": "a" * 12},
        "state": "open",
        "ci": {"status": "pending"},
        "lanes": [],
        "checked_at": time.time() - checked_ago,
        "fetched_at": time.time() - checked_ago,
        "stale": False,
        "refresh_error": None,
    }
    entry.update(extra)
    return entry


def _outcome(pieces: dict[str, Any] | None = None, not_modified: set[str] | None = None):
    outcome = base.FetchOutcome()
    if pieces:
        outcome.pieces.update(pieces)
    if not_modified:
        outcome.not_modified.update(not_modified)
    return outcome


def _patch_fetch(monkeypatch: pytest.MonkeyPatch, fake) -> None:
    monkeypatch.setattr(github.ADAPTER, "fetch", fake)


# ---------------------------------------------------------------------------
# plan()
# ---------------------------------------------------------------------------


def test_plan_picks_missing_dirty_and_expired(tmp_path: Path) -> None:
    rows = [ROW, LINK_ONLY_ROW]
    planned = service.plan(tmp_path, "s1", rows)
    assert [ref.key for ref in planned.refs] == [REF.key]
    assert planned.reasons[REF.key] == "missing"
    # A detect-and-link row never fetches, whatever else is true.
    assert LINK_ONLY_ROW["key"] not in planned.reasons

    cache.write_entry(tmp_path, _entry(), ref=REF)
    assert service.plan(tmp_path, "s1", rows).refs == []
    assert service.plan(tmp_path, "s1", rows, force=True).reasons[REF.key] == "force"

    cache.mark_dirty(tmp_path, "s1", keys=[REF.key])
    planned = service.plan(tmp_path, "s1", rows)
    assert planned.reasons[REF.key] == "dirty"

    cache.clear_dirty(tmp_path, "s1")
    cache.write_entry(tmp_path, _entry(checked_ago=10_000), ref=REF)
    assert service.plan(tmp_path, "s1", rows).reasons[REF.key] == "expired"


def test_plan_respects_cooling_and_backoff_even_under_force(tmp_path: Path) -> None:
    rows = [ROW]
    cache.write_entry(tmp_path, _entry(checked_ago=10_000), ref=REF)
    cache.note_rate_limited(REF.host)
    planned = service.plan(tmp_path, "s1", rows, force=True)
    assert planned.refs == []
    assert REF.host in planned.cooling

    cache.note_host_success(REF.host)
    cache.note_key_failure(REF.key)
    planned = service.plan(tmp_path, "s1", rows)
    assert planned.refs == []
    assert REF.key in planned.backing_off


def test_plan_keys_filter(tmp_path: Path) -> None:
    other = parse_any("https://github.com/o/r/pull/8")
    assert other is not None
    rows = [ROW, {"key": other.key, "ref": other.to_payload()}]
    planned = service.plan(tmp_path, "s1", rows, keys=[other.key])
    assert [ref.key for ref in planned.refs] == [other.key]


# ---------------------------------------------------------------------------
# refresh_keys / refresh_session
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refresh_writes_the_derived_entry(tmp_path: Path, monkeypatch) -> None:
    async def fake_fetch(ref, validators, token, *, stored=None, client=None):
        return _outcome(
            {
                "summary": {
                    "raw_state": "closed",
                    "merged": True,
                    "draft": False,
                    "title": "t",
                    "head_sha": "a3ffd2b38a1c4f9d0e2b",
                },
                "comments": [
                    {
                        "id": "comment:1",
                        "body": (
                            "### Agent review — round 2\n"
                            "**Scope:** `main..a3ffd2b`\n**Verdict:** clean."
                        ),
                        # epoch seconds: the adapters normalise before storage
                        "created_at": 1759366800.0,
                    }
                ],
                "reviews": [],
                "ci": {"fetched": True, "runs": [], "total": 0, "url": None},
            }
        )

    _patch_fetch(monkeypatch, fake_fetch)
    report = await service.refresh_keys(tmp_path, [REF])
    assert report.changed == [REF.key]
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None and entry["state"] == "merged"
    lanes = entry["lanes"]
    assert lanes and lanes[0]["lane"] == "agent" and lanes[0]["round"] == 2
    # Freshness is prefix-based against the stored head sha.
    assert lanes[0]["freshness"] == "fresh"
    assert entry["comments_total"] == 1
    assert entry["stale"] is False and entry["refresh_error"] is None


GLREF = _ref("https://gitlab.com/g/s/p/-/merge_requests/4")


@pytest.mark.asyncio
async def test_gitlab_locked_summary_is_open_on_the_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fetch landing in GitLab's merge window sees raw_state "locked": it must
    # be stored and drawn as open, never closed, so the pane cannot paint a
    # Closed chip on an MR that is mid-merge (and merging to "merged" next).
    async def fake_fetch(ref, validators, token, *, stored=None, client=None):
        return _outcome(
            {
                "summary": {
                    "raw_state": "locked",
                    "draft": False,
                    "title": "t",
                    "head_sha": "a" * 40,
                    "merged_at": 0.0,
                },
                "notes": [],
            }
        )

    monkeypatch.setattr(gitlab.ADAPTER, "fetch", fake_fetch)
    report = await service.refresh_keys(tmp_path, [GLREF])
    assert report.changed == [GLREF.key]
    entry = cache.read_entry(tmp_path, GLREF)
    assert entry is not None and entry["state"] == "open"
    assert entry["summary"]["state"] == "open"
    wire = service.view_rows(tmp_path, [{"key": GLREF.key, "ref": GLREF.to_payload()}])
    assert wire[0]["summary"]["state"] == "open"


@pytest.mark.asyncio
async def test_refresh_session_touches_the_index_and_consumes_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A NON-force refresh_session must touch the index only on change, and must
    # consume the dirty mark it acted on.
    index_path = ledger.index_path(tmp_path, "s1")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    old = time.time() - 500
    index_path.write_text(
        json.dumps(
            {
                "schema": ledger.INDEX_SCHEMA,
                "session_id": "s1",
                "updated_at": old,
                "rows": [ROW],
                "tool_output_only": 0,
                "hints": [],
                "events": 0,
            }
        ),
        encoding="utf-8",
    )
    cache.mark_dirty(tmp_path, "s1", keys=[REF.key])

    async def fake_fetch(ref, validators, token, *, stored=None, client=None):
        return _outcome({"summary": {"head_sha": "a" * 12, "title": "t"}})

    _patch_fetch(monkeypatch, fake_fetch)
    report = await service.refresh_session(tmp_path, "s1", [ROW])
    assert report.changed == [REF.key]
    after = json.loads(index_path.read_text(encoding="utf-8"))
    assert after["updated_at"] > old  # the feed's completion signal moved
    assert after["rows"][0]["key"] == REF.key  # rows preserved verbatim
    assert cache.read_dirty(tmp_path, "s1")["keys"] == []  # mark consumed


@pytest.mark.asyncio
async def test_concurrent_refreshes_collapse_to_one_fetch(tmp_path: Path, monkeypatch) -> None:
    calls = 0
    release = asyncio.Event()

    async def fake_fetch(ref, validators, token, *, stored=None, client=None):
        nonlocal calls
        calls += 1
        await release.wait()
        return _outcome({"summary": {"head_sha": "b" * 12, "title": "t"}})

    _patch_fetch(monkeypatch, fake_fetch)
    first = asyncio.create_task(service.refresh_keys(tmp_path, [REF]))
    await asyncio.sleep(0.05)  # let the first task take the key lock
    second = asyncio.create_task(service.refresh_keys(tmp_path, [REF]))
    # Let the second task run too: it must take its ``started`` stamp BEFORE
    # the first pass writes, which is the overlap the collapse rule is about.
    await asyncio.sleep(0.05)
    release.set()
    await asyncio.gather(first, second)
    assert calls == 1


@pytest.mark.asyncio
async def test_failure_keeps_the_last_known_row(tmp_path: Path, monkeypatch) -> None:
    cache.write_entry(tmp_path, _entry(), ref=REF)
    calls = 0

    async def failing_fetch(ref, validators, token, *, stored=None, client=None):
        nonlocal calls
        calls += 1
        raise base.ForgeHTTPError("server", "summary", 503)

    _patch_fetch(monkeypatch, failing_fetch)
    report = await service.refresh_keys(tmp_path, [REF])
    # The FIRST failure is user-visible — the stale marker and the reason
    # appear where the row had none — so it reports changed exactly once
    # (review round 1, F3: a REPEAT of the same error must not, see the
    # five-pass test below).
    assert report.changed == [REF.key]
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    assert entry["stale"] is True and "503" in entry["refresh_error"]
    assert entry["failure_kind"] == "server"  # the failure site records WHY (design §2)
    assert entry["pieces"]  # last known data survives
    assert isinstance(entry.get("checked_at"), (int, float))  # the TTL can pace it
    assert cache.key_backoff_until(REF.key) is not None

    # A second pass inside the backoff makes no call and reports nothing.
    again = await service.refresh_keys(tmp_path, [REF])
    assert again.changed == [] and calls == 1


@pytest.mark.asyncio
async def test_401_re_resolves_once_then_degrades_to_link_only(tmp_path: Path, monkeypatch) -> None:
    calls: list[bool] = []

    def fake_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        calls.append(fresh)
        if fresh:
            raise code_credentials.CredentialError("absent", "sign in with gh")
        return code_credentials.Token(host=host, forge=forge, value="tok", source="gh")

    async def unauthorized(ref, validators, token, *, stored=None, client=None):
        raise base.ForgeHTTPError("unauthorized", "summary", 401)

    monkeypatch.setattr(service, "resolve", fake_resolve)
    _patch_fetch(monkeypatch, unauthorized)
    await service.refresh_keys(tmp_path, [REF])
    assert calls == [False, True]  # exactly one fresh re-resolve
    view = service.view_for_ref(tmp_path, REF)
    assert view is not None and view["link_only"] is True
    assert "credential rejected" in view["link_only_reason"]
    assert view["fetch_state"] == "unauthenticated"


@pytest.mark.asyncio
async def test_gitea_401_rejected_message_names_tea(tmp_path: Path, monkeypatch) -> None:
    from local_operator.code_requests.adapters import gitea

    gitea_ref = parse_any("https://codeberg.org/o/r/pulls/3")
    assert gitea_ref is not None

    def fake_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        return code_credentials.Token(host=host, forge=forge, value="tok", source="tea")

    async def unauthorized(ref, validators, token, *, stored=None, client=None):
        raise base.ForgeHTTPError("unauthorized", "summary", 401)

    monkeypatch.setattr(service, "resolve", fake_resolve)
    monkeypatch.setattr(gitea.ADAPTER, "fetch", unauthorized)
    await service.refresh_keys(tmp_path, [gitea_ref])
    view = service.view_for_ref(tmp_path, gitea_ref)
    assert view is not None and view["link_only"] is True
    assert "sign in again with tea" in str(view["link_only_reason"])
    assert view["fetch_state"] == "unauthenticated"


@pytest.mark.asyncio
async def test_a_rejected_borrowed_login_names_its_lender(tmp_path: Path, monkeypatch) -> None:
    """A mesh node's 401 on a BROKERED token: the sign-in lives on the lender,
    so the row says so instead of "sign in again with gh/glab" here."""

    def fake_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        return code_credentials.Token(
            host=host, forge=forge, value="tok", source="brokered", lender="studio-mac"
        )

    async def unauthorized(ref, validators, token, *, stored=None, client=None):
        raise base.ForgeHTTPError("unauthorized", "summary", 401)

    monkeypatch.setattr(service, "resolve", fake_resolve)
    _patch_fetch(monkeypatch, unauthorized)
    await service.refresh_keys(tmp_path, [REF])
    view = service.view_for_ref(tmp_path, REF)
    assert view is not None and view["link_only"] is True
    assert "borrowed from studio-mac expired" in view["link_only_reason"]
    assert "gh/glab" not in view["link_only_reason"]
    assert view["fetch_state"] == "unauthenticated"


@pytest.mark.asyncio
async def test_a_lent_login_401_keeps_the_re_resolve_cause(tmp_path: Path, monkeypatch) -> None:
    """Review round 1, R1-2: a 401 on a BROKERED token whose re-resolve fails
    (owner went offline) records WHY, not a blanket "expired"."""
    calls = {"n": 0}

    def fake_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        calls["n"] += 1
        if fresh:
            raise code_credentials.CredentialError(
                "unusable",
                "Can't refresh \u2014 the GitHub login borrowed from studio-mac could not be "
                "reached; reconnect studio-mac, then refresh.",
                lender="studio-mac",
            )
        return code_credentials.Token(
            host=host, forge=forge, value="tok", source="brokered", lender="studio-mac"
        )

    async def unauthorized(ref, validators, token, *, stored=None, client=None):
        raise base.ForgeHTTPError("unauthorized", "summary", 401)

    monkeypatch.setattr(service, "resolve", fake_resolve)
    _patch_fetch(monkeypatch, unauthorized)
    await service.refresh_keys(tmp_path, [REF])
    view = service.view_for_ref(tmp_path, REF)
    assert view is not None and calls["n"] == 2
    assert "could not be reached; reconnect studio-mac" in view["link_only_reason"]
    assert "expired" not in view["link_only_reason"]


@pytest.mark.asyncio
async def test_a_lent_login_failure_carries_no_contradicting_sign_in_hint(
    tmp_path: Path, monkeypatch
) -> None:
    """QA round 1, Q1: the lent-login sentence names the remedy on the lender;
    the generic "sign in with the gh CLI" hint must not follow it."""

    def fake_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        raise code_credentials.CredentialError(
            "unusable",
            code_credentials.borrowed_expired_message("studio-mac"),
            lender="studio-mac",
        )

    monkeypatch.setattr(service, "resolve", fake_resolve)
    await service.refresh_keys(tmp_path, [REF])
    view = service.view_for_ref(tmp_path, REF)
    assert view is not None and "borrowed from studio-mac" in view["link_only_reason"]
    assert "link_only_hint" not in view
    row = service.view_row(ROW, cache.read_entry(tmp_path, REF))
    assert "link_only_hint" not in row


@pytest.mark.asyncio
async def test_a_local_login_failure_keeps_the_sign_in_hint(tmp_path: Path, monkeypatch) -> None:
    """The control for Q1: a device's OWN missing login still gets the hint,
    and a later local failure clears an earlier lent provenance."""
    lent = code_credentials.CredentialError(
        "unusable", code_credentials.borrowed_expired_message("studio-mac"), lender="studio-mac"
    )
    local = code_credentials.CredentialError(
        "absent", "Can't refresh \u2014 sign in with the gh CLI (`gh auth login`), then refresh."
    )
    errors = [lent, local]

    def fake_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        raise errors.pop(0)

    monkeypatch.setattr(service, "resolve", fake_resolve)
    # ``_fetch_one`` directly: the pass-level per-key backoff would (rightly)
    # skip the second attempt this test needs.
    await service._fetch_one(tmp_path, REF)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None and "lent_by" in entry
    await service._fetch_one(tmp_path, REF)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None and "lent_by" not in entry
    view = service.view_for_ref(tmp_path, REF)
    assert view is not None and "gh auth login" in view["link_only_reason"]
    assert view["link_only_hint"] == "Link only \u2014 sign in with the gh CLI to track this one."


# ---------------------------------------------------------------------------
# the read side
# ---------------------------------------------------------------------------


def test_view_row_merges_and_reports_staleness(tmp_path: Path) -> None:
    cache.write_entry(tmp_path, _entry(stale=True, refresh_error="refresh failed (503)"), ref=REF)
    merged = service.view_rows(tmp_path, [ROW])[0]
    assert merged["link_only"] is False
    assert merged["url"] == REF.url and merged["forge"] == "github"
    assert merged["summary"]["state"] == "open"
    assert merged["stale"] is True and merged["refresh_error"] == "refresh failed (503)"
    assert merged["fetch_state"] == "stale"
    # A link-only row keeps its reason and never draws a summary.
    other = service.view_rows(tmp_path, [LINK_ONLY_ROW])[0]
    assert other["link_only"] is True and other["summary"] is None
    assert "detect-and-link" in other["reason"]
    assert other["fetch_state"] == "untracked"


def test_lane_freshness_note_reads_the_parsed_state() -> None:
    entry = _entry()
    entry["lanes"] = [
        {
            "lane": "agent",
            "round": 2,
            "state": "clean",
            "state_copy": "clean",
            "freshness": "fresh",
            "reviewed_head": "9d29452",
        }
    ]
    note = service.lane_freshness_note(entry, "9d29452abcdef")
    assert note == "agent review r2 clean on 9d29452"
    entry["lanes"][0]["freshness"] = "stale"
    assert service.lane_freshness_note(entry, "9d29452abcdef") == (
        "agent review r2 clean, head 9d29452"
    )
    assert service.lane_freshness_note(None, "x") == ""


@pytest.mark.asyncio
async def test_show_fetches_when_missing_and_respects_cooling(tmp_path: Path, monkeypatch) -> None:
    calls = []

    async def fake_fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome({"summary": {"head_sha": "c" * 12, "title": "t"}})

    _patch_fetch(monkeypatch, fake_fetch)
    view = await service.show(tmp_path, REF)
    assert calls == [REF.key]
    assert view["link_only"] is False

    # Cooling refuses even an on-demand show: a rate-limited host must not be
    # hammered by a model's curiosity, and the stale answer is the honest one.
    cache.drop_entry(tmp_path, REF)
    cache.note_rate_limited(REF.host)
    calls.clear()
    view = await service.show(tmp_path, REF)
    assert calls == []
    assert view["link_only"] is True


# ---------------------------------------------------------------------------
# review round 1: F1/F2/F3/F4a/F6 — and the token-on-disk invariant (F5)
# ---------------------------------------------------------------------------


def _seed_index(tmp_path: Path, session_id: str = "s1") -> None:
    """An index with one row: ``mark_dirty(all_rows=True)`` is a no-op without rows."""
    from local_operator.code_requests.scan import Row, ScanResult

    assert ledger.write_index(tmp_path, session_id, ScanResult(rows=[Row(ref=REF)]))


@pytest.mark.asyncio
async def test_a_turn_end_all_mark_is_consumed_by_one_pass(tmp_path: Path, monkeypatch) -> None:
    """One mark, N passes: exactly one fetch — the QA round 1, Q2 loop, closed."""
    calls: list[str] = []

    async def fake_fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome(
            pieces={"summary": {"title": "t", "head_sha": "a" * 12}},
            not_modified={"comments", "ci"},
        )

    _patch_fetch(monkeypatch, fake_fetch)
    cache.write_entry(tmp_path, _entry(checked_ago=1.0), ref=REF)  # fresh within its TTL
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    for _ in range(3):
        await service.refresh_session(tmp_path, "s1", [ROW])
    assert calls == [REF.key], "only the first pass may refetch; the mark is consumed"
    assert not cache.dirty_path(tmp_path, "s1").exists()


@pytest.mark.asyncio
async def test_a_404_is_throttled_and_the_revision_does_not_move(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[str] = []
    touches: list[str] = []

    def spy(config_dir, session_id):
        touches.append(session_id)
        return True

    async def not_found(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        raise base.ForgeHTTPError("not_found", "summary", 404)

    _patch_fetch(monkeypatch, not_found)
    monkeypatch.setattr(ledger, "touch_index", spy)
    changed: list[bool] = []
    for _ in range(5):
        report = await service.refresh_session(tmp_path, "s1", [ROW])
        changed.append(bool(report.changed))
    assert calls == [REF.key], "five passes against a 404 make one call"
    assert changed == [True, False, False, False, False], (
        "the first failure is user-visible; identical repeats must not report changed "
        "(the feed revision is what a client's refetch loop keys on)"
    )
    # The index moved EXACTLY for the one changed pass (the per-ref fill plus
    # the settle, design §3) — identical repeats must not re-announce.
    assert touches == ["s1", "s1"]
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None and entry["refresh_error"] == "not found at the forge"
    assert entry["failure_kind"] == "not_found"  # recorded at the failure site
    assert isinstance(entry.get("checked_at"), (int, float))


@pytest.mark.asyncio
async def test_a_429_stops_the_rest_of_the_pass_and_holds_cooling(
    tmp_path: Path, monkeypatch
) -> None:
    refs = [_ref(f"https://github.com/o/r/pull/{n}") for n in (7, 8, 9)]
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        if len(calls) == 1:
            raise base.ForgeHTTPError("rate_limited", "summary", 429, retry_after=120.0)
        return _outcome(pieces={"summary": {"title": "t", "head_sha": "a" * 12}})

    _patch_fetch(monkeypatch, fetch)
    report = await service.refresh_keys(tmp_path, refs)
    assert calls == [refs[0].key], "after the 429 the same-host refs make zero calls"
    assert report.cooling.get("github.com") is not None
    assert cache.cooling_until("github.com") is not None


@pytest.mark.asyncio
async def test_show_honours_the_sessions_dirty_mark(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome(pieces={"summary": {"title": "new", "head_sha": "b" * 12}})

    _patch_fetch(monkeypatch, fetch)
    cache.write_entry(tmp_path, _entry(), ref=REF)  # fresh within its TTL
    await service.show(tmp_path, REF, session_id="s1")
    assert calls == [], "a fresh entry is served from cache"
    cache.mark_dirty(tmp_path, "s1", keys=[REF.key])
    await service.show(tmp_path, REF, session_id="s1")
    assert calls == [REF.key], "the session's own act marks the row it must re-read"
    assert not cache.dirty_path(tmp_path, "s1").exists(), "show consumed the key's mark"
    await service.show(tmp_path, REF, session_id="s1")
    assert calls == [REF.key], "and the mark does not keep re-firing"


@pytest.mark.asyncio
async def test_an_unknown_host_gets_no_token_and_makes_no_request(
    tmp_path: Path, monkeypatch
) -> None:
    """F1's repro: a faked store secret + an env token still resolve NOTHING for
    a host nobody is signed in to — and no adapter call is ever made."""
    from local_operator.code_requests import credentials as creds
    from local_operator.code_requests.adapters import gitlab as gitlab_module

    monkeypatch.setattr(service, "resolve", creds.resolve)  # undo the autouse dummy
    creds._reset_for_tests()
    monkeypatch.setattr(creds, "_find_glab", lambda home: None)
    monkeypatch.setattr(creds, "_store_secret", lambda config_dir: "store-secret-must-not-travel")
    monkeypatch.setenv("GITLAB_TOKEN", "env-token-must-not-travel")
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome()

    monkeypatch.setattr(gitlab_module.ADAPTER, "fetch", fetch)
    evil = _ref("https://evil.example.invalid/g/p/-/merge_requests/1")
    await service.refresh_keys(tmp_path, [evil])
    assert calls == [], "no request may be sent to a host with no usable login"
    entry = cache.read_entry(tmp_path, evil)
    assert entry is not None
    assert "sign in with the glab CLI" in str(entry.get("refresh_error") or "")


@pytest.mark.asyncio
async def test_no_token_reaches_the_disk_cache(tmp_path: Path, monkeypatch) -> None:
    """The token rides request headers, never the stored entry (F5's invariant)."""
    import httpx

    from local_operator.code_requests.adapters import github as gh_module

    real = gh_module.ADAPTER
    token = "tok-DISK-SECRET-123456"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/commits/" in path:
            return httpx.Response(200, json={"check_runs": [], "total_count": 0})
        if "/comments" in path or "/reviews" in path:
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json={
                "number": 7,
                "state": "open",
                "title": "t",
                "head": {"sha": "a" * 12, "ref": "x"},
                "base": {"ref": "main"},
                "user": {"login": "u"},
            },
        )

    transport = httpx.MockTransport(handler)

    class Proxy:
        kind = real.kind
        full = real.full
        pieces = real.pieces
        state = staticmethod(real.state)
        comments = staticmethod(real.comments)
        ci = staticmethod(real.ci)

        async def fetch(self, ref, validators, tok, *, stored=None, client=None):
            async with httpx.AsyncClient(transport=transport, timeout=5) as http:
                return await real.fetch(ref, validators, tok, stored=stored, client=http)

    monkeypatch.setattr(service, "adapter_for", lambda ref: Proxy())
    monkeypatch.setattr(
        service,
        "resolve",
        lambda host, forge, **kw: code_credentials.Token(
            host=host, forge=forge, value=token, source="test"
        ),
    )
    report = await service.refresh_keys(tmp_path, [REF])
    assert report.changed, "the fetch landed"
    blob = b"".join(path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())
    assert token.encode() not in blob
    assert b"authorization" not in blob.lower()


@pytest.mark.asyncio
async def test_a_transient_ci_error_keeps_the_last_known_ci_and_its_validator(
    tmp_path: Path, monkeypatch
) -> None:
    """F4c: after a CI blip the stored CI SURVIVES, pairs with its old ETag, and
    a later 304 leaves it in place — the stuck-unknown state cannot recur."""
    import httpx

    from local_operator.code_requests.adapters import github as gh_module

    real = gh_module.ADAPTER
    phase = {"fail_ci": False, "ci": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/commits/" in path:
            if phase["fail_ci"]:
                raise httpx.ConnectError("boom")
            phase["ci"] += 1
            if request.headers.get("if-none-match") == 'W/"ci-1"':
                return httpx.Response(304)
            return httpx.Response(
                200,
                json={
                    "check_runs": [{"name": "t", "status": "completed", "conclusion": "failure"}],
                    "total_count": 1,
                },
                headers={"ETag": 'W/"ci-1"'},
            )
        if "/comments" in path or "/reviews" in path:
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json={
                "number": 7,
                "state": "open",
                "title": "t",
                "head": {"sha": "a" * 12, "ref": "x"},
                "base": {"ref": "main"},
                "user": {"login": "u"},
            },
        )

    transport = httpx.MockTransport(handler)

    class Proxy:
        kind = real.kind
        full = real.full
        pieces = real.pieces
        state = staticmethod(real.state)
        comments = staticmethod(real.comments)
        ci = staticmethod(real.ci)

        async def fetch(self, ref, validators, tok, *, stored=None, client=None):
            async with httpx.AsyncClient(transport=transport, timeout=5) as http:
                return await real.fetch(ref, validators, tok, stored=stored, client=http)

    monkeypatch.setattr(service, "adapter_for", lambda ref: Proxy())
    await service.refresh_keys(tmp_path, [REF])
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    assert entry["ci"]["status"] == "failure"
    assert entry["validators"]["ci"]["etag"] == 'W/"ci-1"'

    phase["fail_ci"] = True
    cache._reset_for_tests()  # force the next read from disk; memory tiers cleared
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF], force=True)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    assert entry["stale"] is True
    assert entry["pieces"]["ci"], "the last known CI survived the transient failure"
    assert entry["validators"]["ci"]["etag"] == 'W/"ci-1"', "and its validator still pairs"

    phase["fail_ci"] = False
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF], force=True)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    assert entry["ci"]["status"] == "failure", "the 304 left the stored CI in place"


def test_the_row_carries_the_comment_count_under_the_ui_field_name() -> None:
    """QA round 1, Q7: the desktop row contract reads ``summary.comments``
    (``DesktopCodeRequestSummary.comments``); null, never a rendered 0."""
    raw = dict(ROW)
    entry = _entry()
    entry["comments_total"] = 6
    row = service.view_row(raw, entry)
    assert row["summary"]["comments"] == 6
    entry.pop("comments_total")
    assert service.view_row(raw, entry)["summary"]["comments"] is None


# ---------------------------------------------------------------------------
# cross-round findings X1 (fetch-time parse survives truncation), X3 (per-forge
# remedy copy)
# ---------------------------------------------------------------------------


def _long_convention_body() -> str:
    """#2106's real round-2 shape: header first, verdict at char ~6708 of ~6979."""
    header = (
        "### Agent review — round 2\n\n"
        "**Reviewer:** reviewer on a-model\n"
        "**Scope:** `main..9d29452abc123`\n\n"
    )
    filler = ("A remediation paragraph that speaks about many small details. " * 100) + "\n\n"
    tail = "**Verdict:** clean — merge-ready. All majors closed on the head above.\n"
    body = header + filler + tail
    assert len(body) > cache.COMMENT_BODY_MAX + 512, len(body)
    assert body.index("**Verdict:**") > cache.COMMENT_BODY_MAX, "the verdict sits past the cap"
    return body


@pytest.mark.asyncio
async def test_a_long_comments_verdict_survives_a_304_rebuild(tmp_path: Path, monkeypatch) -> None:
    """X1: parse at fetch time on the FULL body, replay on a non-refetching pass.

    Before the fix the second (all-304) pass re-parsed the stored, capped copy:
    the header survived but the verdict past 4 KiB was cut, so a lane the fetch
    read as ``clean`` degraded to ``unstated`` without any forge change.
    """
    import httpx

    from local_operator.code_requests.adapters import github as gh_module

    real = gh_module.ADAPTER
    body = _long_convention_body()
    count = {"fetches": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("if-none-match"):
            return httpx.Response(304)
        count["fetches"] += 1
        path = request.url.path
        if "/commits/" in path:
            return httpx.Response(200, json={"check_runs": [], "total_count": 0})
        if path.endswith("/issues/7/comments"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 42,
                        "body": body,
                        "created_at": "2026-10-02T01:00:00Z",
                        "html_url": "https://x/42",
                    }
                ],
                headers={"ETag": 'W/"c-1"'},
            )
        if path.endswith("/pulls/7/reviews"):
            return httpx.Response(200, json=[], headers={"ETag": 'W/"r-1"'})
        return httpx.Response(
            200,
            json={
                "number": 7,
                "state": "open",
                "title": "t",
                "head": {"sha": "9d29452abc123", "ref": "x"},
                "base": {"ref": "main"},
                "user": {"login": "u"},
            },
            headers={"ETag": 'W/"s-1"'},
        )

    transport = httpx.MockTransport(handler)

    class Proxy:
        kind = real.kind
        full = real.full
        pieces = real.pieces
        state = staticmethod(real.state)
        comments = staticmethod(real.comments)
        ci = staticmethod(real.ci)

        async def fetch(self, ref, validators, tok, *, stored=None, client=None):
            async with httpx.AsyncClient(transport=transport, timeout=5) as http:
                return await real.fetch(ref, validators, tok, stored=stored, client=http)

    monkeypatch.setattr(service, "adapter_for", lambda ref: Proxy())
    await service.refresh_keys(tmp_path, [REF])
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    lane = next(item for item in entry["lanes"] if item["lane"] == "agent")
    assert lane["state"] == "clean", lane
    # The stored body is still bounded; the parse is what survives whole.
    stored_body = str(entry["pieces"]["comments"][0]["body"])
    assert len(stored_body) <= cache.COMMENT_BODY_MAX + 32
    assert "[truncated]" in stored_body

    # Second pass: every piece answers 304 → the stored parse is replayed.
    cache._reset_for_tests()
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF], force=True)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    lane = next(item for item in entry["lanes"] if item["lane"] == "agent")
    assert (
        lane["state"] == "clean"
    ), "the verdict past the 4 KiB cap must not degrade on a 304 rebuild: " + str(lane)


def test_link_only_hints_name_the_right_cli_per_forge() -> None:
    """X3: gh for GitHub, glab for GitLab, tea for Gitea/Forgejo/Codeberg,
    and nothing CLI-specific for detect-and-link-only forges."""
    assert "gh CLI" in service.link_only_hint({"forge": "github", "host": "github.com"})
    assert "gh auth login --hostname ghe.corp" in service.link_only_hint(
        {"forge": "github", "host": "ghe.corp"}
    )
    assert "glab CLI" in service.link_only_hint({"forge": "gitlab", "host": "gitlab.com"})
    codeberg = service.link_only_hint({"forge": "gitea", "host": "codeberg.org"})
    assert "tea CLI" in codeberg and "gh" not in codeberg and "glab" not in codeberg
    assert codeberg == "Link only — sign in with the tea CLI to track this one."
    gitea_com = service.link_only_hint({"forge": "gitea", "host": "gitea.com"})
    assert gitea_com == "Link only — sign in with the tea CLI to track this one."
    self_hosted = service.link_only_hint({"forge": "gitea", "host": "git.corp.example"})
    assert "tea login add --url https://git.corp.example" in self_hosted
    bitbucket = service.link_only_hint({"forge": "bitbucket", "host": "bitbucket.org"})
    assert "gh" not in bitbucket and "glab" not in bitbucket and "tea" not in bitbucket
    assert "isn't tracked yet" in bitbucket
    unknown = service.link_only_hint(None)
    assert "isn't tracked yet" in unknown


def test_the_wire_row_carries_the_hint() -> None:
    raw = {
        "key": "bitbucket.org/o/r#3",
        "ref": {
            "key": "bitbucket.org/o/r#3",
            "forge": "bitbucket",
            "host": "bitbucket.org",
            "project": "o/r",
            "number": 3,
            "url": "https://bitbucket.org/o/r/pull-requests/3",
            "full": False,
            "reason": "Bitbucket is detect-and-link: the link opens, no state is fetched",
        },
        "relation": "mentioned",
        "relations": ["mentioned"],
    }
    row = service.view_row(raw, None)
    assert row["link_only"] is True
    assert row["link_only_hint"] == "Link only — this host isn't tracked yet."
    assert row["fetch_state"] == "untracked"


def test_view_row_merges_a_populated_gitea_cache_entry() -> None:
    raw = {
        "key": "codeberg.org/o/r#3",
        "ref": {
            "key": "codeberg.org/o/r#3",
            "forge": "gitea",
            "host": "codeberg.org",
            "project": "o/r",
            "number": 3,
            "url": "https://codeberg.org/o/r/pulls/3",
            "full": True,
        },
        "relation": "opened",
        "relations": ["opened"],
    }
    entry = {
        "pieces": {"summary": {"title": "feat: gitea support"}},
        "summary": {
            "state": "open",
            "draft": False,
            "title": "feat: gitea support",
            "head_sha": "deadbeef1234",
            "head_ref": "feat/gitea",
            "base_ref": "main",
            "author": "alice",
            "created_at": 1700000000.0,
            "updated_at": 1700001000.0,
        },
        "ci": {
            "status": "success",
            "passed": 2,
            "failed": 0,
            "skipped": 0,
            "neutral": 0,
            "pending": 0,
            "total": 2,
            "url": "https://codeberg.org/o/r/pulls/3",
        },
        "lanes": [{"lane": "agent", "state": "clean", "round": 1}],
        "comments_total": 3,
        "fetched_at": 1700001001.0,
        "stale": False,
        "refresh_error": None,
    }
    row = service.view_row(raw, entry)
    assert row["link_only"] is False
    assert row["fetch_state"] == "ready"
    assert row["forge"] == "gitea"
    assert row["summary"]["title"] == "feat: gitea support"
    assert row["summary"]["ci"]["status"] == "success"
    assert row["summary"]["comments"] == 3
    assert row["lanes"] == [{"lane": "agent", "state": "clean", "round": 1}]


# ---------------------------------------------------------------------------
# review round 2: N2 (mixed refetch keeps full-body parses), N3 (show vs the
# all-mark), N4 (all-mark survives unserviced rows), Q10 (the probe is
# reachable), Q13 (cooling state per row)
# ---------------------------------------------------------------------------


def _mixed_handler(calls: list[str], body: str, *, changing: str):
    """Phase 1 primes both pieces; phase 2 refetches ONLY ``changing``.

    The long convention comment (verdict near the end, past the 4 KiB cap)
    lives on the OTHER piece, which answers 304 in phase 2; the changing piece
    gains a body the parser ignores. The lane must stay decided by the long
    comment — the exact N2 shape, in both directions (reviews change while
    comments 304, and the reverse).
    """
    import httpx

    new_comment = {
        "id": 43,
        "body": "LGTM!",
        "created_at": "2026-10-03T00:00:00Z",
        "html_url": "u",
    }
    long_comment = {
        "id": 42,
        "body": body,
        "created_at": "2026-10-02T01:00:00Z",
        "html_url": "u",
    }
    piece_paths = {
        "comments": "/issues/7/comments",
        "reviews": "/pulls/7/reviews",
    }

    def piece_response(request: httpx.Request, piece: str, etag_in: str, etag_out: str):
        inm = request.headers.get("if-none-match")
        if piece == changing:
            if inm == etag_in:
                return httpx.Response(200, json=[new_comment], headers={"ETag": etag_out})
            if inm == etag_out:
                return httpx.Response(304)
            return httpx.Response(200, json=[], headers={"ETag": etag_in})
        if inm == etag_in:
            return httpx.Response(304)
        return httpx.Response(200, json=[long_comment], headers={"ETag": etag_in})

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append(path)
        if "/commits/" in path:
            return httpx.Response(200, json={"check_runs": [], "total_count": 0})
        for piece, suffix in piece_paths.items():
            if path.endswith(suffix):
                return piece_response(request, piece, f'W/"{piece[0]}-1"', f'W/"{piece[0]}-2"')
        return httpx.Response(
            200,
            json={
                "number": 7,
                "state": "open",
                "title": "t",
                "head": {"sha": "9d29452abc123", "ref": "x"},
                "base": {"ref": "main"},
                "user": {"login": "u"},
            },
            headers={"ETag": 'W/"s-1"'},
        )

    return handler


def _install_proxy(monkeypatch: pytest.MonkeyPatch, handler_factory) -> None:
    """Serve the REAL adapter through a MockTransport, nothing else faked."""
    import httpx

    from local_operator.code_requests.adapters import github as gh_module

    real = gh_module.ADAPTER

    class Proxy:
        kind = real.kind
        full = real.full
        pieces = real.pieces
        state = staticmethod(real.state)
        comments = staticmethod(real.comments)
        ci = staticmethod(real.ci)

        async def fetch(self, ref, validators, tok, *, stored=None, client=None):
            transport = httpx.MockTransport(handler_factory())
            async with httpx.AsyncClient(transport=transport, timeout=5) as http:
                return await real.fetch(ref, validators, tok, stored=stored, client=http)

    monkeypatch.setattr(service, "adapter_for", lambda ref: Proxy())


async def _mixed_lane(
    tmp_path: Path,
    monkeypatch,
    *,
    changing: str,
    body: str | None = None,
    expected: str = "clean",
) -> dict[str, Any]:
    body = body if body is not None else _long_convention_body()
    calls: list[str] = []
    _install_proxy(monkeypatch, lambda: _mixed_handler(calls, body, changing=changing))
    await service.refresh_keys(tmp_path, [REF])
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    lane = next(item for item in entry["lanes"] if item["lane"] == "agent")
    assert lane["state"] == expected, lane
    # Phase 2: only the ``changing`` piece refetches (the other answers 304).
    cache._reset_for_tests()
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF], force=True)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    return next(item for item in entry["lanes"] if item["lane"] == "agent")


@pytest.mark.asyncio
async def test_a_review_mixed_refresh_keeps_the_long_comments_verdict(
    tmp_path: Path, monkeypatch
) -> None:
    lane = await _mixed_lane(tmp_path, monkeypatch, changing="reviews")
    assert lane["state"] == "clean", "reviews changed while comments 304'd: " + str(lane)


@pytest.mark.asyncio
async def test_a_comments_mixed_refresh_keeps_the_long_reviews_verdict(
    tmp_path: Path, monkeypatch
) -> None:
    lane = await _mixed_lane(tmp_path, monkeypatch, changing="comments")
    assert lane["state"] == "clean", "comments changed while reviews 304'd: " + str(lane)


@pytest.mark.asyncio
async def test_show_ignores_the_sessions_all_mark(tmp_path: Path, monkeypatch) -> None:
    """N3: an unconsumed turn-end mark must not make every ``show`` refetch."""
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome(pieces={"summary": {"title": "new", "head_sha": "b" * 12}})

    _patch_fetch(monkeypatch, fetch)
    cache.write_entry(tmp_path, _entry(), ref=REF)  # fresh within its TTL
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    for _ in range(3):
        await service.show(tmp_path, REF, session_id="s1")
    assert calls == [], "the all mark is not the ref's own mark"
    assert cache.read_dirty(tmp_path, "s1")["all"] is True
    # The key's own mark still revalidates (F6, unchanged) and consumes itself.
    cache.mark_dirty(tmp_path, "s1", keys=[REF.key])
    await service.show(tmp_path, REF, session_id="s1")
    assert calls == [REF.key]
    assert cache.read_dirty(tmp_path, "s1")["all"] is True


@pytest.mark.asyncio
async def test_an_all_mark_survives_a_pass_that_skipped_a_cooling_host(
    tmp_path: Path, monkeypatch
) -> None:
    """N4: clearing ``all`` for rows the pass never serviced loses their revalidation."""
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome(pieces={"summary": {"title": "t", "head_sha": "a" * 12}})

    _patch_fetch(monkeypatch, fetch)
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    cache.note_rate_limited("github.com", retry_after=120.0)
    await service.refresh_session(tmp_path, "s1", [ROW])
    assert calls == [], "the cooling host is not called"
    assert cache.read_dirty(tmp_path, "s1")["all"] is True, "the mark was NOT serviced"
    # Once the window ends, the next pass services the row and consumes the mark.
    cache._reset_for_tests()
    await service.refresh_session(tmp_path, "s1", [ROW])
    assert calls == [REF.key]
    assert cache.read_dirty(tmp_path, "s1")["all"] is False


@pytest.mark.asyncio
async def test_probe_shorthand_reaches_the_adapter_without_a_full_ref(
    tmp_path: Path, monkeypatch
) -> None:
    """Q10: the advertised resolve works through the REAL lookup chain.

    No ``adapter_for`` patch anywhere: the probe takes its adapter from the
    forge registry (``forge_adapter``), because ``adapter_for`` refuses every
    unconfirmed ref by design and used to make this path unreachable.
    """
    import httpx

    from local_operator.code_requests.adapters import adapter_for
    from local_operator.code_requests.adapters import github as gh_module

    ref = parse_any("o/r#7")
    assert ref is not None and not ref.full
    assert adapter_for(ref) is None, "the fetch gate still refuses an unconfirmed ref"

    original = gh_module.GitHubAdapter.probe_pull
    seen: list[str] = []
    status = {"code": 200}

    async def probe(self, probe_ref, token, *, client=None):
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(f"{request.method} {request.url.path}")
            return httpx.Response(status["code"], json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5) as http:
            return await original(gh_module.ADAPTER, probe_ref, token, client=http)

    monkeypatch.setattr(gh_module.GitHubAdapter, "probe_pull", probe)
    try:
        verdict, promoted = await service.probe_shorthand(tmp_path, ref)
        assert verdict == "pull" and promoted is not None and promoted.full is True
        assert seen == ["GET /repos/o/r/pulls/7"]
        cache._reset_for_tests()
        credentials_reset()
        status["code"] = 404
        verdict, promoted = await service.probe_shorthand(tmp_path, ref)
        assert verdict == "issue" and promoted is None
        assert seen[-1] == "GET /repos/o/r/pulls/7"
    finally:
        monkeypatch.undo()


def credentials_reset() -> None:
    from local_operator.code_requests import credentials as creds

    creds._reset_for_tests()


def test_a_never_fetched_row_states_cooling_not_plain_link_only() -> None:
    """Q13: a tracked row on a cooling host must show the WAIT, not link-only."""
    raw = dict(ROW)
    cache.note_rate_limited("github.com", retry_after=120.0)
    try:
        row = service.view_row(raw, None)
        assert row["link_only"] is True
        assert row["fetch_state"] == "cooling"
        assert isinstance(row.get("cooling_until"), float)
        assert "cooling" in str(row.get("reason") or "")
        assert "sign in" not in str(row.get("reason") or "")
    finally:
        cache._reset_for_tests()
    row = service.view_row(raw, None)
    assert "cooling_until" not in row
    assert "reason" not in row
    # ... and a pending row carries no remedy at all (design §2).
    assert row["fetch_state"] == "pending"
    assert "link_only_hint" not in row


# ---------------------------------------------------------------------------
# final round: Q15 (tool surface parity), N5 (keys-scoped all-mark), N6
# (chained kick), N7 (ignored survives replays)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_show_never_fetched_carries_cooling_and_hint(tmp_path: Path) -> None:
    """Q15: the entry-less fallback is what a cooling/detect-and-link show hits."""
    cache.note_rate_limited("github.com", retry_after=120.0)
    try:
        view = await service.show(tmp_path, REF)
    finally:
        cache._reset_for_tests()
    assert view["link_only"] is True
    assert isinstance(view["cooling_until"], float)
    assert view["link_only_reason"] == f"cooling — {service.cooling_copy(view['cooling_until'])}"
    assert view["link_only_hint"] == "Link only — sign in with the gh CLI to track this one."
    assert view["fetch_state"] == "cooling"

    bitbucket = parse_any("https://bitbucket.org/o/r/pull-requests/3")
    assert bitbucket is not None
    plain = await service.show(tmp_path, bitbucket)
    assert plain["link_only"] is True
    assert "cooling_until" not in plain
    assert plain["link_only_hint"] == "Link only — this host isn't tracked yet."
    assert "detect-and-link" in str(plain["link_only_reason"])
    assert plain["fetch_state"] == "untracked"

    codeberg = parse_any("https://codeberg.org/o/r/pulls/3")
    assert codeberg is not None
    cache.note_rate_limited("codeberg.org", retry_after=120.0)
    try:
        cooled = await service.show(tmp_path, codeberg)
    finally:
        cache._reset_for_tests()
    assert cooled["link_only"] is True
    assert isinstance(cooled["cooling_until"], float)
    assert cooled["link_only_hint"] == "Link only — sign in with the tea CLI to track this one."
    assert cooled["fetch_state"] == "cooling"


@pytest.mark.asyncio
async def test_an_all_mark_survives_a_keys_scoped_pass(tmp_path: Path, monkeypatch) -> None:
    """N5: the acted kick's keys-scoped pass must not consume the turn-end mark."""
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        calls.append(ref.key)
        return _outcome(pieces={"summary": {"title": "t", "head_sha": "a" * 12}})

    _patch_fetch(monkeypatch, fetch)
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    await service.refresh_session(tmp_path, "s1", [ROW], keys=[REF.key])
    assert calls == [REF.key]
    assert (
        cache.read_dirty(tmp_path, "s1")["all"] is True
    ), "the filtered-out rows were not serviced"
    # The unfiltered pass covers whatever is left and consumes the mark.
    await service.refresh_session(tmp_path, "s1", [ROW])
    assert cache.read_dirty(tmp_path, "s1")["all"] is False


@pytest.mark.asyncio
async def test_a_joined_kick_is_chained_not_lost(tmp_path: Path, monkeypatch) -> None:
    """N6: a kick that joins an in-flight pass schedules a follow-on for its keys."""
    runs: list[list[str]] = []
    gate = asyncio.Event()

    async def slow(config_dir, session_id, rows, *, keys=None, force=False):
        runs.append(sorted(str(k) for k in (keys or ())))
        if len(runs) == 1:
            await gate.wait()
        return service.RefreshReport()

    monkeypatch.setattr(service, "refresh_session", slow)
    assert service.schedule_session_refresh(tmp_path, "s1", [], keys=["a"]) is True
    await asyncio.sleep(0)
    # Two kicked events join while the first pass is in flight: one follow-on
    # carries the UNION of their keys, and runs without any read.
    assert service.schedule_session_refresh(tmp_path, "s1", [], keys=["b"], chain=True) is True
    assert service.schedule_session_refresh(tmp_path, "s1", [], keys=["c"], chain=True) is True
    gate.set()
    for _ in range(200):
        if len(runs) == 2:
            break
        await asyncio.sleep(0.01)
    assert runs == [["a"], ["b", "c"]], runs


@pytest.mark.asyncio
async def test_the_ignored_list_survives_a_replay_only_rebuild(tmp_path: Path, monkeypatch) -> None:
    """N7: a 304-replayed piece contributes no fresh parse, so its ignored ids replay."""
    import httpx

    from local_operator.code_requests.adapters import github as gh_module

    real = gh_module.ADAPTER

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/commits/" in path:
            return httpx.Response(200, json={"check_runs": [], "total_count": 0})
        if path.endswith("/issues/7/comments"):
            return httpx.Response(200, json=[], headers={"ETag": 'W/"c-1"'})
        if path.endswith("/pulls/7/reviews"):
            if request.headers.get("if-none-match") == 'W/"r-1"':
                return httpx.Response(304)
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 43,
                        "body": "LGTM!",
                        "submitted_at": "2026-10-03T00:00:00Z",
                        "html_url": "u",
                    }
                ],
                headers={"ETag": 'W/"r-1"'},
            )
        return httpx.Response(
            200,
            json={
                "number": 7,
                "state": "open",
                "title": "t",
                "head": {"sha": "a" * 12, "ref": "x"},
                "base": {"ref": "main"},
                "user": {"login": "u"},
            },
        )

    transport = httpx.MockTransport(handler)

    class Proxy:
        kind = real.kind
        full = real.full
        pieces = real.pieces
        state = staticmethod(real.state)
        comments = staticmethod(real.comments)
        ci = staticmethod(real.ci)

        async def fetch(self, ref, validators, tok, *, stored=None, client=None):
            async with httpx.AsyncClient(transport=transport, timeout=5) as http:
                return await real.fetch(ref, validators, tok, stored=stored, client=http)

    monkeypatch.setattr(service, "adapter_for", lambda ref: Proxy())
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF])
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    assert entry["convention"]["ignored"]["reviews"] == ["review:43"]
    # A replay-only rebuild (everything 304s) keeps it.
    cache._reset_for_tests()
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF], force=True)
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    assert entry["convention"]["ignored"]["reviews"] == ["review:43"]


# ---------------------------------------------------------------------------
# a verdict the parser must see WHOLE: past the 4 KiB display cap AND past the
# parser's top-of-body field window — the shape of #2112's round-4 review
# ---------------------------------------------------------------------------


def _deep_verdict_body() -> str:
    """#2112's round-4 agent review, reshaped: 45 lines, verdict at char ~4450.

    Two independent bounds used to hide this verdict: the 4 KiB body cap on the
    stored copy (a replay that re-parsed the stored body lost it) and the
    parser's 40-line field window (the FULL body lost it too, so no amount of
    parsing-before-trimming alone made the lane read ``clean``). The helper
    asserts both preconditions so the tests below cannot silently weaken.
    """
    header = (
        "### Agent review — round 4\n\n"
        "Reviewer: reviewer on a-model\n"
        "Scope: `46b12d2ff9..039476dff3` (one commit)\n\n"
    )
    filler = "".join(
        f"- Finding {index}: a verification note that is long enough to matter. " + "x" * 40 + "\n"
        for index in range(42)
    )
    tail = "\n**Verdict: `clean` — no BLOCKER, no MAJOR — round 4 is TERMINAL on `039476dff3`.**\n"
    body = header + filler + tail
    verdict_at = body.index("**Verdict")
    assert verdict_at > cache.COMMENT_BODY_MAX, verdict_at
    verdict_line = len(body[:verdict_at].splitlines())
    assert verdict_line > 40, verdict_line  # rounds.FIELD_SCAN_LINES
    return body


async def _prime_deep_verdict(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    """One FIRST fetch through the real GitHub adapter; returns the agent lane."""
    body = _deep_verdict_body()
    _install_proxy(monkeypatch, lambda: _mixed_handler([], body, changing="reviews"))
    await service.refresh_keys(tmp_path, [REF])
    return _agent_lane(tmp_path)


def _agent_lane(tmp_path: Path) -> dict[str, Any]:
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    return next(item for item in entry["lanes"] if item["lane"] == "agent")


@pytest.mark.asyncio
async def test_a_deep_verdict_is_read_on_the_first_fetch(tmp_path: Path, monkeypatch) -> None:
    lane = await _prime_deep_verdict(tmp_path, monkeypatch)
    assert lane["state"] == "terminal", lane
    assert "TERMINAL" in lane["verdict"]
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    stored = str(entry["pieces"]["comments"][0]["body"])
    assert "[truncated]" in stored, "the stored copy IS capped; the parse must not depend on it"


@pytest.mark.asyncio
async def test_a_deep_verdict_survives_a_restart_disk_replay(tmp_path: Path, monkeypatch) -> None:
    """Process restart = empty memory tier, entry read back from disk."""
    await _prime_deep_verdict(tmp_path, monkeypatch)
    cache._reset_for_tests()
    assert _agent_lane(tmp_path)["state"] == "terminal"
    # ... and the row the UI draws is built from that same stored parse.
    entry = cache.read_entry(tmp_path, REF)
    row = service.view_row(ROW, entry)
    agent = next(item for item in row["lanes"] if item["lane"] == "agent")
    assert agent["state"] == "terminal", agent


@pytest.mark.asyncio
async def test_a_deep_verdict_survives_an_all_304_refresh(tmp_path: Path, monkeypatch) -> None:
    await _prime_deep_verdict(tmp_path, monkeypatch)
    cache._reset_for_tests()
    cache.clear_key_backoff(REF.key)
    await service.refresh_keys(tmp_path, [REF], force=True)
    assert _agent_lane(tmp_path)["state"] == "terminal"


@pytest.mark.asyncio
@pytest.mark.parametrize("changing", ["reviews", "comments"])
async def test_a_deep_verdict_survives_a_mixed_200_304_refresh(
    tmp_path: Path, monkeypatch, changing: str
) -> None:
    lane = await _mixed_lane(
        tmp_path, monkeypatch, changing=changing, body=_deep_verdict_body(), expected="terminal"
    )
    assert lane["state"] == "terminal", lane


def test_partial_refresh_only_upgrades_the_comment_piece_it_fetched():
    """A legacy review parse is not current just because comments refetched."""
    prior = _entry(
        validators={name: {"etag": name} for name in ("summary", "comments", "reviews")},
        convention={"pieces": {"comments": [], "reviews": []}},
    )
    assert set(service._validators_of(prior)) == {"summary"}
    rebuilt = service._build_entry(REF, prior, _outcome({"comments": []}), github.ADAPTER)
    assert set(service._validators_of(rebuilt)) == {"summary", "comments"}


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_parse", ["missing", "outdated"])
async def test_a_piece_without_a_current_parse_refetches_instead_of_reading_the_capped_copy(
    tmp_path: Path, monkeypatch, legacy_parse: str
) -> None:
    """The one rebuild path that DID parse a trimmed body.

    An entry with stored pieces but no ``convention`` (written before the
    fetch-time parse existed, or edited) used to answer 304 for a comment piece
    and then parse the capped copy it kept. The validators of such a piece must
    be dropped so the pass refetches it whole, ONCE: the refetch writes the parse,
    after which the pieces revalidate normally (no refetch loop; review F3).
    """
    import httpx

    body = _deep_verdict_body()
    if legacy_parse == "outdated":
        body = body.partition("**Verdict:")[0] + "APPROVED — TERMINAL\n"
    sent: list[tuple[str, bool]] = []  # (comment-piece path, carried If-None-Match)
    _COMMENTS_PATH, _REVIEWS_PATH = "/repos/o/r/issues/7/comments", "/repos/o/r/pulls/7/reviews"

    def factory():
        inner = _mixed_handler([], body, changing="reviews")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith(("/issues/7/comments", "/pulls/7/reviews")):
                sent.append((request.url.path, bool(request.headers.get("if-none-match"))))
            return inner(request)

        return handler

    _install_proxy(monkeypatch, factory)
    await service.refresh_keys(tmp_path, [REF])
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None
    if legacy_parse == "outdated":
        # Before #2358's sign-off was understood, even a full-body parse
        # persisted an unstated verdict. Neither a 304 nor the disk copy can fix it.
        assert "APPROVED" not in entry["pieces"]["comments"][0]["body"]
        entry["convention"].pop("versions", None)
        for item in (entry["lanes"][0], entry["convention"]["pieces"]["comments"][0]):
            item.update(verdict_class="unstated", verdict="")
        entry["lanes"][0]["state"] = "unstated"
    else:
        entry.pop("convention")
        entry["lanes"] = []
    cache.write_entry(tmp_path, entry, ref=REF)
    cache._reset_for_tests()
    if legacy_parse == "outdated":
        assert _agent_lane(tmp_path)["state"] == "unstated"

    async def forced_pass() -> list[tuple[str, bool]]:
        cache.clear_key_backoff(REF.key)
        sent.clear()
        await service.refresh_keys(tmp_path, [REF], force=True)
        return list(sent)

    # Pass 1: the legacy entry's validators are dropped -> unconditional GETs.
    first = await forced_pass()
    assert sorted(first) == [(_COMMENTS_PATH, False), (_REVIEWS_PATH, False)], first
    assert _agent_lane(tmp_path)["state"] == "terminal"
    # Passes 2 and 3: the parse is stored, so both pieces revalidate (304) again.
    for _ in range(2):
        later = await forced_pass()
        assert sorted(later) == [(_COMMENTS_PATH, True), (_REVIEWS_PATH, True)], later
        assert _agent_lane(tmp_path)["state"] == "terminal"


# ---------------------------------------------------------------------------
# per-item fetch state: pending (still loading) is NOT unauthenticated
# (operator defect; frozen design §2/§3/§8)
# ---------------------------------------------------------------------------


def test_a_never_fetched_row_is_pending_and_carries_no_remedy(tmp_path: Path) -> None:
    """THE defect pin: a fetchable row whose first read has not RESOLVED is
    ``pending`` and must carry no sign-in anywhere — not the per-forge hint,
    not a reason. This is the row that used to render the link-only remedy.
    """
    row = service.view_row(ROW, None)
    assert row["fetch_state"] == "pending"
    assert row["link_only"] is True
    assert row.get("link_only_hint") is None
    assert "reason" not in row
    dumped = json.dumps(row)
    assert "sign in" not in dumped and "Link only" not in dumped


@pytest.mark.asyncio
async def test_a_credential_absent_read_resolves_unauthenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half: when a read RESOLVES without a usable login, the row is
    ``unauthenticated`` and its reason IS the credential sentence — the one
    no-data state (with cooling) whose remedy is a sign-in."""

    def raising_resolve(host, forge, *, home=None, config_dir=None, fresh=False):
        raise code_credentials.CredentialError(
            "absent", "no credential for github.com — sign in with the gh CLI"
        )

    monkeypatch.setattr(service, "resolve", raising_resolve)
    report = await service.refresh_keys(tmp_path, [REF])
    assert report.changed == [REF.key]
    entry = cache.read_entry(tmp_path, REF)
    assert entry is not None and entry["failure_kind"] == "credential"
    row = service.view_rows(tmp_path, [ROW])[0]
    assert row["fetch_state"] == "unauthenticated"
    assert row["link_only"] is True
    assert "sign in" in row["reason"]
    assert row["link_only_hint"] == "Link only — sign in with the gh CLI to track this one."


def test_a_resolved_failure_classifies_by_its_recorded_kind(tmp_path: Path) -> None:
    """Rules 6/7: the KIND decides, never the copy. Only a credential failure
    may show a sign-in; every other no-data failure is ``failed``."""
    for kind, expected in (
        ("credential", service.FETCH_UNAUTH),
        ("network", service.FETCH_FAILED),
        ("server", service.FETCH_FAILED),
        ("not_found", service.FETCH_FAILED),
        ("http", service.FETCH_FAILED),
    ):
        entry = _entry(pieces={}, stale=True, refresh_error=f"{kind} message", failure_kind=kind)
        assert service.view_row(ROW, entry)["fetch_state"] == expected, kind
    # The 503 shape the service writes: failed, never unauthenticated.
    row = service.view_row(
        ROW,
        _entry(
            pieces={},
            stale=True,
            refresh_error="refresh failed (server 503); keeping the last known data",
            failure_kind="server",
        ),
    )
    assert row["fetch_state"] == "failed"
    assert row["fetch_state"] != "unauthenticated"
    assert "sign in" not in str(row.get("reason") or "")


#: Every message shape the credential resolver can store (``credentials.py``:
#: the two gh refusals, the glab refusal, the gh/glab spawn failure, the
#: per-host remedy form, the unreachable detect-and-link refusal) plus the 401
#: path's ``_REJECTED``. The spawn failure does NOT say "sign in" — the gap
#: agent review round 1 (F1) closed in the marker set.
_LEGACY_CREDENTIAL_MESSAGES = (
    "Can't refresh — sign in with the gh CLI (`gh auth login`), then refresh.",
    "Can't refresh — the gh CLI login could not be read on this device; "
    "sign in again with `gh auth login`, then refresh.",
    "Can't refresh — sign in with the glab CLI (`glab auth login`), then refresh.",
    "Can't refresh — the gitlab CLI could not be asked (TimeoutExpired).",
    "Can't refresh — sign in with the glab CLI (`glab auth login --hostname "
    "gitlab.example`), then refresh.",
    "credential rejected — sign in again with gh/glab, then refresh",
    "no credential path exists for gitea (detect-and-link host)",
)

#: The non-credential shapes ``_handle_fetch_error`` can store: none may match
#: a legacy credential marker.
_LEGACY_OTHER_MESSAGES = (
    "refresh failed (server 503); keeping the last known data",
    "refresh failed (network); keeping the last known data",
    "not found at the forge",
    "refresh failed (HTTP 500)",
)


def test_a_legacy_entry_falls_back_to_its_message_for_the_kind(tmp_path: Path) -> None:
    """Entries written before ``failure_kind``: the message is the only signal.
    EVERY credential message the resolver can store (plus the 401 path's
    ``_REJECTED``) classifies as credential — including the gh/glab spawn
    failure, which does not say "sign in" (agent review round 1, F1) — and no
    non-credential failure message may. The fallback is bounded to those
    entries and disappears as they revalidate."""
    for message in _LEGACY_CREDENTIAL_MESSAGES:
        legacy = _entry(pieces={}, stale=True, refresh_error=message)
        assert "failure_kind" not in legacy
        assert service.view_row(ROW, legacy)["fetch_state"] == "unauthenticated", message
    for message in _LEGACY_OTHER_MESSAGES:
        legacy = _entry(pieces={}, stale=True, refresh_error=message)
        assert "failure_kind" not in legacy
        assert service.view_row(ROW, legacy)["fetch_state"] == "failed", message
    # F1's repro, both ways: a pre-upgrade entry (no kind) and a post-upgrade
    # write of the SAME spawn failure (kind recorded) must agree on the state.
    spawned = "Can't refresh — the gitlab CLI could not be asked (TimeoutExpired)."
    with_kind = _entry(pieces={}, stale=True, refresh_error=spawned, failure_kind="credential")
    assert service.view_row(ROW, with_kind)["fetch_state"] == "unauthenticated"


def test_a_successful_fetch_clears_the_failure_kind(tmp_path: Path) -> None:
    """A success writes ``failure_kind: None`` beside the cleared error, so a
    stale kind never outlives its message."""
    prior = _entry(
        pieces={}, stale=True, refresh_error="refresh failed (server 503)", failure_kind="server"
    )
    outcome = _outcome(
        pieces={"summary": {"raw_state": "open", "title": "t", "head_sha": "a" * 12}}
    )
    entry = service._build_entry(REF, prior, outcome, github.ADAPTER)
    assert entry["failure_kind"] is None
    assert entry["refresh_error"] is None and entry["stale"] is False


def test_cooling_does_not_override_data_or_a_resolved_failure(tmp_path: Path) -> None:
    """Rules 3/8 precedence: cooling is about the HOST, never about flipping a
    resolved row. Data wins; a recorded failure outranks the wait copy."""
    cache.write_entry(tmp_path, _entry(), ref=REF)
    cache.note_rate_limited("github.com", retry_after=120.0)
    try:
        ready_row = service.view_rows(tmp_path, [ROW])[0]
        assert ready_row["fetch_state"] == "ready"

        failed = _entry(
            pieces={}, stale=True, refresh_error="refresh failed (network)", failure_kind="network"
        )
        assert service.view_row(ROW, failed)["fetch_state"] == "failed"

        unauth = _entry(
            pieces={},
            stale=True,
            refresh_error="credential rejected — sign in again",
            failure_kind="credential",
        )
        assert service.view_row(ROW, unauth)["fetch_state"] == "unauthenticated"
    finally:
        cache._reset_for_tests()


@pytest.mark.asyncio
async def test_refresh_keys_calls_on_changed_once_per_changed_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design §3: one callback per CHANGED ref; a 304 changes nothing and a
    pass whose refs are all throttled calls nothing."""
    ref2 = _ref("https://github.com/o/r/pull/8")
    calls: list[str] = []

    async def fetch(ref, validators, token, *, stored=None, client=None):
        if ref.key == REF.key:
            return _outcome(pieces={"summary": {"title": "t", "head_sha": "a" * 12}})
        return _outcome(not_modified={"summary"})

    async def on_changed(key: str) -> None:
        calls.append(key)

    _patch_fetch(monkeypatch, fetch)
    report = await service.refresh_keys(tmp_path, [REF, ref2], on_changed=on_changed)
    assert report.changed == [REF.key]
    assert calls == [REF.key]

    # A pass where every ref is under per-key backoff makes no call at all.
    calls.clear()
    cache.note_key_failure(REF.key)
    cache.note_key_failure(ref2.key)
    again = await service.refresh_keys(tmp_path, [REF, ref2], on_changed=on_changed)
    assert again.changed == [] and calls == []


@pytest.mark.asyncio
async def test_a_session_pass_touches_the_index_per_changed_ref_and_settles_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design §3: each changed ref announces itself WHILE the pass runs (the
    feed's progressive fill), and the end-of-pass touch still settles it. A
    pass that selects nothing touches nothing."""
    ref2 = _ref("https://github.com/o/r/pull/8")
    row2 = {
        "key": ref2.key,
        "ref": ref2.to_payload(),
        "relation": "mentioned",
        "relations": ["mentioned"],
    }
    touches: list[str] = []

    def spy(config_dir, session_id):
        touches.append(session_id)
        return True

    async def fetch(ref, validators, token, *, stored=None, client=None):
        return _outcome(pieces={"summary": {"title": "t", "head_sha": "a" * 12}})

    _patch_fetch(monkeypatch, fetch)
    monkeypatch.setattr(ledger, "touch_index", spy)
    report = await service.refresh_session(tmp_path, "s1", [ROW, row2])
    assert report.changed == [REF.key, ref2.key]
    assert touches == ["s1", "s1", "s1"], "per changed ref, then the settle"

    # A second pass has nothing eligible (both entries fresh, no marks left).
    touches.clear()
    again = await service.refresh_session(tmp_path, "s1", [ROW, row2])
    assert again.changed == []
    assert touches == [], "a no-op pass touches nothing"


def test_touch_index_is_strictly_monotone_inside_one_millisecond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design §3: two touches inside one millisecond (a fast multi-ref pass)
    must produce two DISTINCT revisions — the client dedupes frames by
    ``(sessionId, revision)`` and an equal revision swallows the fill frame.
    Frozen clock: the collision branch is the worst case, not an accident."""
    _seed_index(tmp_path)
    frozen = time.time()
    monkeypatch.setattr(ledger.time, "time", lambda: frozen)
    assert ledger.touch_index(tmp_path, "s1") is True
    index = ledger.read_index(tmp_path, "s1")
    assert index is not None
    first = index["updated_at"]
    assert ledger.touch_index(tmp_path, "s1") is True
    index = ledger.read_index(tmp_path, "s1")
    assert index is not None
    second = index["updated_at"]
    assert second > first, "two touches inside one millisecond must not share a revision"
    # The client's currency is the revision in ms (route ``_revision``): it
    # must move too, or the frame dedupe swallows the second touch.
    assert int(second * 1000) > int(first * 1000)


# ---------------------------------------------------------------------------
# body_excerpt projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   \n\t  ", 123, ["text"], {"body": "x"}])
def test_body_excerpt_returns_none_for_non_string_or_blank(raw: Any) -> None:
    assert service._body_excerpt(raw) is None


def test_body_excerpt_strips_html_comments_and_comment_only_becomes_none() -> None:
    only_comments = "<!-- PR template\nmultiline instructions\n-->\n  <!-- another -->  "
    assert service._body_excerpt(only_comments) is None

    with_template = (
        "<!-- Describe your changes below.\nDo not leave blank. -->\n"
        "Fixes the reconnect backoff timer.\n"
        "<!-- Checklist follows -->"
    )
    assert service._body_excerpt(with_template) == "Fixes the reconnect backoff timer."


def test_body_excerpt_strips_fenced_code_blocks_images_and_html_tags() -> None:
    raw = (
        "Adds retry jitter.\n\n"
        "```python\n"
        "def backoff(n):\n"
        "    return 2 ** n\n"
        "```\n\n"
        "~~~bash\n"
        "echo ignored\n"
        "~~~\n\n"
        "![screenshot](https://example.com/screen.png)\n"
        "[![badge](https://example.com/ci.svg)](https://example.com/builds/1)\n"
        "<details><summary>Logs</summary><br/>See attached output.</details>\n"
    )
    assert service._body_excerpt(raw) == "Adds retry jitter. Logs See attached output."


def test_body_excerpt_unwraps_links_and_cleans_markdown_syntax() -> None:
    raw = (
        "## Summary\n"
        "> > Quoted **important** context with __emphasis__ and ~~old~~ `body_excerpt`\n"
        "- [x] Ship [the docs](https://example.com/docs)\n"
        "- [ ] Follow up on #1234\n"
        "* Bullet star\n"
        "- Bullet dash\n"
        "+ Bullet plus\n"
        "1. Numbered step\n"
    )
    assert service._body_excerpt(raw) == (
        "Summary Quoted important context with emphasis and old body_excerpt "
        "Ship the docs Follow up on #1234 Bullet star Bullet dash Bullet plus Numbered step"
    )


def test_body_excerpt_collapses_whitespace_and_respects_exact_boundary() -> None:
    exact = "a" * 320
    assert service._body_excerpt(f"  \n\t{exact}\n  ") == exact

    # 321 chars across words truncates at the last word boundary <= 319 and
    # strips trailing punctuation before appending U+2026.
    words = " ".join(f"word{i:03d}" for i in range(60))
    assert len(words) > 320
    excerpt = service._body_excerpt(words)
    assert excerpt is not None
    assert excerpt.endswith("\u2026")
    assert len(excerpt) <= 320
    # Must not cut mid-word: the token before "…" is a full wordNNN.
    assert excerpt[:-1].split()[-1].startswith("word")
    assert len(excerpt[:-1].split()[-1]) == 7

    # Trailing punctuation before the word boundary is stripped before "…".
    punct = ("alpha beta, " * 30).strip()
    punct_excerpt = service._body_excerpt(punct, max_chars=25)
    assert punct_excerpt is not None
    assert len(punct_excerpt) <= 25
    assert punct_excerpt.endswith("\u2026")
    assert not punct_excerpt[:-1].endswith((",", " "))


def test_body_excerpt_hard_cuts_single_giant_token_safely() -> None:
    giant = "x" * 500
    excerpt = service._body_excerpt(giant)
    assert excerpt is not None
    assert len(excerpt) == 320
    assert excerpt == ("x" * 319) + "\u2026"

    # A tiny prefix followed by a giant token also hard-cuts instead of
    # collapsing to a 2-character excerpt.
    prefixed = "hi " + ("y" * 500)
    prefixed_excerpt = service._body_excerpt(prefixed)
    assert prefixed_excerpt is not None
    assert len(prefixed_excerpt) == 320
    assert prefixed_excerpt.startswith("hi yyy")
    assert prefixed_excerpt.endswith("\u2026")


def test_view_row_projects_body_excerpt_without_leaking_raw_body() -> None:
    raw_body = (
        "<!-- template -->\n"
        "## What changed\n"
        "Project `body_excerpt` from cached [PR bodies](https://example.com/pr).\n"
    )
    entry = _entry(
        summary={
            "state": "open",
            "draft": False,
            "title": "Add excerpt",
            "head_sha": "a" * 12,
            "head_ref": "feat/excerpt",
            "base_ref": "main",
            "author": "octocat",
            "created_at": 1759366800.0,
            "updated_at": 1759366900.0,
            "body": raw_body,
        }
    )
    row = service.view_row(ROW, entry)
    assert row["summary"] is not None
    assert row["summary"]["body_excerpt"] == (
        "What changed Project body_excerpt from cached PR bodies."
    )
    assert "body" not in row["summary"]

    # Absent or empty body projects body_excerpt=None and still omits raw body.
    for body_case in ({}, {"body": ""}, {"body": "<!-- only comment -->"}):
        minimal = _entry(summary={"state": "open", "head_sha": "a" * 12, **body_case})
        empty_row = service.view_row(ROW, minimal)
        assert empty_row["summary"] is not None
        assert empty_row["summary"]["body_excerpt"] is None
        assert "body" not in empty_row["summary"]


@pytest.mark.parametrize(
    ("label", "payload", "expected"),
    [
        ("backticks-120k", "`" * 120_000, None),
        ("unclosed-html-comments", "<!-- " * 25_000, None),
        ("unclosed-md-images", "![alt" * 25_000, "bounded"),
        ("unclosed-md-links", "[text" * 25_000, "bounded"),
        ("unclosed-link-parens", "[a](" * 30_000, "bounded"),
        ("unclosed-html-tags", "<div " * 25_000, "bounded"),
        ("unclosed-link-parens-with-tail", ("[a](" * 30_000) + ")", "bounded"),
        ("unclosed-links-with-tail", ("[text" * 25_000) + "](https://example.com)", "bounded"),
        ("thematic-break-nonmatch", ("-" * 120_000) + "a", "bounded"),
    ],
)
def test_body_excerpt_adversarial_inputs_run_in_linear_time(
    label: str, payload: str, expected: str | None
) -> None:
    """R1-1 / Q1: untrusted >100 KB adversarial PR bodies must never trigger ReDoS."""
    start = time.perf_counter()
    result = service._body_excerpt(payload)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"{label} took {elapsed:.3f}s (expected linear < 0.5s)"
    if expected is None:
        assert result is None
    else:
        assert isinstance(result, str)
        assert len(result) <= service.BODY_EXCERPT_MAX_CHARS


def test_body_excerpt_preserves_prose_after_large_template_comment() -> None:
    """A 150 KB HTML comment template before real prose must not truncate the prose away."""
    raw = f"<!-- {'template instructions ' * 7_000}-->\nFixes the reconnect loop."
    start = time.perf_counter()
    result = service._body_excerpt(raw)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5
    assert result == "Fixes the reconnect loop."


def test_body_excerpt_commonmark_fences_preserve_intervening_prose_and_inline_spans() -> None:
    """R1-2 / Q2: literal triple backticks inside a code block must not close it early,
    inline triple-backtick spans must survive, and longer fences must hold shorter ones."""
    raw = (
        "Intro prose.\n\n"
        "```python\n"
        's = "```"\n'
        "print(s)\n"
        "```\n\n"
        "Important prose between two code blocks.\n\n"
        "```python\n"
        "second_block()\n"
        "```\n\n"
        "````markdown\n"
        "```python\n"
        "nested_fence_example()\n"
        "```\n"
        "````\n\n"
        "Inline ```code span``` stays visible.\n"
        "```leading-inline``` also stays visible.\n"
    )
    assert service._body_excerpt(raw) == (
        "Intro prose. Important prose between two code blocks. "
        "Inline code span stays visible. leading-inline also stays visible."
    )


def test_body_excerpt_discards_unclosed_comments_and_unclosed_fences() -> None:
    """R1-1 / R1-2 / Q2: unclosed comments and unclosed code fences discard cleanly to EOF."""
    assert service._body_excerpt("Lead summary.\n<!-- unclosed template\nsecret") == "Lead summary."
    assert service._body_excerpt("<!-- unclosed comment only") is None

    assert service._body_excerpt("Before fence.\n```python\nleaked_code()\n") == "Before fence."
    assert service._body_excerpt("~~~bash\nunclosed tilde fence\n") is None


def test_body_excerpt_unwraps_links_with_balanced_parentheses() -> None:
    """Q2: Wikipedia-style balanced parentheses inside URLs must not leave a stray ')'."""
    raw = (
        "See [Foo](https://en.wikipedia.org/wiki/Foo_(bar)) and "
        "[Nested](https://example.com/a_(b_(c))) plus "
        "[![badge](https://example.com/ci_(v1).svg)](https://example.com/runs/1_(final))."
    )
    assert service._body_excerpt(raw) == "See Foo and Nested plus ."


def test_body_excerpt_strips_horizontal_rules() -> None:
    """R1-3: standalone thematic break lines (---, ***, ___) must not leak stray punctuation."""
    raw = (
        "First section.\n"
        "---\n"
        "Second section.\n"
        "  * * *  \n"
        "Third section.\n"
        "___\n"
        "> ---\n"
        "Inline a --- b stays.\n"
    )
    assert (
        service._body_excerpt(raw)
        == "First section. Second section. Third section. Inline a --- b stays."
    )
    assert service._body_excerpt("---\n***\n___\n") is None


def test_body_excerpt_max_chars_and_all_punctuation_edges() -> None:
    """R1-4: cover max_chars <= 0, max_chars == 1, and all-punctuation truncation fallback."""
    assert service._body_excerpt("hello world", max_chars=0) is None
    assert service._body_excerpt("hello world", max_chars=-5) is None
    assert service._body_excerpt("hello world", max_chars=1) == "\u2026"
    assert service._body_excerpt("a", max_chars=1) == "a"

    # When rstrip(_TRAILING_PUNCT) empties the candidate prefix, fall back to
    # the hard slice so we never emit a bare ellipsis for non-empty text.
    punct_words = service._body_excerpt(",,,, ,,,, ,,,,", max_chars=8)
    assert punct_words == ",,,, ,,\u2026"
    assert len(punct_words) == 8

    punct_solid = service._body_excerpt("..........", max_chars=5)
    assert punct_solid == "....\u2026"
    assert len(punct_solid) == 5
