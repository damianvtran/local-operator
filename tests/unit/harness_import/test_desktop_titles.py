"""Synthetic sidebar records enrich existing conversations, never authorize them."""

from __future__ import annotations

import base64
import io
import json
import os

import pytest

from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import claude, claude_desktop, grokbot
from local_operator.harness_import.types import ImportRequest, SourceSession
from local_operator.resume import write_session_title

_SID = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1"
_OTHER = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee2"
_LOCAL = f"local_{_OTHER}"
_ACCOUNT = "sand.client.slice.account.grok%7Cuser_synthetic"
_PROMPT = "First line of a synthetic prompt"


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return path


def _claude(home, *, custom=None):
    path = home / ".claude" / "projects" / "sample" / f"{_SID}.jsonl"
    records = [
        {"type": "user", "uuid": "u", "message": {"role": "user", "content": _PROMPT}},
        {"type": "ai-title", "aiTitle": "Older AI title"},
    ]
    if custom:
        records.append({"type": "custom-title", "customTitle": custom})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(dict(row, sessionId=_SID)) + "\n" for row in records))
    return path


def _desktop(home, title, **overrides):
    directory = home / "Library/Application Support/Claude/claude-code-sessions" / _SID / _OTHER
    data = dict(sessionId=_LOCAL, cliSessionId=_SID, title=title, titleSource="user")
    return _write(directory / f"{_LOCAL}.json", {**data, **overrides})


def _blob(directory, key, value, version=1):
    name = base64.b32encode(key.encode()).decode().lower().rstrip("=") + ".blob"
    return _write(directory / name, {"schemaVersion": version, "value": value})


def _replica(directory, account=_ACCOUNT, bot=_SID):
    entry = dict(id="u", kind="message", role="user", content=_PROMPT, timestampMs=2000)
    return _blob(directory, f"{account}.transcript.replicas.{bot}", {"entries": [entry]})


def _roster(directory, rows, account=_ACCOUNT, version=1):
    return _blob(directory, f"{account}.roster.last-roster", {"rows": rows}, version)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["claude", "grokbot"])
async def test_sidebar_renames_refresh_without_changing_identity(isolated, source):
    home, config = isolated
    inbox = config / "imports/inbox/grokbot"
    body = _claude(home) if source == "claude" else _replica(inbox)
    original = body.read_bytes()

    def name(title):
        if source == "claude":
            return _desktop(home, title)
        return _roster(inbox, [{"id": _SID, "name": title, "title": "Not the Bot name"}])

    metadata = name("🪐 Orbit planning")
    service = HarnessImportService(config)
    (cold,) = (await service.browse_page(source)).sessions
    assert cold.display_title == "🪐 Orbit planning"
    name("🪐 Orbit review")
    (warm,) = (await service.browse_page(source, query="orbit review")).sessions
    assert warm.source_id == cold.source_id and warm.snapshot_digest == cold.snapshot_digest
    (checked,), complete = await service.resolve_sessions(source, [warm.source_id])
    assert complete and checked.display_title == warm.display_title
    assert not (await service.browse_page(source, query="Orbit planning")).sessions
    (listed,) = await service.list_sessions(source)
    assert listed.display_title == warm.display_title == "🪐 Orbit review"
    request = ImportRequest(session_ids={source: [warm.source_id]}, include_memory=False)
    preview = await service.preview(request)
    assert preview.sessions[0]["title"] == warm.display_title
    assert "sidebar_title" not in preview.sessions[0]
    (result,) = (await service.import_sessions(request)).sessions
    assert result.outcome == "imported"
    target = config / "sessions" / result.target_session_id
    saved = json.loads((target / "title.json").read_text())
    assert saved["text"] == warm.display_title
    assert saved["user_set"] is (source == "claude")
    write_session_title(target, "Local rename", user_set=True, past_names=[])
    name("Updated in desktop")
    (again,) = (await service.import_sessions(request)).sessions
    assert again.outcome == "skipped_already_imported"
    assert json.loads((target / "title.json").read_text())["text"] == "Local rename"
    assert body.read_bytes() == original
    metadata.unlink()
    (restored,) = (await service.browse_page(source)).sessions
    assert restored.display_title == ("Older AI title" if source == "claude" else _PROMPT)


@pytest.mark.asyncio
async def test_claude_history_can_gain_a_label_but_not_a_body(isolated):
    home, config = isolated
    desktop = _desktop(home, "Budget\nreview", titleSource="auto")
    before = desktop.read_bytes(), desktop.stat().st_mtime_ns
    service = HarnessImportService(config)
    assert not (await service.browse_page("claude")).sessions
    _write(home / ".claude/history.jsonl", dict(sessionId=_SID, display=_PROMPT, timestamp=2000))
    (row,) = (await service.browse_page("claude", query="budget review", limit=1)).sessions
    assert row.source_id == _SID and not row.sidebar_title_user_set
    request = ImportRequest(session_ids={"claude": [_SID]}, include_memory=False)
    (preview,) = (await service.preview(request)).sessions
    assert preview["title"] == "Budget review" and preview["availability"] == "metadata_only"
    (result,) = (await service.import_sessions(request)).sessions
    assert result.outcome == "metadata_only" and not result.target_session_id
    assert before == (desktop.read_bytes(), desktop.stat().st_mtime_ns)


def test_claude_only_joins_unique_cli_id_and_local_stem(isolated, monkeypatch):
    home, _ = isolated
    _claude(home)
    desktop = _desktop(home, "Wrong local ID", sessionId=f"local_{_SID}")
    adapter = claude.ClaudeAdapter()

    def title():
        (row,) = adapter.browse_page(limit=1).sessions
        return row.display_title

    assert title() == "Older AI title"
    _desktop(home, "Unrelated", cliSessionId=_OTHER)
    assert title() == "Older AI title"
    _desktop(home, "Verified", titleSource="tool")
    assert title() == "Verified"
    duplicate = desktop.with_name(f"local_{_SID}.json")
    _write(duplicate, dict(sessionId=duplicate.stem, cliSessionId=_SID, title="Other account"))
    assert title() == "Older AI title"
    duplicate.unlink()
    _claude(home, custom="Named in CLI")
    assert title() == "Named in CLI"
    assert not adapter.resolve_sessions([_SID])[0].sidebar_title
    alternate = home / "alternate"
    _claude(alternate)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(alternate / ".claude"))
    assert title() == "Older AI title"


def test_claude_browse_decodes_only_needed_or_changed_metadata(isolated, monkeypatch):
    home, _ = isolated
    _claude(home)
    desktop = _desktop(home, "Orbit one", events=[{"text": "private payload"}])
    unrelated = desktop.with_name(f"local_{_SID}.json")
    _write(
        unrelated,
        dict(
            sessionId=unrelated.stem,
            cliSessionId=_OTHER,
            title="Unrelated",
            events=[{"text": "x" * io.DEFAULT_BUFFER_SIZE}],
        ),
    )
    adapter = claude.ClaudeAdapter()
    decoded = []
    original = claude_desktop._unique

    def watch(items):
        data = original(items)
        if "cliSessionId" in data:
            decoded.append(data["cliSessionId"])
        return data

    monkeypatch.setattr(claude_desktop, "_unique", watch)
    assert adapter.browse_page(limit=50).sessions[0].display_title == "Orbit one"
    assert decoded == [_SID]
    assert "private payload" not in repr(adapter._desktop_titles)
    assert adapter.browse_page(query="orbit").sessions[0].display_title == "Orbit one"
    assert decoded == [_SID]
    # A prior negative hint is not a validated title. A new transcript can
    # claim it without a metadata change; the full JSON must still be checked.
    _write(home / ".claude/history.jsonl", dict(sessionId=_OTHER, display=_PROMPT, timestamp=1))
    assert adapter.browse_page(query="unrelated").sessions[0].source_id == _OTHER
    assert decoded == [_SID, _OTHER]
    before = desktop.stat()
    _desktop(home, "Orbit two", events=[{"text": "private payload"}])
    os.utime(desktop, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert adapter.browse_page(query="orbit two").sessions[0].source_id == _SID
    assert decoded == [_SID, _OTHER, _SID]
    assert "Orbit one" not in repr(adapter._desktop_titles)
    desktop.unlink()
    assert not adapter.browse_page(query="orbit").sessions
    assert "Orbit two" not in repr(adapter._desktop_titles)


def test_claude_hints_cannot_authorize_or_hide_a_duplicate(isolated):
    home, _ = isolated
    _claude(home)
    desktop = _desktop(home, "Verified")
    adapter = claude.ClaudeAdapter()

    def title():
        return adapter.browse_page(limit=1).sessions[0].display_title

    assert title() == "Verified"
    other = desktop.with_name(f"local_{_SID}.json")
    # A nested ID before the real one must not send a nameless competing
    # claim to the wrong bucket, even when its actual key is escaped.
    payload = dict(nested=dict(cliSessionId=_OTHER), sessionId=other.stem, cliSessionId=_SID)
    other.write_text(
        json.dumps(payload).replace(f'"cliSessionId": "{_SID}"', f'"cliSession\\u0049d": "{_SID}"')
    )
    assert title() == "Older AI title"
    # Conversely, neither a repeated key nor broken JSON is a valid claim.
    other.write_text(json.dumps(payload)[:-1] + f', "cliSessionId": "{_SID}"}}')
    assert title() == "Verified"
    other.write_text(json.dumps(dict(cliSessionId=_SID, sessionId=other.stem))[:-1])
    assert title() == "Verified"
    desktop.write_text(desktop.read_text().rstrip()[:-1] + ', "nested": {"x": 1, "x": 2}}')
    assert title() == "Older AI title"


def test_claude_rechecks_deferred_file_before_using_a_hint(isolated):
    home, _ = isolated
    desktop = _desktop(home, "Verified")
    other = desktop.with_name(f"local_{_SID}.json")
    _write(other, dict(sessionId=other.stem, cliSessionId=_OTHER, title="Unverified"))
    titles = claude_desktop.DesktopTitles(home / ".claude")
    first = SourceSession(source="claude", source_id=_SID, path=_claude(home))
    titles.enrich(first)
    assert first.sidebar_title == "Verified"
    # A different record at the same name cannot be read on the old budget,
    # even if both names and IDs are legitimate.
    other.rename(home / "old")
    _write(other, dict(sessionId=other.stem, cliSessionId=_OTHER, title="Replacement"))
    second = SourceSession(source="claude", source_id=_OTHER, path=first.path)
    titles.enrich(second)
    assert not second.sidebar_title
    claude_desktop.DesktopTitles(home / ".claude").enrich(second)
    assert second.sidebar_title == "Replacement"


def test_claude_budget_includes_hits_and_deferred_candidates(isolated, monkeypatch):
    home, _ = isolated
    _claude(home)
    desktop = _desktop(home, "Verified")
    adapter = claude.ClaudeAdapter()
    assert adapter.browse_page(limit=1).sessions[0].display_title == "Verified"
    unrelated = desktop.with_name(f"local_{_SID}.json")
    _write(unrelated, dict(sessionId=unrelated.stem, cliSessionId=_OTHER, title="Unrelated"))
    total = desktop.stat().st_size + unrelated.stat().st_size
    monkeypatch.setattr(store, "MAX_SOURCE_BYTES", total - 1)
    assert adapter.browse_page(limit=1).sessions[0].display_title == "Older AI title"
    assert not adapter._desktop_titles.entries
    # At the exact ceiling there is room to read each record once, not twice.
    monkeypatch.setattr(store, "MAX_SOURCE_BYTES", total)
    _write(home / ".claude/history.jsonl", dict(sessionId=_OTHER, display=_PROMPT, timestamp=1))
    reads = []
    original = store.open_source_file

    def watch(*args, name, **kwargs):
        reads.append(name)
        return original(*args, name=name, **kwargs)

    monkeypatch.setattr(store, "open_source_file", watch)
    page = adapter.browse_page(limit=2)
    assert {row.display_title for row in page.sessions} == {"Verified", "Unrelated"}
    assert sorted(reads) == sorted([desktop.name, unrelated.name])


def test_claude_cache_is_home_bound_even_for_relocated_files(isolated, monkeypatch):
    home, _ = isolated
    _claude(home)
    desktop = _desktop(home, "Verified")
    adapter = claude.ClaudeAdapter()
    assert adapter.browse_page(limit=1).sessions[0].display_title == "Verified"
    alternate = home.with_name("alternate")
    home.rename(alternate)
    monkeypatch.setenv("HOME", str(alternate))
    # Moving the tree preserves the leaf stamps but not the trusted root.
    reads = []
    original = store.open_source_file

    def watch(*args, name, **kwargs):
        reads.append(name)
        return original(*args, name=name, **kwargs)

    monkeypatch.setattr(store, "open_source_file", watch)
    assert adapter.browse_page(limit=1).sessions[0].display_title == "Verified"
    assert reads == [desktop.name]


def test_claude_enumerates_only_supported_metadata_paths(isolated, monkeypatch):
    home, _ = isolated
    _claude(home)
    desktop = _desktop(home, "Verified")
    account = desktop.parent.parent
    for path in (
        account / desktop.name,
        account / "not-a-uuid" / desktop.name,
        account / _SID / "settings.json",
        desktop.parent / "local_synthetic.json",
        desktop.parent / "nested" / desktop.name,
    ):
        _write(path, json.loads(desktop.read_text()))
    opened = []
    original = store.open_source_file

    def watch(*args, name, **kwargs):
        opened.append(name)
        return original(*args, name=name, **kwargs)

    monkeypatch.setattr(store, "open_source_file", watch)
    adapter = claude.ClaudeAdapter()
    assert adapter.probe().detected and not opened
    assert adapter.list_sessions()[0].display_title == "Verified"
    assert opened == [desktop.name]


def test_grok_only_opens_selected_exact_sibling_in_active_directory(isolated, monkeypatch):
    home, config = isolated
    monkeypatch.setattr(grokbot.sys, "platform", "darwin")
    native = home / "Library/Application Support/Grok Bot/sand-client-persistence"
    inbox = config / "imports/inbox/grokbot"
    _roster(native, [{"id": _SID, "name": "Native"}])
    _roster(inbox, [{"id": _SID, "name": "Other account"}], account=_ACCOUNT + "2")
    _blob(inbox, _ACCOUNT + ".ui-agent-refs", {"rows": [{"id": _SID, "name": "Other slice"}]})
    adapter = grokbot.GrokBotAdapter(config)
    assert not adapter.list_sessions()
    body = _replica(inbox)
    (first,) = adapter.list_sessions()
    assert first.display_title == _PROMPT
    _replica(inbox, account=_ACCOUNT + "2")
    roster = _roster(inbox, [{"id": _SID, "name": "", "title": "Alternate name"}])
    original = grokbot._read_blob
    opened = []

    def watch(directory, name):
        opened.append(name)
        return original(directory, name)

    monkeypatch.setattr(grokbot, "_read_blob", watch)
    assert adapter.probe().session_count == 2 and not opened
    (selected,) = adapter.resolve_sessions([first.source_id], full_validation=True)
    assert selected.display_title == "Alternate name"
    assert opened == [body.name, roster.name]
    roster.rename(inbox / (roster.stem.upper() + ".blob"))
    (selected,) = adapter.resolve_sessions([first.source_id])
    assert selected.display_title == _PROMPT


def test_grok_ambiguous_or_unknown_schema_is_not_a_name(isolated):
    _, config = isolated
    inbox = config / "imports/inbox/grokbot"
    _replica(inbox)
    adapter = grokbot.GrokBotAdapter(config)
    match = {"id": _SID, "name": "One"}
    for rows, version in (
        ([match], 2),
        ([match], True),
        ([match, {"id": _SID, "name": "Two"}], 1),
        ([{"id": _OTHER, "name": "Different Bot"}], 1),
        ([{"id": _SID.upper(), "name": "Noncanonical"}], 1),
        ([{"id": _SID, "name": _ACCOUNT}], 1),
        ([{"id": _SID, "name": f"Bot {_SID}"}], 1),
    ):
        _roster(inbox, rows, version=version)
        (row,) = adapter.browse_page().sessions
        assert row.display_title == _PROMPT and row.availability == "full"


@pytest.mark.parametrize("source", ["claude", "grokbot"])
def test_invalid_or_linked_metadata_never_suppresses_the_body(isolated, source):
    home, config = isolated
    title = "Notes Bearer " + "z" * 40
    if source == "claude":
        _claude(home)
        metadata = _desktop(home, title)
        adapter = claude.ClaudeAdapter()
        expected = "Older AI title"
    else:
        inbox = config / "imports/inbox/grokbot"
        _replica(inbox)
        metadata = _roster(inbox, [{"id": _SID, "name": f"{_ACCOUNT} {title}"}])
        adapter = grokbot.GrokBotAdapter(config)
        expected = _PROMPT
    (valid,) = adapter.browse_page(query="Notes").sessions
    assert "zzz" not in valid.display_title and _ACCOUNT not in valid.display_title
    assert not adapter.browse_page(query="zzz").sessions

    def fallback():
        page = adapter.browse_page()
        (row,) = page.sessions
        assert page.complete and row.display_title == expected and row.availability == "full"
        assert row.source_id == valid.source_id and row.snapshot_digest == valid.snapshot_digest

    other = home / "outside"
    metadata.rename(other)
    metadata.symlink_to(other)
    fallback()
    metadata.unlink()
    metadata.hardlink_to(other)
    fallback()
    metadata.unlink()
    metadata.write_bytes(b"{invalid")
    fallback()
    with metadata.open("wb") as handle:
        handle.write(other.read_bytes())
        handle.truncate(store.MAX_LINE_BYTES + 1)
    fallback()
    metadata.write_bytes(other.read_bytes())
    container = metadata.parent
    container.rename(home / "foreign")
    container.symlink_to(home / "foreign", target_is_directory=True)
    if source == "claude":
        fallback()
    else:
        # In Grok's layout the transcript directory itself is now a link.
        assert not adapter.browse_page().sessions
