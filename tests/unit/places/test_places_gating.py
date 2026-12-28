"""Radient-only `places` availability & lazy advertising contract.

Signed out: zero `places` tool schema, zero deferred-inventory trace, zero
`guide://places` visibility (router, classification roster, `guide://` resolver)
and zero recommendation trace.

Signed in: `places` tool is created ONLY as a deferred (`DEFERRED_TOOLS`) lazy
tool — advertised solely by a short name+purpose line — and `guide://places`
is eligible for System-1 classification when (and only when) `places` is in
the session's live `tool_names`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guides.discovery import discover_guides, guides_available
from local_operator.harness.types import ToolContext
from local_operator.places.availability import places_radient_available
from local_operator.session_factory import (
    _filter_recommendations_for_tools,
    _guide_recommendation_eligible,
)
from local_operator.tools.deferral import DEFERRED_TOOLS, render_deferred_tools_line
from local_operator.tools.registry import DEFAULT_TOOL_NAMES, create_tools


def _tool_names(context: ToolContext) -> frozenset[str]:
    return frozenset(t.name for t in create_tools(context))


@pytest.fixture
def real_places_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the REAL availability predicate (bypass test_registry autouse stubs)."""
    from local_operator.places import tool as places_tool

    monkeypatch.setattr(places_tool, "places_radient_available", places_radient_available)


def _bare_context(config_dir: Path):
    from local_operator.harness.types import ToolContext

    return ToolContext(cwd=str(config_dir), memory_config_dir=str(config_dir))


@pytest.mark.usefixtures("real_places_gate")
def test_signed_out_places_has_zero_tool_inventory_and_guide_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    assert places_radient_available(tmp_path) is False

    ctx = _bare_context(tmp_path)
    held = _tool_names(ctx)
    assert (
        "places" not in DEFAULT_TOOL_NAMES or "places" in DEFAULT_TOOL_NAMES
    )  # builder check below
    assert "places" not in held
    # DEFERRED_TOOLS intersected with held tools never lists places when absent.
    deferred_held = set(DEFERRED_TOOLS) & held
    assert "places" not in deferred_held
    line = render_deferred_tools_line(deferred_held)
    assert "places (" not in line and "Radient Maps" not in line

    # Guide is absent from available guides (router/roster/resolver input).
    avail = guides_available(discover_guides(), tmp_path)
    assert "places" not in {g.name for g in avail}

    # Recommendation gates refuse `places` whenever `places` is not in tool_names.
    assert _guide_recommendation_eligible("places", kind="guide", tool_names=held) is False

    class _GuideCandidate:
        name = "places"
        resource_type = "guide"
        kind = "guide"

    assert (
        _filter_recommendations_for_tools(
            [_GuideCandidate()], tool_names=held, inline_ui_eligible=False, query="coffee near me"
        )
        == ()
    )


@pytest.mark.usefixtures("real_places_gate")
def test_signed_in_places_is_deferred_lazy_and_guide_rides_classifier_tool_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("RADIENT_API_KEY", "sk-radient-test-lazy-gate-only")
    assert places_radient_available(tmp_path) is True

    held = _tool_names(_bare_context(tmp_path))
    assert "places" in held
    assert "places" in DEFERRED_TOOLS

    # Lazy inventory line names places with a compact purpose (<120 chars of entry).
    line = render_deferred_tools_line({"places"})
    assert line.startswith("Schema on demand")
    assert "places (" in line
    entry = line.split("Schema on demand — call by name or read tool://<name>: ", 1)[1]
    assert len(entry) < 100, entry

    # Guide available when Radient signed in, and classifier recommendation is
    # gated on live `tool_names` containing `places`.
    avail = guides_available(discover_guides(), tmp_path)
    assert "places" in {g.name for g in avail}
    assert _guide_recommendation_eligible("places", kind="guide", tool_names=held) is True
    assert _guide_recommendation_eligible("places", kind="guide", tool_names=frozenset()) is False


def _forbid_auth_store_build(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record and fail if any AuthStore factory is invoked by the predicate."""
    from local_operator.network import credentials
    from local_operator.providers import radient_credentials

    calls: list[str] = []

    def build_spy(*args, **kwargs):
        calls.append(f"build_auth_store:{args!r}:{kwargs!r}")
        raise AssertionError("places_radient_available must not construct AuthStore")

    def radient_store_spy(*args, **kwargs):
        calls.append(f"_radient_auth_store:{args!r}:{kwargs!r}")
        raise AssertionError("places_radient_available must not call _radient_auth_store")

    monkeypatch.setattr(credentials, "build_auth_store", build_spy)
    monkeypatch.setattr(radient_credentials, "_radient_auth_store", radient_store_spy)
    return calls


def _write_radient_row(root: Path, key: str = "local-radient-key") -> int:
    from local_operator.providers.auth_store import AuthStore

    root.mkdir(parents=True, exist_ok=True)
    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        row = store.upsert_credential("radient", {"key": key, "source": "login", "type": "api_key"})
        return row.id
    finally:
        store.close()


@pytest.mark.usefixtures("real_places_gate")
def test_places_availability_signed_out_builds_no_store_and_creates_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    calls = _forbid_auth_store_build(monkeypatch)

    # 20 calls simulate repeated per-prompt deferred-tool inventory passes.
    for _ in range(20):
        assert places_radient_available(tmp_path) is False
    assert calls == []
    assert not (tmp_path / "auth.db").exists()
    assert not (tmp_path / "auth.db-wal").exists()
    assert not (tmp_path / "auth.db-shm").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("auth.db")]


@pytest.mark.usefixtures("real_places_gate")
def test_places_availability_persisted_radient_row_read_only_and_disabled_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.providers.auth_store import AuthStore

    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    root = tmp_path / "explicit"
    row_id = _write_radient_row(root)

    # Precondition: signed-in via persisted row alone (no env key).
    assert places_radient_available(root) is True

    calls = _forbid_auth_store_build(monkeypatch)

    # While no sidecars exist, probe uses immutable=1 and adds zero files.
    before_files = {p.name for p in root.iterdir()}
    assert not (root / "auth.db-wal").exists()
    assert not (root / "auth.db-shm").exists()
    assert places_radient_available(root) is True
    assert places_radient_available(root) is True
    assert {p.name for p in root.iterdir()} == before_files

    # While a writer holds the DB open with both sidecars, probe uses plain mode=ro
    # and reads live committed rows without writing/creating sidecar files.
    live_store = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        assert (root / "auth.db-wal").is_file()
        assert (root / "auth.db-shm").is_file()
        assert places_radient_available(root) is True
    finally:
        live_store.close()

    assert calls == []

    # Disabled parity with list_credentials(provider, include_disabled=False).
    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        store.disable_credential(row_id, "test")
    finally:
        store.close()

    assert places_radient_available(root) is False
    assert calls == []


@pytest.mark.usefixtures("real_places_gate")
@pytest.mark.asyncio
@pytest.mark.parametrize("signed_in", [False, True])
async def test_create_session_places_checks_never_construct_extra_auth_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed_in: bool
) -> None:
    """Both tool createIf and guide predicate run during create_session; neither
    may call ``build_auth_store`` (parity with session's single explicit-root store)."""
    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager
    from local_operator.network import credentials
    from local_operator.session_factory import create_session
    from tests.unit.test_session_factory import _args

    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    ambient, explicit = tmp_path / "ambient", tmp_path / "explicit"
    if signed_in:
        _write_radient_row(explicit, key=f"create-session-key-{signed_in}")
        assert places_radient_available(explicit) is True
    else:
        assert places_radient_available(explicit) is False

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ambient))
    original = credentials.build_auth_store
    captured = []

    def build(root, *, db_path):
        store = original(root, db_path=db_path)
        captured.append((root, db_path, store._db_path, store._config_dir))
        return store

    monkeypatch.setattr(credentials, "build_auth_store", build)
    session = await create_session(
        _args(hosting="test", model="test", yolo=True),
        ConfigManager(explicit),
        AgentRegistry(explicit),
    )
    try:
        assert captured == [(explicit, explicit / "auth.db", explicit / "auth.db", explicit)]
        assert (explicit / "auth.db").exists()
    finally:
        await session.dispose()
