"""Hold real mesh/import writers at their read-to-publish seams, with no sleeps."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import pytest

from local_operator.config_writer import ConfigWriteLockTimeout, config_write_lock
from local_operator.mcp.config import add_server
from local_operator.mcp.desktop import MCPRefusal
from local_operator.network import mcpdefs
from local_operator.plugins import migration
from local_operator.plugins import store as plugin_store
from local_operator.server.plugin_catalog import desktop_plugins, install_desktop_plugin


def _pause(pause_at: threading.Event, resume: threading.Event) -> None:
    pause_at.set()
    assert resume.wait(10), "fixture never released the paused writer"


def _race_install(
    root: Path,
    cwd: Path,
    paused: threading.Event,
    resume: threading.Event,
    write: Callable[[], Any],
    *,
    collision: bool = False,
) -> Any:
    with ThreadPoolExecutor(max_workers=1) as worker:
        writing = worker.submit(write)
        installed_early = False
        try:
            assert paused.wait(10), "writer did not reach its read/modify/write seam"
            try:
                with config_write_lock(root, wait=0):
                    # A writer that doesn't own the profile lock lets this real install
                    # finish before its stale snapshot is published. This is the old race.
                    install_desktop_plugin("minerva", str(cwd), root)
                    installed_early = True
            except ConfigWriteLockTimeout:
                pass
        finally:
            resume.set()
        receipt = writing.result(timeout=10)
    mcp_path = root / "mcp.json"
    before = mcp_path.read_bytes()
    if collision:
        state_path = root / "plugins.json"
        before_state = state_path.read_bytes() if state_path.is_file() else None
        with pytest.raises(MCPRefusal) as error:
            install_desktop_plugin("minerva", str(cwd), root)
        assert error.value.code == "exists"
        assert mcp_path.read_bytes() == before
        assert (state_path.read_bytes() if state_path.is_file() else None) == before_state
    elif not installed_early:
        install_desktop_plugin("minerva", str(cwd), root)
    return receipt


def _profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    root = home / ".local-operator"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    add_server("sentinel", command="echo", config_root=root)
    return home, root


def test_mesh_apply_does_not_erase_an_acknowledged_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, root = _profile(tmp_path, monkeypatch)
    peer = tmp_path / "peer"
    add_server("peer-fixture", url="https://mesh.example.invalid/mcp", config_root=peer)
    bundle = mcpdefs.local_bundle(peer)
    paused, resume = threading.Event(), threading.Event()
    read_document = mcpdefs._read_document

    def after_read(config: Path):
        snapshot = read_document(config)
        _pause(paused, resume)
        return snapshot

    monkeypatch.setattr(mcpdefs, "_read_document", after_read)
    receipt = _race_install(
        root,
        home,
        paused,
        resume,
        lambda: mcpdefs.apply_bundle(root, bundle, origin_device="d_" + "a" * 32),
    )
    assert receipt["installed"] == [{"kind": "server", "name": "peer-fixture"}]
    assert receipt["refused"] == []
    assert set(json.loads((root / "mcp.json").read_bytes())["mcpServers"]) == {
        "sentinel",
        "peer-fixture",
        "minerva",
    }
    assert set(plugin_store.PluginStore(root).load_state().mcp_provenance) == {"minerva"}
    assert not (peer / "plugins.json").exists()


@pytest.mark.parametrize(
    ("incoming", "scope"), [("minerva", "global"), ("linear", "global"), ("linear", "project")]
)
def test_opencode_import_and_managed_install_share_a_profile_transaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    incoming: str,
    scope: Literal["global", "project"],
) -> None:
    home, root = _profile(tmp_path, monkeypatch)
    project = tmp_path / "workspace"
    project.mkdir()
    collision = incoming == "minerva"
    url = "https://custom.example.invalid/mcp" if collision else "https://mcp.linear.app/mcp"
    (project / "opencode.json").write_text(
        json.dumps({"mcp": {incoming: {"type": "remote", "url": url}}}), encoding="utf-8"
    )
    paused, resume = threading.Event(), threading.Event()
    if collision:
        # The candidate has just observed the name as absent in the target scope.
        prepare = migration._prepare_sanitized_fields

        def after_conflict_check(*args, **kwargs):
            _pause(paused, resume)
            return prepare(*args, **kwargs)

        monkeypatch.setattr(migration, "_prepare_sanitized_fields", after_conflict_check)
    else:
        # The import has read provenance and composed bytes it is about to publish.
        publish = plugin_store.atomic_write_text
        main_thread = threading.get_ident()

        def before_publish(path, *args, **kwargs):
            if path == root / "plugins.json" and threading.get_ident() != main_thread:
                _pause(paused, resume)
            return publish(path, *args, **kwargs)

        monkeypatch.setattr(plugin_store, "atomic_write_text", before_publish)
    receipt = _race_install(
        root,
        project,
        paused,
        resume,
        lambda: migration.apply_harness_migration(
            home_dir=home,
            cwd=project,
            config_root=root,
            harnesses=["opencode"],
            scope=scope,
        ),
        collision=collision,
    )
    assert receipt.imported == [incoming] and receipt.errors == {}
    global_rows = json.loads((root / "mcp.json").read_bytes())["mcpServers"]
    project_path = project / ".local-operator" / "mcp.json"
    if scope == "project":
        assert set(global_rows) == {"sentinel", "minerva"}
        assert json.loads(project_path.read_bytes())["mcpServers"][incoming]["url"] == url
    else:
        assert not project_path.exists()
        assert set(global_rows) == {"sentinel", "minerva", incoming}
        assert global_rows[incoming]["url"] == url
    provenance = plugin_store.PluginStore(root).load_state().mcp_provenance
    if collision:
        # The scanner recognizes the imported name, but its alternate URL must
        # never be presented as the managed Minerva connector.
        assert provenance["minerva"].scope == "global"
        minerva = next(
            row for row in desktop_plugins(str(project), root).items if row.id == "minerva"
        )
        assert not minerva.installed and minerva.server_name is None
    else:
        assert {name: row.scope for name, row in provenance.items()} == {
            "minerva": "global",
            "linear": scope,
        }
        # A second, same-name import sees the acknowledged global install under
        # the lock; skip is a true no-write, not permission to restore a file.
        before = (root / "mcp.json").read_bytes()
        (project / "opencode.json").write_text(
            json.dumps(
                {"mcp": {"minerva": {"type": "remote", "url": "https://alternate.invalid"}}}
            ),
            encoding="utf-8",
        )
        skipped = migration.apply_harness_migration(
            home_dir=home,
            cwd=project,
            config_root=root,
            harnesses=["opencode"],
        )
        assert skipped.skipped == ["minerva"] and not skipped.errors
        assert (root / "mcp.json").read_bytes() == before
