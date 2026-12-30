"""The app lifespan arms the listed facade prewarm from the persisted list.

The sidebar head a desktop surface last listed survives a daemon reload as a
small ids-only file under the config dir, so a booting/reconnecting daemon
starts warming those cold facades BEFORE the first open arrives (the
``/v1/desktop/events`` activation remains the fallback). This pins the real
lifespan path, not just the pool helper.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_operator.server.app import app
from local_operator.server.utils import desktop_sessions as module


def test_lifespan_arms_the_persisted_listed_facade_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    # Hold the settle timer open so the assertion below observes the armed
    # queue rather than racing the background build.
    monkeypatch.setattr(module, "WARM_FACADE_DELAY_S", 60.0)

    session_ids = ["feedfacecafe", "0123456789ab"]
    for session_id in session_ids:
        (root / "sessions" / session_id).mkdir(parents=True)
    (root / module.LISTED_FACADE_IDS_FILENAME).write_text(
        json.dumps({"version": module.LISTED_FACADE_IDS_VERSION, "session_ids": session_ids}),
        encoding="utf-8",
    )

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}):
        pool = getattr(app.state, "desktop_sessions", None)
        assert isinstance(pool, module.DesktopSessions), "boot created the pool to prewarm into"
        assert pool._prewarm_candidates == session_ids
        assert pool._prewarm_timer is not None, "the listed prewarm queue was armed at boot"

    assert getattr(app.state, "desktop_sessions", None) is None, "shutdown closes the pool"


def test_lifespan_without_persisted_ids_creates_no_pool_or_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}):
        assert getattr(app.state, "desktop_sessions", None) is None, "lazy pool unchanged"
