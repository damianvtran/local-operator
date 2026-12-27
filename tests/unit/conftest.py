"""Shared fixtures for the API client tests."""

import sys
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any, Callable

import pytest
import requests


@pytest.fixture
def real_response() -> Callable[[int, bytes], requests.Response]:
    """Build a real ``requests.Response``, as the wire would hand it over.

    The callers of these helpers are *responses*, not mocks, and that difference
    is load-bearing rather than stylistic: ``requests.Response.__bool__`` returns
    ``response.ok``, so a 4xx/5xx response is falsy while a ``MagicMock`` is
    always truthy. A mock therefore cannot exercise the falsy-response path --
    which is exactly the path that made every failed call report "No response
    body" while the server was sending one, and why the pre-existing mocked
    tests stayed green through it.

    Returns:
        Callable[[int, bytes], requests.Response]: ``(status, body) -> response``.
    """

    def _build(status_code: int, body: bytes) -> requests.Response:
        response = requests.Response()
        response.status_code = status_code
        response.url = "https://api.radienthq.com/v1/tools/transcriptions"
        # `_content` false and `_content_consumed` true is what Response.content
        # reads after a non-streamed request completed.
        response._content = body
        response._content_consumed = True
        return response

    return _build


@pytest.fixture(autouse=True)
def _no_borrower_github_revoke_outlives_its_cell() -> Iterator[None]:
    """No GitHub token revoke armed by one unit cell may fire inside another.

    ``borrowed_git_env`` arms a daemon belt timer that DELETEs the lent token at
    its hold end (often 600 s out), and ``revoke_now`` starts unawaited DELETE
    threads; both read the real ``api.github.com`` at fire time. Left alone they
    land in whatever cell the xdist worker runs next and trip that cell's
    "tests made real network calls" check (run 44408211857: a belt from
    ``test_github_helper_diagnostic`` failed ``test_cli_remote``). Package-wide
    because the arming path is reachable from a dozen modules here, and opt-in
    by import (``network/self_revoke_guard.py``) had already missed one; the
    rationale and the measured runs live in that module's docstring.

    Zero cost for cells that never touched the module: nothing can be armed
    unless ``local_operator.network.credentials.github`` is imported, so the
    check reads ``sys.modules`` at teardown instead of importing it.
    """
    yield
    if "local_operator.network.credentials.github" not in sys.modules:
        return
    cache_mod: Any = sys.modules.get("tests.ci_test_cache")
    guard_ctx = (
        cache_mod.suspend_recording("local_operator.network.credentials.github")
        if cache_mod is not None
        else nullcontext()
    )
    with guard_ctx:
        from tests.unit.network.self_revoke_guard import stop_every_borrower_revoke

        stop_every_borrower_revoke()


@pytest.fixture(autouse=True)
def _connector_never_reaches_launchd(monkeypatch: pytest.MonkeyPatch) -> None:
    """No unit test may reach the real launchd through the connector (D2a).

    D2a makes the connector's service lifecycle run on ordinary events — an
    enrolment commit, a ``team_bridge.enabled`` write, an app-start boundary —
    and those events are reachable from ``tests/unit/server`` (the serve
    lifespan, the status route, settings edits) and from anything that reads a
    status boundary, not just from ``tests/unit/team_bridge``. So the seam is
    guarded HERE, at the package-wide root, and the guard is a hard failure
    rather than a no-op: ``launchctl`` has no sandbox and always addresses the
    calling user's live ``gui/<uid>`` domain, whatever ``HOME`` says.

    This is the SECOND layer. The first is the real product guard
    (``launchd.shared_label_refusal``), which refuses every store the suite can
    construct; its own behaviour is pinned in ``test_launchd.py`` and the wakes
    installer tests. A test that deliberately opens that guard (as the D2a
    lifecycle tests do) still cannot reach launchd through this.

    ``raising=False`` keeps the fixture from being itself the failure on a tree
    that predates the seam. The import is function-local anyway, so this module
    stays importable from ``tests/unit`` without the bridge stack at module
    scope; because the fixture is autouse, the FIRST test of every worker pays
    it once and the rest read ``sys.modules``.
    """

    from local_operator.team_bridge.connector import install

    def forbidden(*args: str):
        raise AssertionError(
            "a unit test reached the connector's launchctl seam; inject "
            "install._launchctl or leave the shared-label guard closed"
        )

    monkeypatch.setattr(install, "_launchctl", forbidden, raising=False)

    # The Linux and Windows arms have their own seams now (the receiver is
    # cross-platform), and the same rule holds for them: no unit test may reach
    # a developer's real `systemctl --user` instance or Task Scheduler, nor run
    # `loginctl enable-linger` against the real account, through the connector.
    def forbidden_systemctl(*args: str):
        raise AssertionError(
            "a unit test reached the connector's systemctl seam; inject "
            "install._systemctl or leave the shared-label guard closed"
        )

    def forbidden_schtasks(*args: str):
        raise AssertionError(
            "a unit test reached the connector's schtasks seam; inject "
            "install._schtasks or leave the shared-label guard closed"
        )

    def forbidden_linger() -> bool:
        raise AssertionError(
            "a unit test reached the connector's loginctl seam; inject install._enable_linger"
        )

    monkeypatch.setattr(install, "_systemctl", forbidden_systemctl, raising=False)
    monkeypatch.setattr(install, "_schtasks", forbidden_schtasks, raising=False)
    monkeypatch.setattr(install, "_enable_linger", forbidden_linger, raising=False)
    monkeypatch.setattr(install, "_linger_enabled", lambda: False, raising=False)


@pytest.fixture(autouse=True)
def _no_real_wake_reload_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that reloads the wakes supervisor must not leave a process behind.

    The guard is a detached process that outlives the test, so an in-process fake
    ``launchctl`` does not reach it. The one test that starts the real process calls
    the function ``wakes/test_install.py`` captured at import, with a fake
    ``launchctl`` as the only one on its ``PATH``.
    """
    from local_operator.wakes import install as wakes_install

    monkeypatch.setattr(wakes_install, "_start_reload_guard", lambda _store: None)


@pytest.fixture(autouse=True)
def _vpn_never_reaches_supervisor(monkeypatch: pytest.MonkeyPatch) -> None:
    """No unit test may reach live launchd or systemd through ``vpn.install``."""
    from local_operator.vpn import install as vpn_install

    def forbidden_launchctl(*args: str):
        raise AssertionError(
            "a unit test reached vpn.install._launchctl; inject vpn_install._launchctl "
            "or leave the shared-label guard closed"
        )

    def forbidden_systemctl(*args: str):
        raise AssertionError(
            "a unit test reached vpn.install._systemctl; inject vpn_install._systemctl "
            "or leave the shared-label guard closed"
        )

    monkeypatch.setattr(vpn_install, "_launchctl", forbidden_launchctl, raising=False)
    monkeypatch.setattr(vpn_install, "_systemctl", forbidden_systemctl, raising=False)


@pytest.fixture(autouse=True)
def _release_lazy_io_lanes() -> Iterator[None]:
    """Release the process-wide worker lanes a unit cell may have started.

    ``open_io``'s unbound parse lane (``lop-io-open``) and blocking lane
    (``lop-io-block``) and ``auth_store``'s tier-read lane (``lop-auth-read``)
    are module-level pools created on first use and shared by the whole
    process, so their idle workers would outlive the cell that started them
    and be reported against it -- the same leak
    ``shutdown_snapshot_pool`` closes for the desktop snapshot pool. Looked up
    through ``sys.modules`` so a cell that never touched a lane pays nothing
    and nothing is imported just to shut it down.
    """
    yield
    open_io_module: Any = sys.modules.get("local_operator.session.open_io")
    if open_io_module is not None:
        open_io_module.shutdown_fallback_pool(wait=True)
        open_io_module.shutdown_blocking_pool(wait=True)
    auth_store_module: Any = sys.modules.get("local_operator.providers.auth_store")
    if auth_store_module is not None:
        auth_store_module.shutdown_selection_lane(wait=True)
