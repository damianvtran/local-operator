"""PyPI updater: version compare, cache, install detection, CLI dispatch."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import types
from contextlib import ExitStack, contextmanager
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from local_operator import procname
from local_operator import update as update_mod
from local_operator.interpreter import SAFE_PATH_FLAG
from local_operator.mobile import install as install_mod
from local_operator.network import types as mesh_types
from local_operator.update import (
    TTL_S,
    InstallKind,
    MobileRefresh,
    SnapshotSource,
    UpdateError,
    check_latest,
    install_kind,
    installer_argv,
    installer_invocation,
    is_behind,
    parse_version,
    perform_upgrade,
    refresh_mobile_after_upgrade,
    tui_editable_refusal,
    tui_installer_failure,
    update_command,
)

_REAL_SERVICES_REFUSAL = update_mod._services_refusal
_REAL_REPAIR_REFUSAL = update_mod._repair_refusal


def _install_kind_double(kind: InstallKind):
    """A stand-in for `install_kind` that mirrors its REAL signature.

    NOT `lambda *a, **k`. That accepts anything, which means it cannot see a
    POSITIONAL call to a keyword-only function — and a positional call is exactly
    what shipped in serve-reload review round 6's R6-1: `install_kind(mine)` raised
    `TypeError` in production while 145 tests passed, because every double here had
    a wider signature than the function it stood in for and the guard happened to
    short-circuit before reaching the line in this venv. A double must be no more
    permissive than the thing it replaces, or it is a test that cannot fail.
    """

    def _kind(*, prefix: Any = None, executable: Any = None) -> InstallKind:
        return kind

    return _kind


@pytest.fixture(autouse=True)
def _owns_this_machines_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default to "this install owns the fleet" for every test in this module.

    The ownership check has its own tests below; every OTHER test here is about
    the shape of `lop update`'s output or its failure paths, and without this each
    of them would have to fabricate an install tree under a `generations` root and
    a `sys.prefix` inside it — which is a pytest process's venv, so they would all
    be asserting against a refusal instead of against the thing they were written
    for.

    THE GUARD FIRES ON KIND HERE, which is the honest reason rather than the
    prefix one this docstring first gave (serve-reload review round 4, R4-3, and
    round 5, R5-3, which caught that the first correction still described the
    wrong half): a pytest process inside this worktree reports
    ``install_kind() == EDITABLE``, so it is refused before the membership
    question is ever reached. The prefix half would refuse it too, but that is a
    coincidence of where the venv lives rather than the reason.

    WHAT THIS HIDES, stated so it is not discovered by surprise: while it is in
    force NO test in this module can see the guard through
    `update_command`. That is why the test that must see it — the upgrade-path one
    below, which is the shape that broke in serve-reload R4-1 — restores the real
    drives `update_command` itself rather than calling `_services_stage`.

    The restore is `_REAL_SERVICES_REFUSAL`, not a re-implementation: a test's own
    `monkeypatch` runs after this fixture, so it wins.
    """
    monkeypatch.setattr(update_mod, "_services_refusal", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _may_touch_the_plists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default to "this process may rewrite the plists" for every test in this module.

    THE SAME SHAPE AND THE SAME REASON as the services fixture above: a pytest
    process inside this worktree reports ``install_kind() == EDITABLE``, so the
    real plist guard refuses every spawn — and since round 1's finding 1 the
    mobile half ASKS that guard before spawning, so without this every test that
    drives a bounce would be asserting against a refusal instead of against the
    thing it was written for.

    The guard has its own tests: the two refusal tests in
    ``TestServiceDaemonRefresh`` restore ``_REAL_REPAIR_REFUSAL`` explicitly, and
    the tests that pin a refusal patch over this fixture (a test's own monkeypatch
    runs after it, so it wins).
    """
    monkeypatch.setattr(update_mod, "_repair_refusal", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _never_probes_the_live_supervisor(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test in this module asks launchd about the operator's real job.

    The mobile child's D3 gate reads the supervised pid only after a ``current``
    plist outcome, and ``mobile_install._supervised_pid`` is a live
    ``launchctl print`` against the label this machine actually runs — the same
    hazard QA round 2's Q-1 closed for the sandbox path. A pytest process here
    runs under the operator's HOME, so without this every test that drives the
    child to a ``current`` repair would inspect their daemon (a read, but their
    job all the same). ``None`` is also the honest default: no supervisor was
    consulted, so the child bounces, exactly as before the gate existed.

    Tests that pin the gate override this in their own body — a test's own
    ``monkeypatch`` runs after this fixture, so it wins.
    """
    monkeypatch.setattr(install_mod, "_supervised_pid", lambda: None)


def _pypi_payload(version: str, files: list[dict[str, object]]) -> dict[str, object]:
    return {"info": {"version": version}, "urls": files, "releases": {version: files}}


def _wheel(version: str, **overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "filename": f"local_operator-{version}-py3-none-any.whl",
        "packagetype": "bdist_wheel",
        "yanked": False,
        "url": f"https://files.pythonhosted.org/packages/local_operator-{version}-py3-none-any.whl",
        # The installer pins by digest, so a ready entry carries one.
        "digests": {"sha256": "a" * 64},
    }
    entry.update(overrides)
    return entry


def _mac_wheel(version: str, **overrides: object) -> dict[str, object]:
    entry = _wheel(
        version,
        filename=f"local_operator-{version}-py3-none-macosx_11_0_universal2.whl",
        url=(
            "https://files.pythonhosted.org/packages/"
            f"local_operator-{version}-py3-none-macosx_11_0_universal2.whl"
        ),
    )
    entry.update(overrides)
    return entry


def _pypi_transport(
    status: int = 200, version: str = "0.28.0", delay: float = 0
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if delay:
            raise httpx.TimeoutException("timed out")
        if status != 200:
            return httpx.Response(status, text="nope")
        # A READY release by default: PyPI's document names a version long
        # before its files land, so a stub without ``urls`` would model the
        # race, not the normal case every caller below means to exercise.
        # Both published wheels ride along, so the stub is ready on any host
        # platform (macOS installs take the universal2 wheel, others the
        # pure one — see test_check_latest_readiness_is_platform_aware).
        return httpx.Response(
            status, json=_pypi_payload(version, [_wheel(version), _mac_wheel(version)])
        )

    return httpx.MockTransport(handler)


def _transport_for(payload: dict[str, Any]) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, json=payload))


def _client(transport: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=transport)


@pytest.fixture
def branded_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the labelled rung, so a test never depends on the host's venv.

    The label rides with a planted image (see ``procname.spawn_identity``): a
    machine that cannot plant one — a framework interpreter, CI's Linux job —
    gets the bare interpreter and no label instead. The tests below assert the
    PAIRING, so the image is forced rather than hoped for; the rung-2 shape has
    its own tests in ``test_spawn_naming_fallback.py``.
    """
    monkeypatch.setattr(procname, "ensure_branded_interpreter", lambda: Path(sys.executable))


def test_parse_version_accepts_only_x_y_z() -> None:
    assert parse_version("0.27.0") == (0, 27, 0)
    assert parse_version("1.0.0") == (1, 0, 0)
    assert parse_version("0.28.0rc1") is None
    assert parse_version("not-a-version") is None
    assert parse_version("") is None


def test_is_behind_is_strict_and_unparseable_is_not() -> None:
    assert is_behind("0.27.0", "0.28.0") is True
    assert is_behind("0.28.0", "0.28.0") is False
    assert is_behind("0.28.0", "0.27.0") is False
    assert is_behind("0.28.0rc1", "0.28.0") is False
    assert is_behind("0.27.0", None) is False
    assert is_behind("", "0.28.0") is False


def test_check_latest_newer_same_older(tmp_path: Path) -> None:
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        newer = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_pypi_transport(version="0.28.0"))
        )
        assert newer.behind is True
        assert newer.latest == "0.28.0"

        same = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_pypi_transport(version="0.27.0"))
        )
        assert same.behind is False
        assert same.latest == "0.27.0"

        older = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_pypi_transport(version="0.26.0"))
        )
        assert older.behind is False
        assert older.latest == "0.26.0"


def test_check_latest_not_ready_release_is_not_advertised(tmp_path: Path) -> None:
    """The 2026-10-12 race: ``info.version`` moved, its files had not.

    Each payload below is a shape PyPI really serves during/after an
    upload; only the last may be advertised, because only it names an
    artifact the installer can download.
    """
    not_ready = [
        _pypi_payload("0.28.0", []),
        _pypi_payload(
            "0.28.0",
            [
                {
                    "filename": "local_operator-0.28.0.tar.gz",
                    "packagetype": "sdist",
                    "yanked": False,
                    "url": "https://files.pythonhosted.org/packages/local_operator-0.28.0.tar.gz",
                }
            ],
        ),
        _pypi_payload("0.28.0", [_wheel("0.28.0", yanked=True), _mac_wheel("0.28.0", yanked=True)]),
        _pypi_payload("0.28.0", [_wheel("0.28.0", url=""), _mac_wheel("0.28.0", url="")]),
        {"info": {"version": "0.28.0"}},
    ]
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        for payload in not_ready:
            result = check_latest(
                force=True, cache_dir=tmp_path, client=_client(_transport_for(payload))
            )
            assert result.latest is None, payload
            assert result.behind is False, payload
        ready = check_latest(
            force=True,
            cache_dir=tmp_path,
            client=_client(
                _transport_for(_pypi_payload("0.28.0", [_wheel("0.28.0"), _mac_wheel("0.28.0")]))
            ),
        )
        assert ready.latest == "0.28.0"
        assert ready.behind is True
        # The not-ready answers above carry the distinction the front ends
        # print (UX M1): PyPI answered, and this is the version publishing.
        assert ready.pending_version is None


def test_check_latest_readiness_is_platform_aware(tmp_path: Path) -> None:
    """B1: ready means the wheel THIS host's installer would pin.

    The publish pass uploads the pure and macOS wheels sequentially, so
    the inter-wheel window is real in both directions: on macOS only the
    universal2 wheel installs (the signed key agent rides in it), off
    macOS a macOS-only list offers nothing a Linux/Windows installer can
    take.
    """
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        with patch.object(update_mod, "_HOST_IS_MACOS", True):
            pure_only = check_latest(
                force=True,
                cache_dir=tmp_path,
                client=_client(_transport_for(_pypi_payload("0.28.0", [_wheel("0.28.0")]))),
            )
            assert pure_only.latest is None
            assert pure_only.pending_version == "0.28.0"
            mac_ready = check_latest(
                force=True,
                cache_dir=tmp_path,
                client=_client(_transport_for(_pypi_payload("0.28.0", [_mac_wheel("0.28.0")]))),
            )
            assert mac_ready.latest == "0.28.0"
        with patch.object(update_mod, "_HOST_IS_MACOS", False):
            pure_ready = check_latest(
                force=True,
                cache_dir=tmp_path,
                client=_client(_transport_for(_pypi_payload("0.28.0", [_wheel("0.28.0")]))),
            )
            assert pure_ready.latest == "0.28.0"
            foreign_only = check_latest(
                force=True,
                cache_dir=tmp_path,
                client=_client(
                    _transport_for(
                        _pypi_payload(
                            "0.28.0",
                            [
                                _wheel(
                                    "0.28.0",
                                    filename="local_operator-0.28.0-py3-none-win_amd64.whl",
                                    url=(
                                        "https://files.pythonhosted.org/packages/"
                                        "local_operator-0.28.0-py3-none-win_amd64.whl"
                                    ),
                                )
                            ],
                        )
                    )
                ),
            )
            # A Windows wheel's tags intersect this host's sys_tags only on
            # Windows itself; everywhere else there is nothing to install.
            import sys as _sys

            assert (foreign_only.latest is None) == (_sys.platform != "win32")


def test_check_latest_releases_fallback_advertises(tmp_path: Path) -> None:
    """B4: a document without ``urls`` readies via ``releases[version]``."""
    payload = {
        "info": {"version": "0.28.0"},
        "releases": {"0.28.0": [_wheel("0.28.0"), _mac_wheel("0.28.0")]},
    }
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_transport_for(payload))
        )
    assert result.latest == "0.28.0"
    assert result.behind is True


def test_answered_not_ready_does_not_fall_back_to_stale_cache(tmp_path: Path) -> None:
    """B3: an authoritative not-ready read retires the stale ready cache.

    The release was cached ready, then its wheels were yanked: a fresh
    read that finds nothing downloadable must not resurrect the cached
    offer, and must drop the cache so a later TTL read cannot either.
    The outage fallback (test_stale_cache_used_on_failure) is untouched:
    it is the read that never got an answer which falls back.
    """
    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text(
        json.dumps(
            {
                "fetched_at": time.time() - TTL_S - 10,
                "payload": {"version": "0.28.0", "ready": True},
            }
        ),
        encoding="utf-8",
    )
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(
            force=True,
            cache_dir=tmp_path,
            client=_client(_transport_for(_pypi_payload("0.28.0", []))),
        )
    assert result.latest is None
    assert result.behind is False
    assert result.pending_version == "0.28.0"
    assert not cache.exists()


def test_cached_ready_version_ignores_unready_entries(tmp_path: Path) -> None:
    """B2, at the layer QA round 3 proved correct: the diagnostic reader
    (cached_latest, contract pinned in test_collect.py) still returns a
    bare pre-gate entry — it is "the last answer known", not a claim —
    while the ready-only reader a behind claim derives from refuses it.
    """
    from local_operator.update import cached_latest, cached_ready_version

    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text(
        json.dumps({"fetched_at": time.time(), "payload": {"version": "0.28.0"}}),
        encoding="utf-8",
    )
    version, _age = cached_latest(cache_dir=tmp_path)
    assert version == "0.28.0"
    assert cached_ready_version(cache_dir=tmp_path) is None
    cache.write_text(
        json.dumps({"fetched_at": time.time(), "payload": {"version": "0.28.0", "ready": True}}),
        encoding="utf-8",
    )
    assert cached_ready_version(cache_dir=tmp_path) == "0.28.0"


def test_check_latest_500_and_timeout_are_silent(tmp_path: Path) -> None:
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        failed = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_pypi_transport(status=500))
        )
        assert failed.latest is None
        assert failed.behind is False

        timed = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_pypi_transport(delay=1))
        )
        assert timed.latest is None
        assert timed.behind is False


# THE CDN-LAG CROSS-CHECK (2026-11-17, fix/update-live-index). Right after a
# release goes live, PyPI's Fastly edge can keep serving the previous
# ``/pypi/local-operator/json`` object for minutes (``lop update --check`` said
# 0.106.6 was the latest ~4 min after 0.106.7 went 200). The stubs below route by
# URL so each source can be stale independently, which is the failure shape.


def _simple_index(*versions: str, yanked: tuple[str, ...] = ()) -> dict[str, Any]:
    """A PEP 691 JSON simple-index page listing one pure wheel per version."""
    return {
        "meta": {"api-version": "1.1"},
        "name": "local-operator",
        "versions": list(versions),
        "files": [
            {
                "filename": f"local_operator-{v}-py3-none-any.whl",
                "url": (
                    f"https://files.pythonhosted.org/packages/local_operator-{v}-py3-none-any.whl"
                ),
                "hashes": {"sha256": "a" * 64},
                "yanked": v in yanked,
            }
            for v in versions
        ],
    }


def _routed_transport(
    routes: dict[str, httpx.Response | dict[str, Any]], seen: list[httpx.Request] | None = None
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        hit = routes.get(str(request.url))
        if hit is None:
            return httpx.Response(404, text="not found")
        return hit if isinstance(hit, httpx.Response) else httpx.Response(200, json=hit)

    return httpx.MockTransport(handler)


def _ready_files(version: str) -> list[dict[str, object]]:
    return [_wheel(version), _mac_wheel(version)]


def test_stale_info_version_with_newer_release_key_resolves_newer(tmp_path: Path) -> None:
    """``info.version`` lags ``releases`` in one document: the newest final key wins."""
    stale = {
        "info": {"version": "0.28.0"},
        "urls": _ready_files("0.28.0"),
        "releases": {
            "0.28.0": _ready_files("0.28.0"),
            "0.29.0": _ready_files("0.29.0"),
            # Never advertised: a pre-release, and a release whose only file is yanked.
            "0.30.0rc1": _ready_files("0.30.0rc1"),
            "0.31.0": [_wheel("0.31.0", yanked=True), _mac_wheel("0.31.0", yanked=True)],
        },
    }
    client = _client(_routed_transport({update_mod.PYPI_JSON_URL: stale}))
    with patch.object(update_mod, "installed_version", return_value="0.28.0"):
        result = check_latest(force=True, cache_dir=tmp_path, client=client)
    assert result.latest == "0.29.0"
    assert result.behind is True


def test_stale_project_json_is_cross_checked_against_the_simple_index(tmp_path: Path) -> None:
    """The whole project document is the stale CDN object: the simple index and
    the new version's own (never-cached) document carry the release."""
    seen: list[httpx.Request] = []
    routes: dict[str, httpx.Response | dict[str, Any]] = {
        update_mod.PYPI_JSON_URL: _pypi_payload("0.28.0", _ready_files("0.28.0")),
        update_mod.PYPI_SIMPLE_URL: _simple_index("0.27.0", "0.28.0", "0.29.0"),
        update_mod.PYPI_VERSION_JSON_URL.format(version="0.29.0"): _pypi_payload(
            "0.29.0", _ready_files("0.29.0")
        ),
    }
    client = _client(_routed_transport(routes, seen))
    with patch.object(update_mod, "installed_version", return_value="0.28.0"):
        result = check_latest(force=True, cache_dir=tmp_path, client=client)
    assert result.latest == "0.29.0"
    assert result.behind is True
    simple = [r for r in seen if str(r.url) == update_mod.PYPI_SIMPLE_URL]
    assert simple and simple[0].headers["accept"].startswith("application/vnd.pypi.simple.v1+json")
    # The fresh answer is what later TTL reads (the splash) are served.
    cached = json.loads((tmp_path / "pypi-local-operator.json").read_text(encoding="utf-8"))
    assert cached["payload"] == {"version": "0.29.0", "ready": True}


def test_simple_index_newer_but_unconfirmed_keeps_the_project_answer(tmp_path: Path) -> None:
    """A newer simple-index entry whose own document is not served yet (or names
    another version) is not proof: the project document's ready answer stands."""
    routes: dict[str, httpx.Response | dict[str, Any]] = {
        update_mod.PYPI_JSON_URL: _pypi_payload("0.28.0", _ready_files("0.28.0")),
        update_mod.PYPI_SIMPLE_URL: _simple_index("0.28.0", "0.29.0"),
    }
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_routed_transport(routes))
        )
    assert result.latest == "0.28.0"


def test_simple_index_newer_still_uploading_reports_pending(tmp_path: Path) -> None:
    """The new version's document exists but has no installable wheel yet: the
    same "still publishing" refusal the project document gives, not the old version."""
    routes: dict[str, httpx.Response | dict[str, Any]] = {
        update_mod.PYPI_JSON_URL: _pypi_payload("0.28.0", _ready_files("0.28.0")),
        update_mod.PYPI_SIMPLE_URL: _simple_index("0.28.0", "0.29.0"),
        update_mod.PYPI_VERSION_JSON_URL.format(version="0.29.0"): _pypi_payload("0.29.0", []),
    }
    with patch.object(update_mod, "installed_version", return_value="0.28.0"):
        result = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_routed_transport(routes))
        )
    assert result.latest is None
    assert result.pending_version == "0.29.0"


def test_simple_index_ignores_yanked_prerelease_and_unreachable(tmp_path: Path) -> None:
    project = _pypi_payload("0.28.0", _ready_files("0.28.0"))
    for simple in (
        _simple_index("0.28.0", "0.29.0", yanked=("0.29.0",)),
        _simple_index("0.28.0", "0.29.0rc1"),
        httpx.Response(500, text="nope"),
        httpx.Response(200, text="<html>not json</html>"),
    ):
        routes = {update_mod.PYPI_JSON_URL: project, update_mod.PYPI_SIMPLE_URL: simple}
        with patch.object(update_mod, "installed_version", return_value="0.27.0"):
            result = check_latest(
                force=True, cache_dir=tmp_path, client=_client(_routed_transport(routes))
            )
        assert result.latest == "0.28.0", simple


def test_corrupt_cache_is_missing(tmp_path: Path) -> None:
    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text("not-json", encoding="utf-8")
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(cache_dir=tmp_path, client=_client(_pypi_transport(version="0.28.0")))
    assert result.latest == "0.28.0"
    assert result.behind is True


def test_stale_cache_used_on_failure(tmp_path: Path) -> None:
    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text(
        json.dumps(
            {
                "fetched_at": time.time() - TTL_S - 10,
                "payload": {"version": "0.28.0", "ready": True},
            }
        ),
        encoding="utf-8",
    )
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(cache_dir=tmp_path, client=_client(_pypi_transport(status=500)))
    assert result.latest == "0.28.0"
    assert result.behind is True


def test_fresh_cache_skips_get(tmp_path: Path) -> None:
    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text(
        json.dumps({"fetched_at": time.time(), "payload": {"version": "0.28.0", "ready": True}}),
        encoding="utf-8",
    )
    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        return httpx.Response(200, json={"info": {"version": "9.9.9"}})

    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(cache_dir=tmp_path, client=_client(httpx.MockTransport(handler)))
    assert hits["n"] == 0
    assert result.latest == "0.28.0"


def test_unready_cache_entry_does_not_skip_get(tmp_path: Path) -> None:
    """A pre-gate cache entry names a version but proves no readiness.

    Without this, an install that cached a just-published version minutes
    before upgrading would keep advertising it for the rest of the TTL
    even though its files may still not exist.
    """
    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text(
        json.dumps({"fetched_at": time.time(), "payload": {"version": "0.28.0"}}),
        encoding="utf-8",
    )
    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        # Count the project document only: every live read also probes the
        # simple index (the CDN-lag cross-check), which this stub 404s.
        if str(request.url) != update_mod.PYPI_JSON_URL:
            return httpx.Response(404)
        hits["n"] += 1
        return httpx.Response(200, json=_pypi_payload("0.28.0", []))

    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(cache_dir=tmp_path, client=_client(httpx.MockTransport(handler)))
    assert hits["n"] == 1
    assert result.latest is None
    assert result.behind is False


def test_force_bypasses_ttl_and_rewrites(tmp_path: Path) -> None:
    cache = tmp_path / "pypi-local-operator.json"
    cache.write_text(
        json.dumps({"fetched_at": time.time(), "payload": {"version": "0.27.0"}}),
        encoding="utf-8",
    )
    with patch.object(update_mod, "installed_version", return_value="0.27.0"):
        result = check_latest(
            force=True, cache_dir=tmp_path, client=_client(_pypi_transport(version="0.28.0"))
        )
    assert result.latest == "0.28.0"
    written = json.loads(cache.read_text(encoding="utf-8"))
    assert written["payload"]["version"] == "0.28.0"
    # The readiness the fetch proved, so a later cached read may advertise
    # without re-asking PyPI (see test_unready_cache_entry_does_not_skip_get).
    assert written["payload"]["ready"] is True


class _MetadataDist:
    """Distribution stand-in exposing only the ``read_text`` the module calls.

    ``object()`` is enough for the layout probes, which answer before any
    metadata is read. The ``INSTALLER`` path needs a real file body, and
    ``None`` — what ``read_text`` returns for an absent file — is the case
    that must stay ``UNKNOWN``.
    """

    def __init__(self, installer: str | None = None) -> None:
        self._installer = installer

    def read_text(self, name: str) -> str | None:
        return self._installer if name == "INSTALLER" else None


@contextmanager
def _base_interpreter(prefix: Path):
    """``sys.prefix == sys.base_prefix``: the mise/pyenv/asdf layout of #396.

    Patched rather than constructed because ``_is_ordinary_pip`` reads the
    live ``sys``; the seam keeps the running process untouched.
    """
    with (
        patch.object(update_mod.sys, "prefix", str(prefix)),
        patch.object(update_mod.sys, "base_prefix", str(prefix)),
    ):
        yield


def test_install_kind_uv_receipt(tmp_path: Path) -> None:
    prefix = tmp_path / "uv" / "tools" / "local-operator"
    prefix.mkdir(parents=True)
    (prefix / "uv-receipt.toml").write_text("[tool]\n", encoding="utf-8")
    (prefix / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
    ):
        dist.return_value = object()
        assert install_kind(prefix=prefix) is InstallKind.UV_TOOL


def test_install_kind_uv_path_without_receipt(tmp_path: Path) -> None:
    prefix = tmp_path / "share" / "uv" / "tools" / "local-operator"
    prefix.mkdir(parents=True)
    (prefix / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
    ):
        dist.return_value = object()
        assert install_kind(prefix=prefix) is InstallKind.UV_TOOL


def test_install_kind_pipx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "pipx-home"
    prefix = home / "venvs" / "local-operator"
    prefix.mkdir(parents=True)
    (prefix / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    monkeypatch.setenv("PIPX_HOME", str(home))
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
    ):
        dist.return_value = object()
        assert install_kind(prefix=prefix) is InstallKind.PIPX


def test_install_kind_editable(tmp_path: Path) -> None:
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=True),
    ):
        dist.return_value = object()
        assert install_kind(prefix=tmp_path) is InstallKind.EDITABLE


def test_install_kind_no_distribution(tmp_path: Path) -> None:
    from importlib.metadata import PackageNotFoundError

    with patch.object(
        update_mod, "distribution", side_effect=PackageNotFoundError("local-operator")
    ):
        assert install_kind(prefix=tmp_path) is InstallKind.EDITABLE


def test_install_kind_unknown(tmp_path: Path) -> None:
    """Genuinely unidentifiable: base prefix, no ``pyvenv.cfg``, no ``INSTALLER``.

    Before #396 this asserted the bug — the same layout with a pip-written
    ``INSTALLER`` was called UNKNOWN too. Refusing still has to be possible,
    so the case is kept and stripped of the one signal that identifies it.
    """
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
        _base_interpreter(tmp_path),
    ):
        dist.return_value = _MetadataDist(installer=None)
        assert install_kind(prefix=tmp_path) is InstallKind.UNKNOWN


@pytest.mark.parametrize("installer", ["uv", "pipx", "pipenv", "conda"])
def test_install_kind_unknown_for_unrecognised_installer(tmp_path: Path, installer: str) -> None:
    """Refuse-don't-guess: a foreign installer is not silently upgraded with pip.

    The values are chosen to be EXECUTABLE versions of the probe's own
    argument, not merely foreign names. ``uv`` is the one the docstring
    reasons about — ``uv pip install --system`` writes it into a base
    prefix, where ``uv tool upgrade`` is the wrong command — so accepting it
    here would be exactly the guess the module refuses. ``pipx`` and
    ``pipenv`` are the substring traps: a probe written as ``"pip" in
    installer`` rather than ``== "pip"`` passes a ``conda``-only test and
    fails these.
    """
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
        _base_interpreter(tmp_path),
    ):
        dist.return_value = _MetadataDist(installer=installer)
        assert install_kind(prefix=tmp_path) is InstallKind.UNKNOWN


def test_install_kind_pip_on_base_interpreter(tmp_path: Path) -> None:
    """#396: ``pip install`` under mise/pyenv/asdf is PIP, not UNKNOWN.

    The reporter's prefix equalled ``base_prefix`` and carried no
    ``pyvenv.cfg``, so both layout probes declined and ``/update`` refused an
    upgrade ``pip install -U`` would have made. ``INSTALLER`` says ``pip``.
    """
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
        _base_interpreter(tmp_path),
    ):
        dist.return_value = _MetadataDist(installer="pip\n")
        assert not (tmp_path / "pyvenv.cfg").exists()
        assert install_kind(prefix=tmp_path) is InstallKind.PIP


def test_install_kind_uv_tool_not_downgraded_to_pip(tmp_path: Path) -> None:
    """A uv tool env whose ``INSTALLER`` reads ``uv`` still upgrades with uv."""
    prefix = tmp_path / "uv" / "tools" / "local-operator"
    prefix.mkdir(parents=True)
    (prefix / "uv-receipt.toml").write_text("[tool]\n", encoding="utf-8")
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
        _base_interpreter(prefix),
    ):
        dist.return_value = _MetadataDist(installer="uv")
        assert install_kind(prefix=prefix) is InstallKind.UV_TOOL


def test_install_kind_pipx_not_downgraded_to_pip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pipx vendors pip inside its venv, so its ``INSTALLER`` can read ``pip``."""
    home = tmp_path / "pipx-home"
    prefix = home / "venvs" / "local-operator"
    prefix.mkdir(parents=True)
    monkeypatch.setenv("PIPX_HOME", str(home))
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
        _base_interpreter(prefix),
    ):
        dist.return_value = _MetadataDist(installer="pip")
        assert install_kind(prefix=prefix) is InstallKind.PIPX


def test_install_kind_editable_outranks_pip_installer(tmp_path: Path) -> None:
    """The editable guard runs first: ``INSTALLER`` names the tool, not the safety.

    A contributor's checkout is installed with ``pip install -e``, so its
    ``INSTALLER`` reads ``pip`` exactly like the #396 repro. Letting that
    signal reach ``_is_ordinary_pip`` would point ``pip install -U`` at the
    repo ``.venv`` and smash the editable link.
    """
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=True),
        _base_interpreter(tmp_path),
    ):
        dist.return_value = _MetadataDist(installer="pip")
        assert install_kind(prefix=tmp_path) is InstallKind.EDITABLE


def _pipx_shaped_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """What ``clone_into_generation`` leaves of a pipx install.

    A venv copied verbatim into ``<generations>/<id>/tools/local-operator``: a
    ``pyvenv.cfg``, no ``uv-receipt.toml``, no ``pipx`` path segment. Every layout
    probe except the generation one calls it ``pip``.
    """
    generations = tmp_path / "stable" / "generations"
    monkeypatch.setattr(update_mod, "generations_dir", lambda: generations)
    root = generations / "20261218-migrate" / "tools" / "local-operator"
    root.mkdir(parents=True)
    (root / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    return root


def test_install_kind_generation_cloned_from_pipx_is_uv_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree under ``generations_dir()`` is a uv-tool install, whatever it was cloned from.

    Without this the migrated pipx tree reads as ``pip``: ``_repair_refusal``
    refuses the daemon refresh and ``lop update`` runs ``python -m pip`` in a
    venv that has no pip.
    """
    root = _pipx_shaped_generation(tmp_path, monkeypatch)
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
    ):
        # pipx vendors pip, so the cloned dist-info's INSTALLER says ``pip`` — the
        # value that sends an un-fixed ``install_kind`` to the pip branch.
        dist.return_value = _MetadataDist(installer="pip")
        assert install_kind(prefix=root) is InstallKind.UV_TOOL


def test_install_kind_pipx_prefix_outside_generations_stays_pipx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: the generation rule must not swallow the real pipx venv."""
    _pipx_shaped_generation(tmp_path, monkeypatch)
    home = tmp_path / "pipx-home"
    prefix = home / "venvs" / "local-operator"
    prefix.mkdir(parents=True)
    (prefix / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    monkeypatch.setenv("PIPX_HOME", str(home))
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
    ):
        dist.return_value = _MetadataDist(installer="pip")
        assert install_kind(prefix=prefix) is InstallKind.PIPX


def test_install_kind_editable_inside_generations_stays_editable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: an editable dist is refused BEFORE the generation rule."""
    root = _pipx_shaped_generation(tmp_path, monkeypatch)
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=True),
    ):
        dist.return_value = _MetadataDist(installer="pip")
        assert install_kind(prefix=root) is InstallKind.EDITABLE


def test_perform_upgrade_from_a_migrated_generation_never_runs_pip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next ``lop update`` after a pipx migration builds a generation with uv."""
    root = _pipx_shaped_generation(tmp_path, monkeypatch)
    promoted = tmp_path / "stable" / "generations" / "next"
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
    monkeypatch.setattr(update_mod, "previous_generation_for_reclaim", lambda: None)
    monkeypatch.setattr(update_mod, "reclaim_after_promotion", lambda *a, **k: None)
    with (
        patch.object(update_mod, "distribution") as dist,
        patch.object(update_mod, "_is_editable_direct_url", return_value=False),
        patch.object(update_mod, "install_into_generation", return_value=promoted) as install,
        patch.object(
            update_mod, "installer_invocation", side_effect=AssertionError("pip must not run")
        ),
    ):
        dist.return_value = _MetadataDist(installer="pip")
        assert perform_upgrade(target="9.9.9", prefix=root) == "9.9.9"
    install.assert_called_once()
    assert install.call_args.kwargs["version"] == "9.9.9"


def test_perform_upgrade_runs_detected_argv(tmp_path: Path, branded_image) -> None:
    seen: list[list[str]] = []

    def run(argv: list[str]) -> int:
        seen.append(argv)
        return 0

    # ``prefix`` is passed on every call because a successful UV_TOOL upgrade
    # now writes ``.lop-source`` at the prefix; without it this test would
    # drop a marker into the developer's own ``sys.prefix``.
    #
    # The uv argv carries the checked version as an ``==`` pin and
    # ``--refresh-package`` (2026-09-26, the stale-index incident): the in-place
    # shape must install exactly what the fresh check resolved, or fail loudly.
    out = perform_upgrade(target="0.28.0", kind=InstallKind.UV_TOOL, run=run, prefix=tmp_path)
    assert out == "0.28.0"
    assert seen == [
        [
            "uv",
            "tool",
            "install",
            "--force",
            "--refresh-package",
            "local-operator",
            "local-operator==0.28.0",
        ]
    ]

    seen.clear()
    perform_upgrade(target="0.28.0", kind=InstallKind.PIPX, run=run, prefix=tmp_path)
    assert seen == [["pipx", "upgrade", "local-operator"]]

    seen.clear()
    perform_upgrade(
        target="0.28.0",
        kind=InstallKind.PIP,
        run=run,
        executable="/venv/bin/python",
        prefix=tmp_path,
    )
    # The pip path is the one installer this product runs ITSELF, so its argv[0]
    # is the role label and the interpreter travels beside it — see
    # `installer_invocation`. A caller that took this argv alone and spawned it
    # without `executable=` would ask the kernel to execute a file named
    # "Local Operator [install] pip".
    assert seen == [
        [
            procname.branded_argv0(procname.LABEL_INSTALL),
            "-m",
            "pip",
            "install",
            "-U",
            "local-operator",
        ]
    ]


def test_installer_invocation_pairs_the_label_with_its_image(branded_image) -> None:
    """The pairing, at the seam a spawn actually uses."""
    argv, executable = installer_invocation(InstallKind.PIP, executable="/venv/bin/python")
    assert argv[0] == procname.branded_argv0(procname.LABEL_INSTALL)
    assert executable == "/venv/bin/python"


def test_installer_invocation_leaves_third_party_binaries_named() -> None:
    """``uv`` and ``pipx`` keep their own argv[0] AND their own image.

    Labelling them would both mislabel the row (they are named already) and lose
    the binary the user's PATH resolves, which is the documented reason
    ``installer_argv`` returned them untouched before this change.
    """
    assert installer_invocation(InstallKind.UV_TOOL) == (
        ["uv", "tool", "install", "--force", "local-operator"],
        None,
    )
    assert installer_invocation(InstallKind.PIPX) == (
        ["pipx", "upgrade", "local-operator"],
        None,
    )


def test_an_in_place_install_attests_before_it_rewrites_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I3: pip and pipx have no generation to install into, so they rewrite in place.

    This is the one install path that still takes runtimes with it (see
    ``perform_upgrade``'s own docstring), and the reason the attestation lives in it:
    the site-packages tree under a running fleet is rewritten where it stands, the
    runtimes importing from it die mid-turn and cannot record anything themselves —
    and a measured install did exactly that to every session on this machine on
    2026-09-15, with the unwatched half staying down until they were resumed by hand.

    The ORDER is the assertion that matters: the marker must be on disk BEFORE the
    installer runs, because afterwards the party that could say what happened is the
    party that was killed. The marker itself must name the mechanism and the front end
    that asked for it.
    """
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord, session_dir

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".local-operator"
    record = SessionRecord(
        pid=4246,
        kind="daemon",
        session_id="pipsession",
        conversation_name="pipsession",
        cwd="/tmp",
        model_label="m",
        control_port=0,
        control_key="k",
        install_root=sys.prefix,
    )
    registry.publish(record, root)
    session_dir(root, record.session_id).mkdir(parents=True)

    order: list[str] = []
    real_attest = update_mod.note_doomed_runtimes

    def observing_attest(tree: Path, **kwargs: object) -> object:
        order.append("attest")
        return real_attest(tree, **kwargs)  # type: ignore[arg-type]

    def observing_installer(argv: list[str], *, executable: str | None = None) -> int:
        order.append("install")
        return 0

    monkeypatch.setattr(update_mod, "note_doomed_runtimes", observing_attest)
    monkeypatch.setattr(update_mod, "_run_installer", observing_installer)

    perform_upgrade(
        target="0.28.0",
        kind=InstallKind.PIP,
        prefix=sys.prefix,
        executable=sys.executable,
    )

    assert order == ["attest", "install"], order
    marker = registry.read_stop_marker(session_dir(root, record.session_id))
    assert marker is not None, "the install must attest for the runtimes it displaces"
    assert marker["deliberate"] is False
    assert marker["mechanism"] == "in-place-install"
    assert marker["actor"] == "lop update"
    assert marker["session_id"] == "pipsession"
    assert marker["pid"] == 4246


def test_a_failed_in_place_install_withdraws_the_attestation_it_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR 2 on the install path: a failed install leaves no verdict behind.

    The marker is staged before the installer runs, and a non-zero exit means the
    upgrade did NOT happen — the caller raises ``UpdateError``, so the operator is
    told it failed. The marker would say the opposite, for the whole RUN it is keyed
    to: an unrelated crash an hour later would render as "its install was being
    replaced in place". The report wins, and the artifact has to agree with it.
    """
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord, session_dir

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".local-operator"
    record = SessionRecord(
        pid=4247,
        kind="daemon",
        session_id="pipfailed",
        conversation_name="pipfailed",
        cwd="/tmp",
        model_label="m",
        control_port=0,
        control_key="k",
        install_root=sys.prefix,
    )
    registry.publish(record, root)
    session_dir(root, record.session_id).mkdir(parents=True)
    monkeypatch.setattr(update_mod, "_run_installer", lambda *a, **k: 1)

    with pytest.raises(UpdateError):
        perform_upgrade(
            target="0.28.0",
            kind=InstallKind.PIP,
            prefix=sys.prefix,
            executable=sys.executable,
        )

    assert (
        registry.read_stop_marker(session_dir(root, record.session_id)) is None
    ), "an install that failed must not leave a verdict saying it took the tree"


def test_perform_upgrade_refuses_editable_and_unknown() -> None:
    with pytest.raises(UpdateError, match="repo .venv"):
        perform_upgrade(target="0.28.0", kind=InstallKind.EDITABLE, run=lambda _: 0)
    with pytest.raises(UpdateError, match="cannot tell"):
        perform_upgrade(target="0.28.0", kind=InstallKind.UNKNOWN, run=lambda _: 0)


def test_perform_upgrade_nonzero_installer(tmp_path: Path) -> None:
    with pytest.raises(UpdateError, match="exited 9"):
        perform_upgrade(target="0.28.0", kind=InstallKind.UV_TOOL, run=lambda _: 9, prefix=tmp_path)


def test_installer_argv_matches_kind() -> None:
    assert installer_argv(InstallKind.UV_TOOL) == [
        "uv",
        "tool",
        "install",
        "--force",
        "local-operator",
    ]


def test_tui_refusal_copy_is_user_facing() -> None:
    assert "repo checkout" in tui_editable_refusal()
    assert "lop-update" in tui_editable_refusal()
    assert "uv tool install --force local-operator" in tui_installer_failure(InstallKind.UV_TOOL)
    assert "pipx upgrade local-operator" in tui_installer_failure(InstallKind.PIPX)


def _check(installed: str, latest: str | None, behind: bool) -> update_mod.VersionCheck:
    return update_mod.VersionCheck(installed=installed, latest=latest, behind=behind)


def _check_latest_double(installed: str, latest: str | None, behind: bool):
    """A stand-in for `check_latest` that mirrors its REAL signature.

    Same rule as `_install_kind_double`, and the reason it exists (serve-reload
    review round 7, R7-3): the real `check_latest` is keyword-only, so
    `lambda force=False: ...` accepts a POSITIONAL call it would reject — a double
    more permissive than the function it replaces, which is a test that cannot fail.
    It also builds the real `VersionCheck` through `_check` rather than a
    `SimpleNamespace`, so `update_command` is handed the type it actually reads.
    """

    def _latest(*, force: bool = False, cache_dir: Any = None, client: Any = None):
        return _check(installed, latest, behind)

    return _latest


def test_update_command_check_behind(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.28.0", True)),
        patch.object(update_mod, "refresh_mobile_after_upgrade") as refresh,
    ):
        assert update_command(check=True) == 2
        refresh.assert_not_called()
    out = capsys.readouterr().out
    assert "local-operator 0.27.0" in out
    assert "latest on PyPI: 0.28.0" in out
    assert "run `lop update` to install" in out
    assert "mobile" not in out.lower()


def test_update_command_check_current(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.27.0", False)),
        patch.object(update_mod, "refresh_mobile_after_upgrade") as refresh,
    ):
        assert update_command(check=True) == 0
        refresh.assert_not_called()
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("Update discovery:")
    assert lines[-1] == "local-operator 0.27.0 is the latest"


def test_update_command_check_network_error(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", None, False)),
        patch.object(update_mod, "refresh_mobile_after_upgrade") as refresh,
    ):
        assert update_command(check=True) == 1
        refresh.assert_not_called()
    assert "could not reach PyPI" in capsys.readouterr().err


def test_update_command_check_still_publishing(capsys: pytest.CaptureFixture[str]) -> None:
    """UX M1: an answered-but-not-ready read names publishing, not a fault."""
    pending = update_mod.VersionCheck(
        installed="0.27.0", latest=None, behind=False, pending_version="0.28.0"
    )
    with (
        patch.object(update_mod, "check_latest", return_value=pending),
        patch.object(update_mod, "refresh_mobile_after_upgrade") as refresh,
    ):
        assert update_command(check=True) == 1
        refresh.assert_not_called()
    err = capsys.readouterr().err
    assert "0.28.0" in err
    assert "still publishing" in err
    assert "could not reach PyPI" not in err


def test_update_command_already_latest(capsys: pytest.CaptureFixture[str]) -> None:
    """Nothing to INSTALL is not nothing to do.

    This test used to assert that the daemon refresh was NOT called on this path,
    which was the bug rather than the contract (serve-reload review round 1, R1-2): the
    reporting machine printed exactly this line, returned 0, and left its backend
    on a build four releases old. The canary is now the SERVICES STAGE, and it is
    asserted to run — with the install itself untouched, which is what "is the
    latest" still means.
    """
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.27.0", False)),
        patch.object(update_mod, "perform_upgrade") as perform,
        patch.object(update_mod, "_services_stage") as stage,
    ):
        assert update_command(check=False) == 0
        perform.assert_not_called()
        stage.assert_called_once_with()
    out = capsys.readouterr().out.strip().splitlines()
    assert out[0].startswith("Update discovery:")
    assert out[1] == "local-operator 0.27.0 is the latest"
    # The machine-readable report line rides AFTER every human line (additive:
    # the desktop app parses it; see update._emit_update_report).
    report = json.loads(out[-1])["update_report"]
    assert report["install_version"] == "0.27.0"
    assert report["target"] == "0.27.0"


def test_update_command_upgrades(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.28.0", True)),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "perform_upgrade", return_value="0.28.0") as upgrade,
        patch.object(
            update_mod, "refresh_mobile_after_upgrade", return_value=MobileRefresh(kind="skipped")
        ) as refresh,
    ):
        assert update_command(check=False) == 0
        upgrade.assert_called_once()
        refresh.assert_called_once()
    captured = capsys.readouterr()
    assert "local-operator 0.27.0 (latest is 0.28.0)" in captured.out
    assert "upgrading via uv tool…" in captured.out
    assert "installed 0.28.0" in captured.out
    assert "mobile" not in captured.out
    assert captured.err == ""


def _serve_record(version: str, source_ref: str = "") -> Any:
    """The two fields ``services._serves_current_build`` reads from a serve record."""
    return types.SimpleNamespace(version=version, source_ref=source_ref)


@pytest.mark.parametrize(
    ("kind", "serve", "plists", "advised"),
    [
        (InstallKind.PIPX, {1: _serve_record("0.27.0")}, [], True),
        (InstallKind.PIP, {}, [Path("/x/com.local-operator.mobile.plist")], True),
        # Negative controls: nothing running, or an install that has a pointer.
        (InstallKind.PIPX, {}, [], False),
        (
            InstallKind.UV_TOOL,
            {1: _serve_record("0.27.0")},
            [Path("/x/com.local-operator.mobile.plist")],
            False,
        ),
    ],
)
def test_update_command_advises_how_daemons_follow_an_in_place_upgrade(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    kind: InstallKind,
    serve: dict[int, object],
    plists: list[Path],
    advised: bool,
) -> None:
    """pipx/pip upgrade in place, so the services stage cannot move anything and its own
    "run the update from the install that owns them" is circular. Said once, only when a
    daemon is actually there to be left behind."""
    monkeypatch.setattr(update_mod, "_live_serve_records", lambda: serve)
    monkeypatch.setattr(update_mod, "_installed_daemon_plists", lambda: plists)
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.28.0", True)),
        patch.object(update_mod, "install_kind", return_value=kind),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "perform_upgrade", return_value="0.28.0"),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp("0.28.0", "")),
        patch.object(update_mod, "_roll_after_update", return_value=None),
        patch.object(update_mod, "refresh_daemons_after_upgrade", return_value=[]),
        # The suite stubs the refusal out; this cell is about what it SAYS.
        patch.object(update_mod, "_services_refusal", _REAL_SERVICES_REFUSAL),
    ):
        assert update_command(check=False) == 0
    err = capsys.readouterr().err
    if advised:
        # The REAL services stage runs here: its refusal is replaced by the advice (M1),
        # so the circular sentence must be gone and the advice said exactly once.
        assert err.count("`lop install migrate`") == 1
        assert "`lop services restart`" in err
        assert "run the update from the install that owns them" not in err
    else:
        assert "lop install migrate" not in err
    if kind is InstallKind.UV_TOOL:
        # Negative control: a non-owning uv tool keeps the refusal's own sentence.
        assert "run the update from the install that owns them" in err
    else:
        assert "run the update from the install that owns them" not in err


_ADVICE_MARK = "`lop install migrate`"
_PLIST = Path("/x/com.local-operator.mobile.plist")


def _update_stderr(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    latest: str,
    serve: dict[int, object],
    plists: list[Path],
    installs: bool,
    services: bool = True,
) -> str:
    """Run the real ``update_command`` and the REAL services stage; return stderr.

    The tree on disk (``tests.unit.pipx_disk``) is read by the real ``disk_build``, so
    the "is this daemon behind" verdict is the one a pipx machine reaches, not a stub.
    """
    monkeypatch.setattr(update_mod, "_live_serve_records", lambda: serve)
    monkeypatch.setattr(update_mod, "_installed_daemon_plists", lambda: plists)
    monkeypatch.setattr(update_mod, "_services_refusal", _REAL_SERVICES_REFUSAL)
    with (
        patch.object(
            update_mod,
            "check_latest",
            return_value=_check("0.127.14", latest, latest != "0.127.14"),
        ),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "perform_upgrade", return_value=latest) as upgrade,
        patch.object(update_mod, "_roll_after_update", return_value=None),
        patch.object(update_mod, "refresh_daemons_after_upgrade", return_value=[]),
    ):
        assert update_command(check=False, services=services) == 0
        assert upgrade.called is installs
    return capsys.readouterr().err


class TestInPlaceAdviceNeedsABehindDaemon:
    """M-1: the advice says daemons "are still on the previous build", so it may only print
    when one is. An update that installed nothing used to say it over a current fleet."""

    def test_nothing_installed_and_the_serve_is_current_says_nothing(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        run_as_pipx(monkeypatch, tmp_path, make_pipx_tree(tmp_path / "venv", "0.127.14"))
        err = _update_stderr(
            capsys,
            monkeypatch,
            latest="0.127.14",
            serve={7: _serve_record("0.127.14")},
            # A plist names no build, and nothing was installed to leave it behind.
            plists=[_PLIST],
            installs=False,
        )
        assert _ADVICE_MARK not in err
        assert "run the update from the install that owns them" not in err

    def test_a_serve_behind_the_stamp_is_advised_exactly_once(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        run_as_pipx(monkeypatch, tmp_path, make_pipx_tree(tmp_path / "venv", "0.127.14"))
        err = _update_stderr(
            capsys,
            monkeypatch,
            latest="0.127.14",
            serve={7: _serve_record("0.127.13")},
            plists=[],
            installs=False,
        )
        assert err.count(_ADVICE_MARK) == 1
        assert "run the update from the install that owns them" not in err

    def test_an_install_in_this_run_advises_for_a_plist_only_machine(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        run_as_pipx(monkeypatch, tmp_path, make_pipx_tree(tmp_path / "venv", "0.127.15"))
        err = _update_stderr(
            capsys,
            monkeypatch,
            latest="0.127.15",
            serve={},
            plists=[_PLIST],
            installs=True,
        )
        assert err.count(_ADVICE_MARK) == 1

    def test_no_services_says_it_once_for_an_install_and_never_for_a_no_op(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        run_as_pipx(monkeypatch, tmp_path, make_pipx_tree(tmp_path / "venv", "0.127.15"))
        err = _update_stderr(
            capsys,
            monkeypatch,
            latest="0.127.15",
            serve={},
            plists=[_PLIST],
            installs=True,
            services=False,
        )
        assert err.count(_ADVICE_MARK) == 1

    def test_an_editable_install_keeps_its_own_refusal_and_gets_no_advice(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Negative control: the advice is the pipx/pip sentence, never an editable's.
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.EDITABLE)
        err = _update_stderr(
            capsys,
            monkeypatch,
            latest="0.127.14",
            serve={7: _serve_record("0.127.13")},
            plists=[_PLIST],
            installs=False,
        )
        assert _ADVICE_MARK not in err
        assert "run the update from the install that owns them" in err


def test_main_dispatches_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update", "--check"])
    with patch("local_operator.update.update_command", return_value=2) as cmd:
        assert main() == 2
        cmd.assert_called_once_with(
            check=True,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot=None,
            target_version=None,
            services=True,
            allow_downgrade=False,
            roll=True,
        )


def test_main_dispatches_update(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update"])
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot=None,
            target_version=None,
            services=True,
            allow_downgrade=False,
            roll=True,
        )


def test_main_dispatches_the_service_only_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--services-only`` reaches the repair, which is the upgrade child's argv.

    The flag is hidden because nobody types it: it exists so the child an upgrade
    spawns does not bounce the mobile daemon its caller is about to bounce. Wired
    end to end here (parse → dispatch), because a flag the child is spawned with and
    the parser does not accept is an unhandled-argument crash on every upgrade.
    """
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update", "--refresh-daemons", "--services-only"])
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=True,
            services_only=True,
            refresh_mobile=False,
            from_snapshot=None,
            target_version=None,
            services=True,
            allow_downgrade=False,
            roll=True,
        )


def test_main_dispatches_the_mobile_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--refresh-mobile`` reaches the repair — the mobile half's own child.

    Hidden like its sibling: ``lop update`` spawns it from the newly installed
    wheel so the mobile daemon's own LaunchAgent is rendered by THIS build and
    the daemon is bounced right after (one actor, one bounded retry). Wired end
    to end (parse → dispatch), because a flag the child is spawned with and the
    parser does not accept is an unhandled-argument crash on every upgrade.
    """
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update", "--refresh-mobile"])
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=True,
            from_snapshot=None,
            target_version=None,
            services=True,
            allow_downgrade=False,
            roll=True,
        )


def test_main_dispatches_from_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--from-snapshot`` reaches the installer, and ``--check`` refuses it."""
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update", "--from-snapshot", "main"])
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot="main",
            target_version=None,
            services=True,
            allow_downgrade=False,
            roll=True,
        )

    monkeypatch.setattr("sys.argv", ["lop", "update", "--check", "--from-snapshot", "main"])
    with patch("local_operator.update.update_command", return_value=1) as refused:
        assert main() == 1
        refused.assert_called_once()


def test_main_dispatches_allow_downgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--allow-downgrade`` reaches the installer as the deliberate rollback.

    Parse → dispatch end to end: the flag is the only way past the
    strictly-older refusal on the snapshot path
    (update.classify_snapshot_downgrade), so a flag the parser accepts and the
    dispatch drops would strand the override — the refusal would name a command
    that does nothing.
    """
    from local_operator.cli import main

    monkeypatch.setattr(
        "sys.argv", ["lop", "update", "--from-snapshot", "v0.9.8", "--allow-downgrade"]
    )
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot="v0.9.8",
            target_version=None,
            services=True,
            allow_downgrade=True,
            roll=True,
        )


def test_main_dispatches_no_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--no-services`` reaches the installer as the escape hatch it is.

    The default is to finish the job (move the serves onto the new build); the
    flag is what a caller that will start the daemons itself uses, so it has to
    survive the CLI rather than only existing in the function's signature.
    """
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update", "--no-services"])
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot=None,
            target_version=None,
            services=False,
            allow_downgrade=False,
            roll=True,
        )


def test_update_runs_the_services_stage_when_nothing_needs_installing(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """serve-reload R1-2: the reported bug, as a regression test.

    `lop update` on the reporting machine printed "0.59.0 is the latest" and
    returned 0 without reaching the daemon/services stage — because `behind` is a
    version-string compare and the SERVICES are not versioned by the pointer at
    all. So the one machine this change exists for was the one machine where the
    change did nothing. The stage is idempotent (a daemon already on the current
    build is reported and not touched), so it runs on both paths.
    """
    from local_operator import update

    ran: list[str] = []
    monkeypatch.setattr(
        update,
        "check_latest",
        _check_latest_double("0.59.0", "0.59.0", False),
    )
    monkeypatch.setattr(update, "_services_stage", lambda: ran.append("services"))
    assert update.update_command() == 0
    assert ran == ["services"]
    assert "0.59.0 is the latest" in capsys.readouterr().out


def test_update_no_services_still_repairs_the_supervised_daemons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--no-services`` is the pre-change behaviour, not "do nothing"."""
    from local_operator import update

    ran: list[str] = []
    monkeypatch.setattr(
        update,
        "check_latest",
        _check_latest_double("0.59.0", "0.59.0", False),
    )
    monkeypatch.setattr(update, "_services_stage", lambda: ran.append("services"))
    monkeypatch.setattr(
        update, "refresh_daemons_after_upgrade", lambda: ran.append("daemons") or []
    )
    assert update.update_command(services=False) == 0
    assert ran == ["daemons"]


def test_services_stage_on_a_generation_install_moves_the_supervised_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D1: ONE owner for the sequence, and the generation path is not exempt.

    The generation branch called `reload_serve_daemons(rolling=True)` alone, so a
    default `lop update` on this host's own layout never refreshed the supervised
    LaunchAgents: the mobile relay, browser bridge, tunnel and wakes units stayed
    on 0.71.5 through seven releases (0.73.1-0.73.10), and the phone kept serving
    the asks sheet of that build. The order asserted here is the contract
    `restart_services` owns: supervised units (from a child of the NEW build)
    first, the serve reloads after.
    """
    from local_operator import services, update

    order: list[str] = []
    calls: list[dict[str, object]] = []

    def daemons() -> list[update.DaemonRefresh]:
        order.append("daemons")
        return [
            update.DaemonRefresh(
                "service daemons",
                statuses=(update.DaemonStatus("mobile", "refreshed"),),
            )
        ]

    def serve(**kwargs: object) -> list[object]:
        order.append("serve")
        calls.append(kwargs)
        return []

    monkeypatch.setattr(update, "_is_generation_install", lambda _root=None: True)
    monkeypatch.setattr(update, "_live_serve_records", lambda: {})
    monkeypatch.setattr(update, "refresh_daemons_after_upgrade", daemons)
    monkeypatch.setattr(services, "reload_serve_daemons", serve)

    report = update._services_stage()

    assert set(order) == {
        "daemons",
        "serve",
    }, "both supervised units and serve must move on this path"
    # The update also hands the serve move its bounded background retry (fix B).
    assert calls == [
        {
            "wait_s": services.RELOAD_WAIT_S,
            "rolling": True,
            "schedule_retry": update.schedule_serve_move_retry,
        }
    ]
    assert report.daemons == (update.DaemonStatus("mobile", "refreshed"),)


def test_services_stage_on_a_mutable_install_keeps_the_non_rolling_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutable twin: same sequence, and the rolling contract stays OFF.

    A pip/uv mutable install has no generations to roll through; passing
    ``rolling=True`` there would advertise a contract the layout cannot honour.
    """
    from local_operator import services, update

    order: list[str] = []
    calls: list[dict[str, object]] = []
    statuses = (update.DaemonStatus("tunnel", "already"),)

    monkeypatch.setattr(update, "_is_generation_install", lambda _root=None: False)
    monkeypatch.setattr(update, "_live_serve_records", lambda: {})
    monkeypatch.setattr(
        update,
        "refresh_daemons_after_upgrade",
        lambda: order.append("daemons")
        or [update.DaemonRefresh("service daemons", statuses=statuses)],
    )
    monkeypatch.setattr(
        services,
        "reload_serve_daemons",
        lambda **kwargs: order.append("serve") or calls.append(kwargs) or [],
    )

    report = update._services_stage()

    assert set(order) == {"daemons", "serve"}
    # The update also hands the serve move its bounded background retry (fix B).
    assert calls == [
        {
            "wait_s": services.RELOAD_WAIT_S,
            "rolling": False,
            "schedule_retry": update.schedule_serve_move_retry,
        }
    ]
    assert report.daemons == statuses


def test_rolling_receipt_lists_every_supervised_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: a receipt row per supervised unit, not just the pending ones.

    The receipt said nothing at all about a generation install's supervised
    units — its `services` list held only serving rows and pending ones — so the
    seven-release staleness was not visible in the operation record either.
    ``central_services_complete`` is False HERE because one reported unit
    ``failed`` and the serving census was unreadable; the field is computed from
    those rows (see the completion tests below), not a constant.
    """
    from local_operator import update

    stage = update.StageReport(
        daemons=(
            update.DaemonStatus("browser bridge", "refreshed"),
            update.DaemonStatus("mobile", "already"),
            update.DaemonStatus("tunnel", "failed"),
        )
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [])
    monkeypatch.setattr(update, "current_generation", lambda: None)

    rolling = update._rolling_receipt(None, stage)

    rows = {row["name"]: row for row in rolling["services"]}
    assert rows == {
        "browser bridge": {"name": "browser bridge", "state": "refreshed", "reason": ""},
        "mobile": {"name": "mobile", "state": "already", "reason": ""},
        "tunnel": {"name": "tunnel", "state": "failed", "reason": ""},
    }
    assert rolling["central_services_complete"] is False
    # The sibling names WHICH condition failed, so the boolean cannot read as
    # an observation the run never made.
    assert "daemon tunnel failed" in rolling["central_services_incomplete_reason"]


def test_rolling_receipt_reports_central_completion_from_measured_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole conjunction, measured: five refreshed units and a moved serve.

    This is the 2026-10-24 shape the old constant got wrong: `core_installed`
    was true and serve HAD moved, while `central_services_complete` still said
    False because the field was a literal. Completion is now derived from the
    same rows the report carries.
    """
    from types import SimpleNamespace

    from local_operator import services, update
    from local_operator.server import registry as serve_registry

    stage = update.StageReport(
        daemons=(
            update.DaemonStatus("mobile", "refreshed"),
            update.DaemonStatus("browser bridge", "refreshed"),
            update.DaemonStatus("tunnel", "already"),
        )
    )
    record = SimpleNamespace(
        pid=4242, instance_id="instance-token", version="0.89.0", prefix=str(tmp_path)
    )
    # The listing brackets ``scan``; a row with no file on disk is the
    # unreadable-census signal, which is a different case (tested below).
    (tmp_path / "run" / "serve").mkdir(parents=True)
    (tmp_path / "run" / "serve" / "4242.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(update, "_config_roots", lambda: [tmp_path])
    monkeypatch.setattr(update, "current_generation", lambda: tmp_path)
    monkeypatch.setattr(update, "_generation_install_root", lambda _current: tmp_path)
    monkeypatch.setattr(serve_registry, "scan", lambda root, reap=False: [(record, "live")])
    monkeypatch.setattr(
        services,
        "probe_address",
        lambda _record: SimpleNamespace(verdict=services.SERVING, detail=""),
    )

    rolling = update._rolling_receipt(tmp_path, stage)

    assert rolling["central_services_complete"] is True
    assert rolling["central_services_incomplete_reason"] == ""
    assert rolling["serving_measured"] is True
    assert [row["state"] for row in rolling["services"] if "pid" in row] == ["current"]


def test_rolling_receipt_names_an_empty_serving_census_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listing that READ cleanly and found nothing is not "unreadable".

    ``serving_measured`` stays False — empty discovery never proves no
    pre-protocol API is serving — but the reason must say what was observed
    (review round 1, B3).
    """
    from local_operator import update

    stage = update.StageReport(daemons=(update.DaemonStatus("mobile", "refreshed"),))
    monkeypatch.setattr(update, "_config_roots", lambda: [])
    monkeypatch.setattr(update, "current_generation", lambda: None)

    rolling = update._rolling_receipt(None, stage)

    assert rolling["central_services_complete"] is False
    assert rolling["central_services_incomplete_reason"] == "no serving rows discovered"


def test_rolling_receipt_names_an_unreadable_serving_census(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A census whose scan raised can never prove completion."""
    from local_operator import update
    from local_operator.server import registry as serve_registry

    stage = update.StageReport(daemons=(update.DaemonStatus("mobile", "refreshed"),))
    monkeypatch.setattr(update, "_config_roots", lambda: [tmp_path / "run"])
    monkeypatch.setattr(update, "current_generation", lambda: None)
    monkeypatch.setattr(
        serve_registry,
        "scan",
        lambda root, reap=False: (_ for _ in ()).throw(OSError("unreadable")),
    )

    rolling = update._rolling_receipt(None, stage)

    assert rolling["central_services_complete"] is False
    assert "serving census unreadable" in rolling["central_services_incomplete_reason"]


def test_rolling_receipt_does_not_call_unsupervised_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``unsupervised`` is its own word; the reason must use it (B3)."""
    from local_operator import update

    stage = update.StageReport(
        daemons=(
            update.DaemonStatus("mobile", "unsupervised"),
            update.DaemonStatus("tunnel", "refreshed"),
        )
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [])
    monkeypatch.setattr(update, "current_generation", lambda: None)

    rolling = update._rolling_receipt(None, stage)

    assert rolling["central_services_complete"] is False
    assert "daemon mobile is unsupervised" in rolling["central_services_incomplete_reason"]
    assert "failed" not in rolling["central_services_incomplete_reason"]


def test_rolling_receipt_rejects_a_status_less_daemon_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry with no usable status is an unanswerable census, not a pass."""
    from local_operator import update

    stage = update.StageReport(
        daemons=(
            update.DaemonStatus("mobile", "refreshed"),
            update.DaemonStatus("service daemons", ""),  # type: ignore[arg-type]
        )
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [])
    monkeypatch.setattr(update, "current_generation", lambda: None)

    rolling = update._rolling_receipt(None, stage)

    assert rolling["central_services_complete"] is False
    assert "service daemons reported no usable status" in (
        rolling["central_services_incomplete_reason"]
    )


def _write_namespace_record(directory: Path, name: str, payload: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _session_payload(
    *,
    pid: int,
    session_id: str,
    install_root: Path | str,
    busy: bool,
    heartbeat_at: float | None = None,
) -> dict[str, Any]:
    from local_operator.session.runtime.types import SessionRecord

    return SessionRecord(
        pid=pid,
        kind="tui",
        session_id=session_id,
        conversation_name="census",
        cwd="/tmp",
        model_label="model",
        control_port=0,
        control_key="key",
        install_root=str(install_root),
        busy=busy,
        heartbeat_at=time.time() if heartbeat_at is None else heartbeat_at,
    ).to_json()


def _boot_payload(*, pid: int, session_id: str, install_root: Path | str) -> dict[str, Any]:
    from local_operator.session.runtime.journal import BootRecord

    return BootRecord(pid=pid, session_id=session_id, install_root=str(install_root)).to_json()


def test_rolling_receipt_measures_the_runtime_census_within_its_namespaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE REGRESSION (2026-10-24): the listing named ``run``, the scan ``run/mobile``.

    The old code compared ``<root>/run/*.json`` (0) with the rows
    ``registry.scan`` parsed (13) and always answered "unreadable" on a host with
    sessions, so ``central_services_complete`` could never be true. This root has
    one live mobile record and two boot records: the mobile record and its own
    boot record are ONE runtime (deduped by session id), the second boot record is
    a runtime in its pre-heartbeat window and is counted once.
    """
    from local_operator import update

    stable = tmp_path / "lop"
    image = stable / "generations" / "20261024T000000Z-0.90.0"
    old = stable / "generations" / "20261024T121337Z-0.88.4"
    for generation in (image, old):
        (generation / "tools" / "local-operator").mkdir(parents=True)
    config_root = tmp_path / "config"
    live = os.getpid()  # this process is alive: the registry will call it live
    _write_namespace_record(
        config_root / "run" / "mobile",
        f"{live}.json",
        _session_payload(
            pid=live,
            session_id="session-busy",
            install_root=old / "tools" / "local-operator",
            busy=True,
        ),
    )
    # Same session's boot record: one runtime, not two.
    _write_namespace_record(
        config_root / "run" / "host",
        f"{live}.json",
        _boot_payload(
            pid=live, session_id="session-busy", install_root=old / "tools" / "local-operator"
        ),
    )
    # A runtime that has not heartbeated yet: visible only in run/host. A
    # DIFFERENT pid, because a runtime is a process — the census dedupes by pid,
    # so reusing this process's pid would make it the same runtime.
    booting = os.getppid()
    _write_namespace_record(
        config_root / "run" / "host",
        f"{booting}.json",
        _boot_payload(
            pid=booting,
            session_id="session-booting",
            install_root=old / "tools" / "local-operator",
        ),
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [config_root])
    monkeypatch.setattr(update, "_STABLE_ROOT", str(stable))
    monkeypatch.setattr(update, "current_generation", lambda: image)

    rolling = update._rolling_receipt(image, update.StageReport())

    runtimes = rolling["runtimes"]
    assert runtimes["measured"] is True
    assert runtimes["known_old_busy"] == 1, "the live busy session on the old generation"
    assert runtimes["known_old_idle"] == 1, "the pre-heartbeat runtime, deduped from the mobile row"
    assert runtimes["unknown"] == 0
    # Idle old-generation runtimes leave on their own soft refresh, so the
    # receipt calls them retiring; the busy one is not (update-parity item 4).
    assert runtimes["retiring"] == 1


def test_rolling_receipt_names_each_unreadable_runtime_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A torn record is a gap the reason can locate, not a silent zero."""
    from local_operator import update

    stable = tmp_path / "lop"
    image = stable / "generations" / "20261024T000000Z-0.90.0"
    (image / "tools" / "local-operator").mkdir(parents=True)
    config_root = tmp_path / "config"
    live = os.getpid()
    _write_namespace_record(
        config_root / "run" / "mobile",
        f"{live}.json",
        _session_payload(
            pid=live,
            session_id="session-live",
            install_root=image / "tools" / "local-operator",
            busy=False,
        ),
    )
    _write_namespace_record(config_root / "run" / "mobile", "torn.json", {"pid": "not-a-pid"})
    monkeypatch.setattr(update, "_config_roots", lambda: [config_root])
    monkeypatch.setattr(update, "_STABLE_ROOT", str(stable))
    monkeypatch.setattr(update, "current_generation", lambda: image)

    rolling = update._rolling_receipt(image, update.StageReport())

    assert rolling["runtimes"]["measured"] is False
    assert rolling["runtimes"]["known_old_busy"] is None
    assert rolling["runtimes"]["retiring"] is None, "an unmeasured census claims no retiring"
    reason = rolling["central_services_incomplete_reason"]
    assert "runtime census unreadable" in reason
    assert "run/mobile" in reason, "the reason names the namespace to look at"


def test_rolling_receipt_counts_a_wedged_runtime_in_its_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1: ``wedged`` is a LIVE PROCESS whose owner stopped beating.

    Only ``stale`` means the pid is gone. A wedged runtime on an old generation
    is exactly the population ``known_old_busy`` exists for; dropping it made the
    base's ``unknown: 1`` become ``unknown: 0`` — a census that lost a runtime.
    """
    from local_operator import update
    from local_operator.session.runtime.types import HEARTBEAT_TIMEOUT_S

    stable = tmp_path / "lop"
    image = stable / "generations" / "20261024T000000Z-0.90.0"
    old = stable / "generations" / "20261024T121337Z-0.88.4"
    for generation in (image, old):
        (generation / "tools" / "local-operator").mkdir(parents=True)
    config_root = tmp_path / "config"
    live = os.getpid()
    _write_namespace_record(
        config_root / "run" / "mobile",
        f"{live}.json",
        _session_payload(
            pid=live,
            session_id="session-wedged",
            install_root=old / "tools" / "local-operator",
            busy=True,
            heartbeat_at=time.time() - (HEARTBEAT_TIMEOUT_S + 60),
        ),
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [config_root])
    monkeypatch.setattr(update, "_STABLE_ROOT", str(stable))
    monkeypatch.setattr(update, "current_generation", lambda: image)

    rolling = update._rolling_receipt(image, update.StageReport())

    runtimes = rolling["runtimes"]
    assert runtimes["measured"] is True
    assert runtimes["known_old_busy"] == 1
    assert runtimes["unknown"] == 0


def test_rolling_receipt_reports_an_obstructed_runtime_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-3: a regular file where ``run/mobile`` should be is a gap, not a zero."""
    from local_operator import update

    stable = tmp_path / "lop"
    image = stable / "generations" / "20261024T000000Z-0.90.0"
    (image / "tools" / "local-operator").mkdir(parents=True)
    config_root = tmp_path / "config"
    (config_root / "run").mkdir(parents=True)
    (config_root / "run" / "mobile").write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(update, "_config_roots", lambda: [config_root])
    monkeypatch.setattr(update, "_STABLE_ROOT", str(stable))
    monkeypatch.setattr(update, "current_generation", lambda: image)

    rolling = update._rolling_receipt(image, update.StageReport())

    assert rolling["runtimes"]["measured"] is False
    reason = rolling["central_services_incomplete_reason"]
    assert "run/mobile" in reason and "not a directory" in reason


def test_rolling_receipt_counts_only_live_boot_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-4: a boot record left by an unclean exit is not a runtime."""
    from local_operator import update

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()  # reaped: this pid is provably gone
    stable = tmp_path / "lop"
    image = stable / "generations" / "20261024T000000Z-0.90.0"
    old = stable / "generations" / "20261024T121337Z-0.88.4"
    for generation in (image, old):
        (generation / "tools" / "local-operator").mkdir(parents=True)
    config_root = tmp_path / "config"
    _write_namespace_record(
        config_root / "run" / "host",
        f"{dead.pid}.json",
        _boot_payload(
            pid=dead.pid,
            session_id="session-dead",
            install_root=old / "tools" / "local-operator",
        ),
    )
    live = os.getpid()
    _write_namespace_record(
        config_root / "run" / "host",
        f"{live}.json",
        _boot_payload(
            pid=live,
            session_id="session-booting",
            install_root=old / "tools" / "local-operator",
        ),
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [config_root])
    monkeypatch.setattr(update, "_STABLE_ROOT", str(stable))
    monkeypatch.setattr(update, "current_generation", lambda: image)

    rolling = update._rolling_receipt(image, update.StageReport())

    runtimes = rolling["runtimes"]
    assert runtimes["measured"] is True
    assert runtimes["known_old_idle"] == 1, "only the live boot record counts"
    assert runtimes["unknown"] == 0


def test_rolling_receipt_survives_a_record_naming_an_unreadable_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-2: ``Path.resolve()`` can raise; the census degrades, the report prints.

    A path this build cannot resolve (measured shapes: OSError ELOOP for a
    symlink loop, ValueError for a NUL byte) used to escape the boot loop and
    take the frozen report line with it. The NUL payload is used here because it
    is the deterministic shape on this interpreter.
    """
    from local_operator import update

    stable = tmp_path / "lop"
    image = stable / "generations" / "20261024T000000Z-0.90.0"
    (image / "tools" / "local-operator").mkdir(parents=True)
    config_root = tmp_path / "config"
    live = os.getpid()
    _write_namespace_record(
        config_root / "run" / "host",
        f"{live}.json",
        _boot_payload(pid=live, session_id="session-broken", install_root="/tmp/bad\x00path"),
    )
    monkeypatch.setattr(update, "_config_roots", lambda: [config_root])
    monkeypatch.setattr(update, "_STABLE_ROOT", str(stable))
    monkeypatch.setattr(update, "current_generation", lambda: image)

    rolling = update._rolling_receipt(image, update.StageReport())

    assert rolling["runtimes"]["measured"] is False
    reason = rolling["central_services_incomplete_reason"]
    assert "run/host" in reason and "could not read" in reason


def test_the_services_stage_refuses_an_install_that_is_not_this_machines(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """serve-reload R3-2: the guard must ask ownership, not just install kind.

    Asking only "is this an installation at all" let a pip-installed `lop update`
    on a uv-tool machine reload the fleet that install owns. Harmless in
    destination — everything converges on the shared pointer — but not in
    authority, and a spurious reload cuts the app's relay for nothing.
    """
    import sys as sys_mod
    from pathlib import Path

    from local_operator import services, update
    from local_operator.update import InstallKind

    called: list[str] = []
    monkeypatch.setattr(update, "_services_refusal", _REAL_SERVICES_REFUSAL)
    monkeypatch.setattr(update, "install_kind", _install_kind_double(InstallKind.UV_TOOL))
    monkeypatch.setattr(update, "stable_root", lambda: Path("/nowhere/lop"))
    monkeypatch.setattr(sys_mod, "prefix", "/usr/local/lib/python3.12/site-packages")
    monkeypatch.setattr(services, "restart_services", lambda **k: called.append("ran"))
    update._services_stage()
    assert called == []
    assert "is not one of this machine's install generations" in capsys.readouterr().err


def test_update_command_moves_the_services_on_the_upgrade_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve-reload R4-1's regression: the caller that just flipped the pointer is SUPERSEDED.

    ``perform_upgrade`` installs into a new generation and flips the pointer **in
    this same process** — nothing re-execs — so the guard's first attempt, which
    compared ``sys.prefix`` with the generation the pointer names, refused the one
    caller that had actually performed the upgrade. `lop update` then moved the
    tree, moved no service, and reported success: the reported bug, restored one
    generation later.

    This drives `update_command` itself rather than `_services_stage`, because the
    module's autouse fixture hides the guard from `update_command` (serve-reload R4-3) — the
    path that broke has to be the path under test.
    """
    import sys as sys_mod

    from local_operator import update
    from local_operator.update import InstallKind

    generations = tmp_path / "lop" / "generations"
    superseded = generations / "20260101T000000Z-0.1.0" / "tools" / "local-operator"
    superseded.mkdir(parents=True)
    # The pointer has already moved on, and this process is still the old build.
    current = generations / "20260102T000000Z-0.2.0"
    current.mkdir(parents=True)
    # THE POINTER IS ACTUALLY CREATED, so the pre-fix failure is the one this
    # docstring narrates — "is not the install the pointer names" — rather than the
    # "the install pointer names no build" a missing symlink produces (serve-reload
    # serve-reload review round 5, R5-4). A regression test whose failure mode is a different
    # refusal is one that would keep passing if the real check were deleted.
    (tmp_path / "lop" / "current").symlink_to(current)

    ran: list[str] = []
    monkeypatch.setattr(update, "_services_refusal", _REAL_SERVICES_REFUSAL)
    monkeypatch.setattr(update, "install_kind", _install_kind_double(InstallKind.UV_TOOL))
    monkeypatch.setattr(update, "stable_root", lambda: tmp_path / "lop")
    monkeypatch.setattr(sys_mod, "prefix", str(superseded))
    monkeypatch.setattr(
        update,
        "check_latest",
        _check_latest_double("0.2.0", "0.2.0", False),
    )
    # A generation install now moves its serve daemons through the rolling
    # reload request (its own no-kill contract), not the legacy restart_services
    # path. The regression's INTENT is unchanged: the caller that performed the
    # upgrade must not be refused, and the fleet must be asked to move.
    monkeypatch.setattr(
        "local_operator.services.reload_serve_daemons",
        lambda **k: ran.append("ran") or [],
    )
    assert update.update_command() == 0
    assert ran == ["ran"], "the stage refused the caller that performed the upgrade"


@pytest.mark.parametrize("kind", [InstallKind.EDITABLE, InstallKind.UNKNOWN])
def test_the_services_stage_refuses_a_checkout(
    kind: InstallKind, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """serve-reload R2-1's sentence: a worktree does not own this machine's services.

    Before the services stage existed this was unreachable by construction (a
    checkout that was behind hit `editable_refusal`; one that was not behind
    returned early). Wiring the stage to the "nothing to install" path is what
    opened it, and the consequence was measured in review — an editable caller
    classifies every daemon as stale and signals the serve fleet.
    """
    from local_operator import services, update

    called: list[str] = []
    monkeypatch.setattr(update, "_services_refusal", _REAL_SERVICES_REFUSAL)
    monkeypatch.setattr(update, "install_kind", _install_kind_double(kind))
    monkeypatch.setattr(services, "restart_services", lambda **k: called.append("ran"))
    update._services_stage()
    assert called == []
    assert "does not own this machine's services" in capsys.readouterr().err


def test_a_generation_of_this_install_may_proceed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard must not refuse the callers it exists for — either of them.

    Both shapes are real, and the second is the one serve-reload R4-1 was about:

    * steady state — `lop` invoked through `current`;
    * the superseded build — the process that has just performed the upgrade.

    Checked against the REAL install on this machine before this was written: the
    `current` generation's `lop` has `sys.prefix` inside `stable_root()/generations`.
    """
    import sys as sys_mod
    from pathlib import Path

    from local_operator import update
    from local_operator.update import InstallKind

    generations = tmp_path / "lop" / "generations"
    steady = generations / "20260102T000000Z-0.2.0" / "tools" / "local-operator"
    superseded = generations / "20260101T000000Z-0.1.0" / "tools" / "local-operator"
    steady.mkdir(parents=True)
    superseded.mkdir(parents=True)

    monkeypatch.setattr(update, "_services_refusal", _REAL_SERVICES_REFUSAL)
    monkeypatch.setattr(update, "install_kind", _install_kind_double(InstallKind.UV_TOOL))
    monkeypatch.setattr(update, "stable_root", lambda: tmp_path / "lop")
    monkeypatch.setattr(sys_mod, "prefix", str(steady))
    assert update._services_refusal() is None
    # The `generations` root itself is not an install, only what lives under it.
    assert update._services_refusal(prefix=Path(generations)) is not None
    monkeypatch.setattr(sys_mod, "prefix", str(superseded))
    assert update._services_refusal() is None


def test_main_dispatches_services_status(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """``lop services status`` prints what it finds and changes nothing."""
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "services", "status"])
    with patch("local_operator.services.status_lines", return_value=["line one"]):
        assert main() == 0
    assert capsys.readouterr().out.strip() == "line one"


def test_main_dispatches_services_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """``restart`` runs the fleet stage, and ``--wait`` reaches it."""
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "services", "restart"])
    with patch("local_operator.services.restart_services", return_value=[]) as restart:
        assert main() == 0
    restart.assert_called_once_with()

    monkeypatch.setattr("sys.argv", ["lop", "services", "restart", "--wait", "5"])
    with patch("local_operator.services.restart_services", return_value=[]) as waited:
        assert main() == 0
    waited.assert_called_once_with(wait_s=5.0)


def test_main_refuses_an_unknown_services_verb(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """A bare ``lop services`` names its verbs instead of doing something.

    It returns 2 rather than raising through ``parser.error`` (design review D8):
    ``parser.error`` dumped the WHOLE program's usage here — every verb of ``lop``
    under a second ``usage:`` prefix — when the thing that was mistyped is a
    subcommand of this one group. 2 keeps a usage error distinct from the 1 the
    sibling ``install`` group returns for its own, which this deliberately mirrors.
    """
    import argparse

    from local_operator.cli import build_cli_parser, main

    # The synopsis is a hand-written string in ``main``; derive the expected verb
    # list from the parser itself so adding a verb (``heavy`` did) fails here only
    # when the synopsis forgot it, not every time the group grows.
    def _subparsers(
        parser: argparse.ArgumentParser,
    ) -> argparse._SubParsersAction[argparse.ArgumentParser]:
        return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))

    services = _subparsers(build_cli_parser()).choices["services"]
    verbs = ", ".join(_subparsers(services).choices)

    monkeypatch.setattr("sys.argv", ["lop", "services"])
    assert main() == 2
    err = capsys.readouterr().err
    assert "heavy" in verbs, "the derivation must still see the verb this PR added"
    assert err.strip() == f"usage: lop services {{{verbs}}}"
    assert "{credential,config,agents" not in err, "the whole program's verb list"


@pytest.mark.parametrize(
    "argv,name",
    [
        (["lop", "install", "status"], "status"),
        (["lop", "install", "prune"], "prune"),
        (["lop", "install", "migrate"], "migrate"),
    ],
)
def test_main_dispatches_install_verbs(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], name: str
) -> None:
    """``lop install`` is wired to the layout's own commands.

    The verbs live in ``update`` and the dispatch lives in ``cli``, so a rename
    on either side leaves a subcommand that parses and then quietly does
    nothing — which for ``migrate`` means a machine that never adopts the layout.
    """
    from local_operator.cli import main

    seen: list[tuple[str, object]] = []
    monkeypatch.setattr(
        "local_operator.update.install_status_command", lambda: seen.append(("status", None)) or 0
    )
    monkeypatch.setattr(
        "local_operator.update.install_prune_command",
        lambda **kwargs: seen.append(("prune", kwargs)) or 0,
    )
    monkeypatch.setattr(
        "local_operator.update.install_migrate_command",
        lambda: seen.append(("migrate", None)) or 0,
    )
    monkeypatch.setattr("sys.argv", argv)
    assert main() == 0
    assert [entry[0] for entry in seen] == [name]
    if name == "prune":
        # The retention policy is the DEFAULT, not a number repeated here: the
        # two must not be able to disagree about how many trees survive.
        assert seen[0][1] == {"keep": update_mod.DEFAULT_KEEP_GENERATIONS}


def test_main_refuses_a_non_numeric_keep_without_naming_a_python_symbol(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """R7-2: ``--keep foo`` printed ``invalid _generation_count value: 'foo'``.

    That is argparse's own template for a ``ValueError`` escaping the ``type=``
    callable, and it renders the FUNCTION'S NAME — a Python symbol on a CLI
    surface the generation PR had just cleaned of exactly that (design review D5
    removed the neighbouring one, a quoted ``None`` in the help text). The exit
    code and the usage line are unchanged: this is a bad option, not a crash.
    """
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "install", "prune", "--keep", "foo"])
    with pytest.raises(SystemExit) as refused:
        main()
    assert refused.value.code == 2
    captured = capsys.readouterr()
    assert "_generation_count" not in captured.err, captured.err
    assert "expected a whole number, got 'foo'" in captured.err, captured.err
    assert "usage: lop install prune" in captured.err, captured.err
    assert captured.out == ""


def test_main_dispatches_install_prune_keep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.cli import main

    seen: list[dict[str, object]] = []
    monkeypatch.setattr(
        "local_operator.update.install_prune_command",
        lambda **kwargs: seen.append(kwargs) or 0,
    )
    monkeypatch.setattr("sys.argv", ["lop", "install", "prune", "--keep", "3"])
    assert main() == 0
    assert seen == [{"keep": 3}]


def test_main_refuses_an_install_verb_it_does_not_have(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "install"])
    assert main() == 1
    assert "usage: lop install" in capsys.readouterr().err


class _FakePlist:
    """Reports existence without touching ``~/Library/LaunchAgents``."""

    def __init__(self, exists: bool) -> None:
        self._exists = exists

    def exists(self) -> bool:
        return self._exists


@contextmanager
def _upgrade_cmd():
    """Successful ``update_command`` path with the installer already done."""
    with (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.28.0", True)),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "perform_upgrade", return_value="0.28.0"),
    ):
        yield


def test_refresh_skipped_when_plist_absent() -> None:
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(False)),
        patch.object(update_mod, "_mobile_healthz_answers", return_value=False),
        patch("subprocess.run") as run,
    ):
        result = refresh_mobile_after_upgrade()
    assert result == MobileRefresh(kind="skipped")
    run.assert_not_called()


def test_refresh_unsupervised_when_live_without_plist() -> None:
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(False)),
        patch.object(update_mod, "_mobile_healthz_answers", return_value=True),
        patch("subprocess.run") as run,
    ):
        result = refresh_mobile_after_upgrade()
    assert result == MobileRefresh(kind="unsupervised")
    run.assert_not_called()


def test_refresh_restarts_via_new_distribution(branded_image) -> None:
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run,
    ):
        result = refresh_mobile_after_upgrade()
    assert result == MobileRefresh(kind="restarted")
    run.assert_called_once()
    # `SAFE_PATH_FLAG`, and BEFORE `-m`: this runs with no `cwd=`, so a bare
    # `-m` would restart the daemon through a checkout that merely happened to
    # be the update's working directory -- pre-upgrade code reporting success.
    # argv[0] is the role LABEL, so `executable=` must carry the interpreter:
    # a label with no image is a file the kernel would be asked to execute.
    assert run.call_args.args[0] == [
        procname.branded_argv0(procname.LABEL_MOBILE_RESTART),
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.update",
        "--refresh-mobile",
    ]
    # The image travels BESIDE the label and is always a real file — never the
    # label itself, which the kernel would try to execute. It is the branded
    # hardlink wherever one can be planted, and the interpreter where it cannot.
    image = run.call_args.kwargs["executable"]
    assert image != run.call_args.args[0][0]
    assert os.path.basename(image) in {procname.BRAND, os.path.basename(sys.executable)}


def test_refresh_failed_child_exit() -> None:
    completed = subprocess.CompletedProcess([], 1, stdout="", stderr="launchctl: no such service")
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", return_value=completed),
    ):
        result = refresh_mobile_after_upgrade()
    assert result.kind == "failed"
    assert "no such service" in result.error


def test_refresh_failed_missing_binary() -> None:
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", side_effect=FileNotFoundError("launchctl")),
    ):
        result = refresh_mobile_after_upgrade()
    assert result.kind == "failed"
    assert "launchctl" in result.error


def test_refresh_failed_timeout() -> None:
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=30)),
    ):
        result = refresh_mobile_after_upgrade()
    assert result == MobileRefresh(kind="failed", error="timed out")


def test_refresh_never_falls_back_to_path_lop() -> None:
    """M1: PATH ``lop`` is a different install, not this one.

    After ``uv tool upgrade`` the interpreter path can vanish; restarting a
    PATH ``lop`` would serve whatever build THAT install has while the
    update reports success. The refresh must fail honestly instead.
    """
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch.object(update_mod.sys, "executable", "/gone/python"),
        patch.object(Path, "exists", return_value=False),
        patch("shutil.which", return_value="/usr/local/bin/lop"),
        patch("subprocess.run") as run,
    ):
        result = refresh_mobile_after_upgrade()
    assert result.kind == "failed"
    assert "lop is not on PATH" not in result.error
    run.assert_not_called()


def test_refresh_failed_when_executable_gone() -> None:
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch.object(update_mod.sys, "executable", "/gone/python"),
        patch.object(Path, "exists", return_value=False),
        patch("subprocess.run") as run,
    ):
        result = refresh_mobile_after_upgrade()
    assert result.kind == "failed"
    assert "interpreter vanished" in result.error
    run.assert_not_called()


def test_refresh_reports_an_already_current_daemon_as_already() -> None:
    """D3: the child's skipped bounce reaches the parent as its own kind.

    The child prints ``daemon_report:{"name":"mobile","status":"already"}``
    when the running daemon's argv already names the generation ``current``
    points at. The parent must not read that rc-0 child as ``restarted``: that
    would claim a bounce nobody made, and it would add the "refresh the phone
    UI" line for a phone that never lost its connection.
    """
    completed = subprocess.CompletedProcess(
        [],
        0,
        stdout=update_mod._daemon_report_line("mobile", "already") + "\n",
        stderr="",
    )
    with (
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", return_value=completed),
    ):
        result = refresh_mobile_after_upgrade()
    assert result.kind == "already"
    # The machine line is not a human line: the summary must not echo it.
    assert result.lines == ()
    refresh = update_mod._mobile_daemon_refresh(result)
    assert refresh.statuses == (update_mod.DaemonStatus("mobile", "already"),)
    assert refresh.lines == (), "a skipped bounce must not claim the phone UI refresh"


class TestServiceDaemonRefresh:
    """The daemons ``lop-update`` used to leave behind, repaired by one child.

    The repair RENDERS a plist, so it cannot run in-process: the updater's own
    already-imported modules are the PREVIOUS build and would render the
    previous plist shape. Every assertion here is about that child and about
    what the summary says it did.
    """

    def test_nothing_installed_means_no_child_at_all(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty scan on a host the scan CAN address is silence.

        The platform is pinned to the launchd shape deliberately: since audit A24
        an empty scan on a host whose daemons are systemd units or scheduled
        tasks announces that it did not refresh them, which is the neighbouring
        case and has its own test. Without the pin this test would be asserting
        the macOS answer on a Linux runner, where the answer differs by design.
        """
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", True)
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[]),
            patch("subprocess.run") as run,
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        assert refresh == update_mod.DaemonRefresh("service daemons")
        assert refresh.lines == () and refresh.warnings == ()
        run.assert_not_called()

    def test_a_platform_without_launchd_says_so_instead_of_saying_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Silence reads as success, so a platform the scan cannot address speaks.

        The scan is ``~/Library/LaunchAgents``, so on Linux and Windows it finds
        nothing and the empty ``DaemonRefresh`` printed nothing at all — in the
        upgrade summary that is indistinguishable from "there was nothing to
        do", while a systemd unit or a scheduled task is still running the
        previous interpreter. Re-registering those units is a follow-up; what is
        pinned here is that the step reports what it did NOT do (audit A24).

        The scan is still CONSULTED (``return_value=[]`` is the real host's
        answer, not a bypass), because that is the function's own contract and
        the sibling macOS tests below patch the same seam to prove the child
        runs; what changes on this host is only the conclusion.
        """
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", False)
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[]),
            patch("subprocess.run") as run,
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()

        run.assert_not_called()
        assert refresh.warnings == ()
        assert len(refresh.lines) == 1
        assert "not refreshed" in refresh.lines[0]
        assert sys.platform in refresh.lines[0], "the line names this host's platform"
        assert "installer" in refresh.lines[0], "and the way to fix it"
        # The upgrade summary is read by tests that keep each step's own lines
        # apart (``test_update_command_upgrades`` pins that a skipped mobile
        # refresh prints nothing), so this sentence must not name a daemon.
        assert "mobile" not in refresh.lines[0]

    def test_a_linux_relay_unit_reaches_the_new_wheel_child(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The relay unit is the daemon this stage may refresh on Linux (2026-10-11).

        The drill's defect: on Linux the scan found nothing, the stage answered
        the A24 sentence, and a node's relay kept advertising the previous build
        while the install had moved. With the relay's unit installed the stage
        must spawn the same new-wheel child the macOS scan spawns — the child's
        own platform table (``_linux_refresh_steps``) then carries the relay's
        step — and parse its ``daemon_report:`` lines like any other platform's.
        """
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", False)
        monkeypatch.setattr(update_mod, "_linux_relay_unit_installed", lambda: True)
        completed = subprocess.CompletedProcess(
            [],
            0,
            stdout='daemon_report: {"name":"network relay","status":"already"}\n',
        )
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[]),
            patch("subprocess.run", return_value=completed) as run,
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()

        run.assert_called_once()
        assert "--services-only" in run.call_args.args[0], run.call_args.args[0]
        assert refresh.lines == ()
        assert refresh.statuses == (update_mod.DaemonStatus("network relay", "already"),)

    def test_a_linux_host_without_the_relay_unit_still_says_the_a24_sentence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Byte-identical to the shipped sentence — the pin is the whole point.

        A host with no relay unit still has nothing this child may refresh, so
        the honest A24 sentence must not be eaten by the Linux arm's arrival.
        """
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", False)
        monkeypatch.setattr(update_mod, "_linux_relay_unit_installed", lambda: False)
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[]),
            patch("subprocess.run") as run,
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()

        run.assert_not_called()
        assert refresh.lines == (
            "service daemons: not refreshed — this step rewrites launchd "
            f"agents, which only macOS has (this host is {update_mod.PLATFORM_LABEL}); "
            "re-run each supervised daemon's own installer to move its "
            "unit or task onto this build",
        )
        assert refresh.warnings == ()

    def test_an_installed_agent_is_repaired_whatever_the_platform_says(self, branded_image) -> None:
        """The platform branch decides the empty-scan answer, not whether to work.

        Gating the scan on macOS made the function's contract untestable off it:
        a host that HAS an agent to repair must reach the child, and that is what
        the four tests below assert. This one pins the boundary between them.
        """
        plist = Path("/tmp/Library/LaunchAgents/com.local-operator.tunnel.plist")
        completed = subprocess.CompletedProcess([], 0, stdout="tunnel daemon: refreshed\n")
        with (
            patch.object(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", False),
            patch.object(update_mod, "_installed_daemon_plists", return_value=[plist]),
            patch("subprocess.run", return_value=completed) as run,
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()

        run.assert_called_once()
        assert refresh.lines, "the repaired agent is reported"

    def test_the_child_is_the_new_wheel_and_is_named(self, branded_image) -> None:
        plist = Path("/tmp/Library/LaunchAgents/com.local-operator.tunnel.plist")
        completed = subprocess.CompletedProcess(
            [], 0, stdout="tunnel daemon: refreshed a stale LaunchAgent and restarted it\n"
        )
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[plist]),
            patch("subprocess.run", return_value=completed) as run,
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        # `SAFE_PATH_FLAG` before `-m`, like the mobile bounce: this runs with no
        # `cwd=`, so a bare `-m` would load a checkout the update happened to be
        # started in. The label is argv[0], so the image travels beside it.
        assert run.call_args.args[0] == [
            procname.branded_argv0(procname.LABEL_DAEMONS_REFRESH),
            SAFE_PATH_FLAG,
            "-m",
            "local_operator.update",
            "--refresh-daemons",
            # The caller owns the mobile half (review round 2, MINOR-2): the upgrade
            # bounces that daemon itself concurrently.
            "--services-only",
        ]
        # The image travels BESIDE the label and is always a real file — never
        # the label itself, which the kernel would try to execute. It is the
        # branded hardlink wherever one can be planted, and the interpreter
        # where it cannot.
        image = run.call_args.kwargs["executable"]
        assert image != run.call_args.args[0][0]
        assert os.path.basename(image) in {procname.BRAND, os.path.basename(sys.executable)}
        assert refresh.lines == ("tunnel daemon: refreshed a stale LaunchAgent and restarted it",)
        assert refresh.warnings == ()

    def test_a_nonzero_child_is_a_warning_not_a_failure(self) -> None:
        plist = Path("/tmp/Library/LaunchAgents/com.local-operator.wakes.plist")
        completed = subprocess.CompletedProcess([], 3, stdout="", stderr="error: boom\n")
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[plist]),
            patch("subprocess.run", return_value=completed),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        assert refresh.warnings == ("warning: could not refresh installed daemons: error: boom",)
        assert refresh.lines == ()

    def test_a_timeout_is_a_warning(self) -> None:
        """A kill with NOTHING announced still says a daemon may be STOPPED.

        The child can die before it announces anything (a wedge inside its first
        repair, or a build whose announcements predate these lines), and this is the
        sentence that has to stand on its own then. It may not name a daemon it does
        not know, and it may not lose the recovery 0.61.4's reload failure preserved.
        """
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[Path("/tmp/x")]),
            patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=1)),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        assert len(refresh.warnings) == 1
        warning = refresh.warnings[0]
        assert warning.startswith("warning: the daemon refresh did not finish within")
        assert "was stopped" in warning
        assert "may now be STOPPED" in warning
        assert "`lop tunnel install`" in warning, "the recovery is still named"

    def test_the_bound_names_the_daemon_the_child_was_repairing(self) -> None:
        """The killed child's own announcement is what makes the line actionable.

        REPRODUCED against a real launchd job before this fix (macOS 27.0.0,
        ``gui/501``, scratch label, a stale plist): the bound killed the child with
        the ``bootout`` already issued, the job left the domain, the plist was
        rewritten, and the upgrade's only line was *"warning: daemon refresh timed
        out"* — no daemon, no state, no recovery. The child is the only side that
        knows where it was, so its announcement comes back out of the output
        ``subprocess.run`` captured before the kill. It arrives as BYTES even under
        ``text=True`` (measured), which is why the fixture below is bytes.
        """
        stdout = (
            "refreshing: browser bridge :: lop browser install\n"
            "refreshing: tunnel :: lop tunnel install\n"
            'daemon_report: {"name":"browser bridge","status":"already"}\n'
        )
        expired = subprocess.TimeoutExpired(cmd="x", timeout=1, output=stdout.encode())
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[Path("/tmp/x")]),
            patch("subprocess.run", side_effect=expired),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        warning = refresh.warnings[0]
        assert "while the tunnel daemon was being repaired" in warning
        assert "run `lop tunnel install` to bring it back" in warning
        assert "browser" not in warning, "a completed daemon is not claimed in flight"

    def test_the_bound_names_every_daemon_left_in_flight(self) -> None:
        """Concurrent repairs: the sentence names the SET still in flight.

        With the steps running concurrently a kill can land mid-repair on more
        than one daemon; naming only the newest (the serial rule) would leave a
        possibly-stopped daemon unmentioned, so the one sentence names all of
        them and each one's own recovery command.
        """
        stdout = (
            "refreshing: browser bridge :: lop browser install\n"
            "refreshing: tunnel :: lop tunnel install\n"
        )
        expired = subprocess.TimeoutExpired(cmd="x", timeout=1, output=stdout.encode())
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[Path("/tmp/x")]),
            patch("subprocess.run", side_effect=expired),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        warning = refresh.warnings[0]
        assert "while the browser bridge, tunnel daemons were being repaired" in warning
        assert "`lop browser install`, `lop tunnel install`" in warning

    def test_a_half_written_announcement_names_no_daemon(self) -> None:
        """A marker the child was killed mid-write must not become a daemon's name.

        The daemon would be invented and the recovery command absent, which is a
        worse sentence than the one that admits it does not know.
        """
        expired = subprocess.TimeoutExpired(cmd="x", timeout=1, output=b"refreshing: tun")
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[Path("/tmp/x")]),
            patch("subprocess.run", side_effect=expired),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        assert "may now be STOPPED" in refresh.warnings[0]
        assert "while the" not in refresh.warnings[0]

    def test_a_healthy_run_does_not_print_the_announcements(self) -> None:
        """They are for a KILLED child, not for every upgrade.

        Both streams are filtered: the child writes the marker to stdout, and a
        summary that printed progress on every upgrade would be a new line of noise
        on a step that is deliberately silent when nothing changed.
        """
        completed = subprocess.CompletedProcess(
            [],
            0,
            stdout="refreshing: tunnel :: lop tunnel install\ntunnel daemon: refreshed\n",
            stderr="refreshing: tunnel :: lop tunnel install\nwarning: other\n",
        )
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[Path("/tmp/x")]),
            patch("subprocess.run", return_value=completed),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        assert refresh.lines == ("tunnel daemon: refreshed",)
        assert refresh.warnings == ("warning: other",)

    def test_a_dead_child_cannot_report_an_announcement_as_its_failure(self) -> None:
        """A non-zero exit whose last output is the marker reports the exit, not it.

        The annotations are this side's progress, never the child's answer — the
        failure detail is a sentence for the operator and an announcement is not one.
        """
        completed = subprocess.CompletedProcess(
            [], 3, stdout="refreshing: tunnel :: lop tunnel install\n", stderr=""
        )
        with (
            patch.object(update_mod, "_installed_daemon_plists", return_value=[Path("/tmp/x")]),
            patch("subprocess.run", return_value=completed),
        ):
            refresh = update_mod.refresh_service_daemons_after_upgrade()
        assert refresh.warnings == ("warning: could not refresh installed daemons: exit 3",)

    def test_the_child_announces_each_daemon_before_it_repairs_it(self, monkeypatch) -> None:
        """The announcement is written BEFORE the repair, and flushed.

        This is the whole mechanism: a kill can land at any point in a repair, so the
        line has to be out of the child's buffer before the first `launchctl` call of
        that daemon's reload — an announcement printed afterwards would never be read
        for the daemon that was actually down. Checked by snapshotting what the child
        had WRITTEN at the moment each repair ran, which is what the parent sees when
        it kills the pipe.

        THE STEPS RUN CONCURRENTLY, and that is proven STRUCTURALLY: all four
        repairs must be inside their bodies at once (a barrier), so a serial
        implementation breaks the barrier into the timeout and fails — no
        wall-clock makes this pass by luck. The same run pins the machine line of
        every daemon (the completion marker the parent's kill attribution reads
        and the report parses).
        """
        import io
        import threading
        from contextlib import redirect_stdout

        from local_operator import launchd
        from local_operator.browser_bridge import install as browser_install
        from local_operator.network import relay as relay_install
        from local_operator.team_bridge.connector import install as connector_install
        from local_operator.tunnels import install as tunnel_install
        from local_operator.vpn import install as vpn_install
        from local_operator.wakes import install as wakes_install

        written: dict[str, str] = {}
        buffer = io.StringIO()
        barrier = threading.Barrier(7)
        breached: list[bool] = []

        def repair_for(name: str):
            def repair() -> launchd.PlistRefresh:
                written[name] = buffer.getvalue()
                try:
                    barrier.wait(timeout=5)
                    breached.append(True)
                except threading.BrokenBarrierError:
                    breached.append(False)
                return launchd.PlistRefresh(name=name, kind="current")

            return repair

        monkeypatch.setattr(update_mod, "_repair_refusal", lambda: None)
        # THE PLATFORM TABLE'S macOS HALF (2026-10-11): the child now walks
        # ``_linux_refresh_steps`` off darwin, and this cell is about the macOS
        # rows — pinned rather than inferred from the runner (CI runs Linux).
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", True)
        for module, name in (
            (browser_install, "browser bridge"),
            (tunnel_install, "tunnel"),
            (wakes_install, "wakes supervisor"),
            (relay_install, "network relay"),
            (connector_install, "bridge connector"),
            (vpn_install, "vpn supervisor"),
        ):
            monkeypatch.setattr(module, "refresh_plist_if_stale", repair_for(name))
        # The secret broker's roll step (2026-11-21) runs in the same concurrent
        # walk; stubbed so no broker is touched.
        monkeypatch.setattr(update_mod, "_refresh_secret_broker", repair_for("secret broker"))

        with redirect_stdout(buffer):
            assert update_mod.daemons_refresh_command() == 0

        steps = update_mod._refresh_steps()
        names = tuple(name for name, _recovery, _repair in steps)
        assert names == (
            "browser bridge",
            "tunnel",
            "wakes supervisor",
            "network relay",
            "bridge connector",
            "vpn supervisor",
            "secret broker",
        )
        assert sorted(written) == sorted(names), "every daemon was repaired"
        assert len(breached) == len(names), "every repair reached the barrier"
        assert all(breached), "the repairs did not run concurrently"

        announcements = {
            name: update_mod._refresh_announcement(name, recovery)
            for name, recovery, _repair in steps
        }
        for name in names:
            # Already written when THIS repair runs: the marker is a position, and
            # a position read out of order would name the wrong daemon in the
            # killed child's report. With concurrent repairs a LATER daemon's
            # announcement may already be in the buffer (another thread), so only
            # the daemon's own line is asserted here.
            assert f"{announcements[name]}\n" in written[name]

        lines = buffer.getvalue().splitlines()
        for name in names:
            assert announcements[name] in lines
        machine = {
            line[len(update_mod._DAEMON_REPORT_PREFIX) :]
            for line in lines
            if line.startswith(update_mod._DAEMON_REPORT_PREFIX)
        }
        assert machine == {
            update_mod._daemon_report_line(name, "already")[len(update_mod._DAEMON_REPORT_PREFIX) :]
            for name in names
        }

    def test_the_two_halves_run_concurrently(self) -> None:
        """One stage: the services child and the mobile half start together.

        THE OLD SERIAL ORDER IS GONE (2026-09-30 design); what is kept is the
        per-daemon order — each daemon's plist before that daemon's bounce —
        which now holds by construction because each plist has one actor (the
        mobile child refreshes its own before bouncing; see
        ``test_the_mobile_unit_refreshes_its_own_plist_before_it_bounces``).

        Concurrency is proven STRUCTURALLY — both units started before either
        completes — because a wall-clock assertion would be a bet on machine
        load (AGENTS.md, "Timing, flakes"). A serial implementation deadlocks
        into the barrier timeout and fails. Both units are asserted to receive
        the SAME stage deadline, which is the mechanism the stage bounds itself
        with.
        """
        import threading

        started = threading.Barrier(2)
        seen: list[float] = []

        def services(*, deadline: float) -> update_mod.DaemonRefresh:
            seen.append(deadline)
            started.wait(timeout=5)
            return update_mod.DaemonRefresh("s")

        def mobile(*, deadline: float) -> update_mod.MobileRefresh:
            seen.append(deadline)
            started.wait(timeout=5)
            return update_mod.MobileRefresh(kind="restarted")

        with (
            patch.object(update_mod, "refresh_service_daemons_after_upgrade", side_effect=services),
            patch.object(update_mod, "refresh_mobile_after_upgrade", side_effect=mobile),
        ):
            refreshes = update_mod.refresh_daemons_after_upgrade()
        assert [refresh.name for refresh in refreshes] == ["s", "mobile"]
        assert refreshes[1].lines == ("mobile daemon restarted — refresh the phone UI",)
        assert len(seen) == 2 and seen[0] == seen[1], "both halves share the stage deadline"

    def test_only_the_installed_plists_are_probed(self, tmp_path, monkeypatch) -> None:
        """A pure filesystem probe, and one that a redirected HOME turns off."""
        directory = tmp_path / "Library" / "LaunchAgents"
        directory.mkdir(parents=True)
        (directory / "com.local-operator.tunnel.plist").write_bytes(b"")
        (directory / "com.local-operator.wakes.plist").write_bytes(b"")
        monkeypatch.setenv("HOME", str(tmp_path))
        found = update_mod._installed_daemon_plists()
        assert sorted(path.name for path in found) == [
            "com.local-operator.tunnel.plist",
            "com.local-operator.wakes.plist",
        ]

    def test_the_flag_bypasses_the_pypi_check(self, capsys) -> None:
        """``--refresh-daemons`` is a repair, not an upgrade: no network, no version.

        AND IT CARRIES BOTH HALVES (review round 2, MINOR-2): the services repair and
        then the mobile bounce that daemon's own step owns. That is what an upgrade
        does; without it a HAND run moved three daemons and left a stale mobile one
        behind, silently, because the build question is deliberately not asked for
        mobile. The upgrade's own child is told otherwise — see the test below.
        """
        with (
            patch.object(update_mod, "check_latest") as check,
            patch.object(update_mod, "daemons_refresh_command", return_value=0) as command,
            # This test tree is an editable checkout, so the real guard would refuse
            # and (correctly) skip the bounce — see the refusal test below. The
            # installed-distribution case is what this one is about.
            patch.object(update_mod, "_repair_refusal", return_value=None),
            patch.object(
                update_mod,
                "refresh_mobile_after_upgrade",
                return_value=MobileRefresh(kind="restarted"),
            ) as mobile,
        ):
            assert update_command(refresh_daemons=True) == 0
        check.assert_not_called()
        command.assert_called_once()
        mobile.assert_called_once()
        assert capsys.readouterr().out == ("mobile daemon restarted — refresh the phone UI\n")

    def test_the_upgrades_child_leaves_the_mobile_half_to_its_caller(self, capsys) -> None:
        """The child of an upgrade must not bounce mobile: its caller already does.

        THE DOUBLE RESTART ROUND 1 (R4) REMOVED, pinned from this side. The parent
        (:func:`update.refresh_daemons_after_upgrade`, and the TUI's own composition)
        runs the mobile bounce immediately after this child, so the child is spawned
        with ``--services-only`` and must touch nothing but the plists.
        """
        with (
            patch.object(update_mod, "daemons_refresh_command", return_value=0),
            patch.object(update_mod, "refresh_mobile_after_upgrade") as mobile,
        ):
            assert update_command(refresh_daemons=True, services_only=True) == 0
        mobile.assert_not_called()
        assert capsys.readouterr().out == ""

    def test_a_refused_repair_does_not_bounce_mobile(self, capsys) -> None:
        """A repair that is not allowed to write must not restart anything either.

        The child reports a refusal as a printed warning and exit 0, which a caller
        cannot tell from "nothing needed repairing", so the guard is evaluated again
        here before the mobile half — a worktree run of the hidden flag must not
        restart the operator's phone relay as a consolation.
        """
        with (
            patch.object(update_mod, "daemons_refresh_command", return_value=0),
            patch.object(update_mod, "_repair_refusal", return_value="a source checkout"),
            patch.object(update_mod, "refresh_mobile_after_upgrade") as mobile,
        ):
            assert update_command(refresh_daemons=True) == 0
        mobile.assert_not_called()
        assert capsys.readouterr().out == ""

    def test_the_child_refuses_to_rewrite_from_a_checkout(self, capsys, monkeypatch) -> None:
        """The rule the upgrade path already enforces, at the point that WRITES.

        A source checkout's interpreter is not the daemon's, so a repair from
        one would point the operator's LaunchAgents at that checkout. The
        visible entry points cannot reach this (an editable install is refused
        before the refresh); the hidden flag can.
        """
        # The module's autouse fixture hides the guard (this venv IS an editable
        # checkout, which is exactly what the test needs to see), so restore it.
        monkeypatch.setattr(update_mod, "_repair_refusal", _REAL_REPAIR_REFUSAL)
        with (
            patch.object(update_mod, "install_kind", return_value=InstallKind.EDITABLE),
            patch.object(update_mod, "installer_argv", side_effect=AssertionError("must not run")),
        ):
            assert update_mod.daemons_refresh_command() == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "source checkout" in captured.err

    def test_the_child_refuses_to_rewrite_a_foreign_non_editable_install(
        self, capsys, monkeypatch
    ) -> None:
        """A hand-made venv may not repoint the operator's daemons at itself.

        THE INVARIANT: a repair may change how a daemon is NAMED, never WHICH
        INSTALL it runs. A durable install (a uv tool, pipx) IS the interpreter
        the daemons should run and may repair what it owns; a bare pip install
        in some other venv must not, because that venv can be deleted while the
        plists keep pointing at it. The comparison is by PREFIX, so the legacy
        ``<prefix>/bin/python3`` plist and the branded
        ``<prefix>/bin/Local Operator`` one count as the same install.
        """
        from local_operator import launchd

        monkeypatch.setattr(update_mod, "_repair_refusal", _REAL_REPAIR_REFUSAL)
        plists = [Path("/Users/x/Library/LaunchAgents/com.local-operator.mobile.plist")]
        with (
            patch.object(update_mod, "install_kind", return_value=InstallKind.PIP),
            patch.object(update_mod, "_installed_daemon_plists", return_value=plists),
            patch.object(
                launchd,
                "load",
                return_value={"Program": "/opt/other-venv/bin/Local Operator"},
            ),
            patch.object(update_mod, "installer_argv", side_effect=AssertionError("must not run")),
        ):
            assert update_mod.daemons_refresh_command() == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "another installation" in captured.err, captured.err
        assert "/opt/other-venv" in captured.err, captured.err

    def test_the_child_repairs_a_pip_install_of_its_own_prefix(self, capsys, monkeypatch) -> None:
        """The same guard, on the machine it must NOT block.

        Both plist shapes are exercised: the legacy ``ProgramArguments[0]``
        interpreter and the branded ``Program``. A venv pip-installed from PyPI
        whose prefix is the one the daemons already record is repairing itself,
        which is exactly what the guard must allow.
        """
        from local_operator import launchd
        from local_operator.browser_bridge import install as browser_install
        from local_operator.mobile import install as mobile_install
        from local_operator.network import relay as relay_install
        from local_operator.team_bridge.connector import install as connector_install
        from local_operator.tunnels import install as tunnel_install
        from local_operator.vpn import install as vpn_install
        from local_operator.wakes import install as wakes_install

        monkeypatch.setattr(update_mod, "_repair_refusal", _REAL_REPAIR_REFUSAL)
        # Pin the macOS half of the platform table: this cell is about the macOS
        # plist walk (see the concurrency cell for the full reason).
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", True)

        plists = [
            Path("/Users/x/Library/LaunchAgents/com.local-operator.mobile.plist"),
            Path("/Users/x/Library/LaunchAgents/com.local-operator.tunnel.plist"),
        ]
        loaded = [
            {
                "ProgramArguments": [
                    f"{sys.prefix}/bin/python3",
                    "-m",
                    "local_operator.mobile.service",
                ]
            },
            {"Program": f"{sys.prefix}/bin/Local Operator"},
        ]
        with (
            patch.object(update_mod, "install_kind", return_value=InstallKind.PIP),
            patch.object(update_mod, "_installed_daemon_plists", return_value=plists),
            patch.object(launchd, "load", side_effect=loaded),
            ExitStack() as stack,
        ):
            for module in (
                mobile_install,
                browser_install,
                tunnel_install,
                wakes_install,
                relay_install,
                connector_install,
                vpn_install,
            ):
                stack.enter_context(
                    patch.object(
                        module,
                        "refresh_plist_if_stale",
                        return_value=launchd.PlistRefresh("d", "current"),
                    )
                )
            assert update_mod.daemons_refresh_command() == 0
        captured = capsys.readouterr()
        # NOTHING was repaired, so there are no human summary lines. What the run
        # says out loud is now pinned exactly: the per-daemon announcements (the
        # progress lines a healthy summary strips) plus the per-daemon machine
        # lines (completion markers the parent reads back and the report parses).
        # The order is a SET because the repairs run concurrently; mobile is no
        # longer walked by this child (its own unit owns that plist), so its
        # patched repair must not appear at all.
        steps = update_mod._refresh_steps()
        expected = [
            update_mod._refresh_announcement(name, recovery) for name, recovery, _repair in steps
        ] + [update_mod._daemon_report_line(name, "already") for name, _recovery, _repair in steps]
        assert sorted(captured.out.splitlines()) == sorted(expected)
        assert "mobile" not in captured.out
        assert captured.err == ""

    def test_the_child_repairs_every_daemon_and_reports_each(self, capsys, monkeypatch) -> None:
        """One line per daemon that CHANGED; silence for one already current.

        Each daemon is ANNOUNCED before it is repaired (the line the parent reads
        back out of a killed child — see ``update._PROGRESS_PREFIX``) and each
        daemon that completes emits a machine line (the completion marker, and
        the report's per-daemon source). The summary's lines are still only the
        daemons that CHANGED: the browser bridge and the tunnel were current and
        failed respectively, and neither gets one. The assertions are set-based
        because the repairs run concurrently — order is nobody's contract here.
        """
        from local_operator import launchd
        from local_operator.browser_bridge import install as browser_install
        from local_operator.network import relay as relay_install
        from local_operator.team_bridge.connector import install as connector_install
        from local_operator.tunnels import install as tunnel_install
        from local_operator.vpn import install as vpn_install
        from local_operator.wakes import install as wakes_install

        # Pin the macOS half of the platform table: this cell is about the macOS
        # rows this child walks (see the concurrency cell for the full reason).
        monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", True)
        outcomes = (
            (browser_install, launchd.PlistRefresh("browser bridge", "current")),
            (tunnel_install, launchd.PlistRefresh("tunnel", "failed", "boom")),
            (wakes_install, launchd.PlistRefresh("wakes supervisor", "repaired")),
            (relay_install, launchd.PlistRefresh("network relay", "current")),
            (connector_install, launchd.PlistRefresh("bridge connector", "current")),
            (vpn_install, launchd.PlistRefresh("vpn supervisor", "not-installed")),
        )
        with (
            patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
            ExitStack() as stack,
        ):
            for module, outcome in outcomes:
                stack.enter_context(
                    patch.object(module, "refresh_plist_if_stale", return_value=outcome)
                )
            stack.enter_context(
                patch.object(
                    update_mod,
                    "_refresh_secret_broker",
                    return_value=launchd.PlistRefresh("secret broker", "current"),
                )
            )
            assert update_mod.daemons_refresh_command() == 0
        captured = capsys.readouterr()
        steps = update_mod._refresh_steps()
        announcements = {
            update_mod._refresh_announcement(name, recovery) for name, recovery, _repair in steps
        }
        assert set(captured.out.splitlines()) == announcements | {
            "wakes supervisor daemon: refreshed a stale LaunchAgent and restarted it",
            update_mod._daemon_report_line("browser bridge", "already"),
            update_mod._daemon_report_line("tunnel", "failed"),
            update_mod._daemon_report_line("wakes supervisor", "refreshed"),
            update_mod._daemon_report_line("network relay", "already"),
            update_mod._daemon_report_line("bridge connector", "already"),
            update_mod._daemon_report_line("vpn supervisor", "already"),
            update_mod._daemon_report_line("secret broker", "already"),
        }
        assert captured.err.splitlines() == ["warning: tunnel daemon was not refreshed: boom"]

    def test_the_mobile_unit_refreshes_its_own_plist_before_it_bounces(self, monkeypatch) -> None:
        """The per-daemon plist-before-bounce order, kept with ONE actor.

        The mobile child refreshes the daemon's own LaunchAgent FIRST and only
        then bounces it, so the bounce can never restart the previous
        definition — the reason the old serial composition ran the plist child
        first. Asserted by order of calls, never by timing.
        """
        from local_operator import launchd
        from local_operator.mobile import install as mobile_install

        order: list[str] = []
        monkeypatch.setattr(update_mod, "_repair_refusal", lambda: None)
        monkeypatch.setattr(
            mobile_install,
            "refresh_plist_if_stale",
            lambda: order.append("plist") or launchd.PlistRefresh(name="mobile", kind="current"),
        )
        monkeypatch.setattr(
            mobile_install,
            "service_action",
            lambda action: order.append(f"bounce:{action}") or {"ok": True, "error": ""},
        )
        assert update_mod.mobile_refresh_command() == 0
        assert order == ["plist", "bounce:restart"]

    def test_the_mobile_unit_skips_the_bounce_when_its_build_is_current(
        self, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        """D3: a daemon provably on the current generation is not bounced.

        Once `lop update` refreshes the supervised units on every run (D1), every
        no-op update check reaches this child — an unconditional bounce would drop
        the phone's connection on each one. ``False`` from
        ``generation_staleness_of_process`` means both halves were READ and match.
        """
        from local_operator import launchd
        from local_operator.mobile import install as mobile_install

        monkeypatch.setattr(
            mobile_install,
            "refresh_plist_if_stale",
            lambda: launchd.PlistRefresh(name="mobile", kind="current"),
        )
        monkeypatch.setattr(mobile_install, "_supervised_pid", lambda: 4242)
        monkeypatch.setattr(update_mod, "generation_staleness_of_process", lambda pid: False)
        monkeypatch.setattr(
            mobile_install, "service_action", lambda action: pytest.fail("must not bounce")
        )

        assert update_mod.mobile_refresh_command() == 0
        assert update_mod._daemon_report_line("mobile", "already") in capsys.readouterr().out

    @pytest.mark.parametrize("staleness", [True, None])
    def test_the_mobile_unit_bounces_when_the_build_is_not_proven_current(
        self, staleness: bool | None, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        """The mutable path is byte-for-byte unchanged.

        ``True`` is a proven move; ``None`` is the unanswered question (no
        generation in argv, an unreadable pointer) and must bounce too — the bug
        being fixed is a daemon left on an old build, so an unproven build is
        bounced, never skipped.
        """
        from local_operator import launchd
        from local_operator.mobile import install as mobile_install

        bounced: list[str] = []
        monkeypatch.setattr(
            mobile_install,
            "refresh_plist_if_stale",
            lambda: launchd.PlistRefresh(name="mobile", kind="current"),
        )
        monkeypatch.setattr(mobile_install, "_supervised_pid", lambda: 4242)
        monkeypatch.setattr(update_mod, "generation_staleness_of_process", lambda pid: staleness)
        monkeypatch.setattr(
            mobile_install,
            "service_action",
            lambda action: bounced.append(action) or {"ok": True, "error": ""},
        )

        assert update_mod.mobile_refresh_command() == 0
        assert bounced == ["restart"]
        assert update_mod._daemon_report_line("mobile", "already") not in capsys.readouterr().out

    def test_the_mobile_unit_bounces_when_no_supervised_pid_is_readable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No pid proves nothing, so it must not be read as current.

        ``_supervised_pid`` answers ``None`` on a host with no launchd layout, a
        pip/pipx install, or a job launchd does not report a pid for. The
        staleness question is not even asked there.
        """
        from local_operator import launchd
        from local_operator.mobile import install as mobile_install

        bounced: list[str] = []
        monkeypatch.setattr(
            mobile_install,
            "refresh_plist_if_stale",
            lambda: launchd.PlistRefresh(name="mobile", kind="current"),
        )
        monkeypatch.setattr(mobile_install, "_supervised_pid", lambda: None)
        monkeypatch.setattr(
            update_mod,
            "generation_staleness_of_process",
            lambda pid: pytest.fail("no pid to compare"),
        )
        monkeypatch.setattr(
            mobile_install,
            "service_action",
            lambda action: bounced.append(action) or {"ok": True, "error": ""},
        )

        assert update_mod.mobile_refresh_command() == 0
        assert bounced == ["restart"]

    def test_the_mobile_unit_retries_the_bounce_once(self, monkeypatch) -> None:
        """ONE bounded retry, for the 2026-09-30 failure mode.

        The bounce's ``kickstart`` was refused once because a concurrent wave
        held the job mid-bootout, and nothing retried it — the relay recovered
        only when a foreign wave arrived ~4 minutes later. One retry after
        ``_MOBILE_RETRY_DELAY_S`` rides out exactly that window.
        """
        from local_operator import launchd
        from local_operator.mobile import install as mobile_install

        attempts: list[str] = []
        slept: list[float] = []

        def action(name: str) -> dict[str, object]:
            attempts.append(name)
            return {"ok": len(attempts) > 1, "error": "" if len(attempts) > 1 else "refused"}

        monkeypatch.setattr(update_mod, "_repair_refusal", lambda: None)
        monkeypatch.setattr(
            mobile_install,
            "refresh_plist_if_stale",
            lambda: launchd.PlistRefresh(name="mobile", kind="current"),
        )
        monkeypatch.setattr(mobile_install, "service_action", action)
        monkeypatch.setattr(update_mod.time, "sleep", lambda seconds: slept.append(seconds))
        assert update_mod.mobile_refresh_command() == 0
        assert attempts == ["restart", "restart"], "exactly one retry"
        assert slept == [update_mod._MOBILE_RETRY_DELAY_S]

    def test_the_mobile_unit_stops_after_one_failed_retry(self, monkeypatch, capsys) -> None:
        """The retry is BOUNDED: a second failure is reported, not retried again."""
        from local_operator import launchd
        from local_operator.mobile import install as mobile_install

        attempts: list[str] = []
        monkeypatch.setattr(update_mod, "_repair_refusal", lambda: None)
        monkeypatch.setattr(
            mobile_install,
            "refresh_plist_if_stale",
            lambda: launchd.PlistRefresh(name="mobile", kind="current"),
        )
        monkeypatch.setattr(
            mobile_install,
            "service_action",
            lambda action: attempts.append(action) or {"ok": False, "error": "not loaded"},
        )
        monkeypatch.setattr(update_mod.time, "sleep", lambda seconds: None)
        assert update_mod.mobile_refresh_command() == 1
        assert attempts == ["restart", "restart"]
        assert "not loaded" in capsys.readouterr().err

    def test_the_mobile_unit_refuses_a_repair_it_is_not_allowed_to_make(
        self, monkeypatch, capsys
    ) -> None:
        """The hidden flag is hand-reachable, so the identity guard runs here too.

        The same refusal, asked in the same place, as ``daemons_refresh_command``:
        a checkout must not rewrite the operator's plist or bounce their daemon,
        and the refusal is PRINTED (the difference between "nothing needed
        repairing" and "this process is not allowed to").
        """
        from local_operator.mobile import install as mobile_install

        monkeypatch.setattr(update_mod, "_repair_refusal", lambda: "a source checkout")
        monkeypatch.setattr(
            mobile_install, "refresh_plist_if_stale", lambda: pytest.fail("must not run")
        )
        monkeypatch.setattr(
            mobile_install, "service_action", lambda action: pytest.fail("must not run")
        )
        assert update_mod.mobile_refresh_command() == 0
        assert "a source checkout" in capsys.readouterr().err

    def test_a_refused_mobile_half_claims_nothing(self, monkeypatch, capsys) -> None:
        """A caller the plist guard refuses must not be TOLD the relay bounced.

        REPRODUCED on the round-1 head (finding 1): the child exited 0 on its
        refusal (nothing touched) and this half mapped rc 0 onto ``restarted``,
        so ``lop services restart`` from a checkout claimed a bounce that never
        happened — and the update report said ``refreshed``. The parent now asks
        the same guard BEFORE spawning: a refusal is a silent skip, with no line,
        no warning and no report status (the child keeps its own guard for direct
        runs of the hidden flag).
        """
        with (
            patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
            patch.object(update_mod, "_repair_refusal", return_value="a source checkout"),
            patch("subprocess.run") as run,
        ):
            result = update_mod.refresh_mobile_after_upgrade()
            run.assert_not_called()
        assert result.kind == "skipped"
        refresh = update_mod._mobile_daemon_refresh(result)
        assert refresh.lines == ()
        assert refresh.warnings == ()
        assert refresh.statuses == ()
        assert capsys.readouterr().out == ""

    def test_a_repaired_mobile_plist_reaches_the_summary_lines(self) -> None:
        """End to end: the child's line → ``MobileRefresh.lines`` → the summary.

        The stale-LaunchAgent sentence used to be printed by the plist child;
        it now belongs to the mobile child, and losing it would be a copy
        regression on exactly the machine class the repair exists for.
        """
        completed = subprocess.CompletedProcess(
            [],
            0,
            stdout="mobile daemon: refreshed a stale LaunchAgent and restarted it\n",
        )
        with (
            patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
            patch("subprocess.run", return_value=completed),
        ):
            result = update_mod.refresh_mobile_after_upgrade()
        assert result.kind == "restarted"
        assert result.lines == ("mobile daemon: refreshed a stale LaunchAgent and restarted it",)
        refresh = update_mod._mobile_daemon_refresh(result)
        assert refresh.lines == (
            "mobile daemon: refreshed a stale LaunchAgent and restarted it",
            "mobile daemon restarted — refresh the phone UI",
        )


def test_the_child_statuses_are_parsed_and_killed_daemons_are_marked_failed() -> None:
    """The parent's read of the machine channel: parsed lines + synthesized failures.

    A daemon whose ``daemon_report:`` line arrived is COMPLETE (the marker is
    printed after its repair), so it is never claimed in flight; a daemon
    announced but not completed gets a synthetic ``failed``, because the kill
    may have left its LaunchAgent mid-rewrite. A line whose status the
    vocabulary does not know is declined rather than forced into a word that
    would be wrong — while still counting as completed, because the repair did
    finish.
    """
    stdout = (
        "refreshing: browser bridge :: lop browser install\n"
        'daemon_report: {"name":"browser bridge","status":"refreshed"}\n'
        "refreshing: tunnel :: lop tunnel install\n"
        'not a report line: {"name": "x"}\n'
        'daemon_report: {"name":"tunnel","status":"nonsense"}\n'
        "refreshing: wakes supervisor :: lop wake install\n"
    )
    statuses = update_mod._child_daemon_statuses(stdout, "")
    assert statuses == (
        update_mod.DaemonStatus("browser bridge", "refreshed"),
        update_mod.DaemonStatus("wakes supervisor", "failed"),
    )


def test_unmapped_plist_kinds_still_complete_and_are_declined() -> None:
    """The vocabulary pin AND the non-claiming path (round 1 review, finding 4).

    Every kind the repair can return today maps to a report status — pinned as a
    set so a fifth kind cannot ship unmapped silently. If one ever does, its
    daemon must still be marked COMPLETE (or the parent's killed-child
    attribution would synthesize a false ``failed`` for a repair that finished)
    while the report declines to invent a verdict for it.
    """
    from typing import get_args

    assert set(update_mod._PLIST_STATUS) == set(get_args(update_mod.launchd.PlistRefreshKind))
    assert update_mod._plist_status("brand-new-kind") is None
    stdout = (
        "refreshing: tunnel :: lop tunnel install\n"
        f"{update_mod._daemon_report_line('tunnel', 'brand-new-kind')}\n"
    )
    assert update_mod._child_daemon_statuses(stdout, "") == ()


def test_the_update_report_is_one_line_with_the_frozen_keys(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The report contract: ONE line, top-level ``update_report``, frozen keys.

    The desktop app parses this line to decide whether its backend provably moved
    (``serve``) and whether every supervised daemon is refreshed/already
    (``daemons``); the schema token names itself so a breaking change cannot ship
    silently, and the four status words are pinned against a stage built from
    every one of them.
    """
    stage = update_mod.StageReport(
        serve=(
            update_mod.ServeMove(
                pid=111, before="0.1.0", after="0.2.0", moved=True, instance="abc"
            ),
            update_mod.ServeMove(
                pid=222, before="0.2.0", after="0.2.0", moved=False, instance="def"
            ),
        ),
        daemons=(
            update_mod.DaemonStatus("browser bridge", "refreshed"),
            update_mod.DaemonStatus("tunnel", "already"),
            update_mod.DaemonStatus("mobile", "failed"),
            update_mod.DaemonStatus("wakes supervisor", "unsupervised"),
        ),
    )
    update_mod._emit_update_report(install_version="0.2.0", target="0.2.0", stage=stage)
    out = capsys.readouterr().out
    assert out.endswith("\n") and out.count("\n") == 1, "exactly one line"
    report = json.loads(out)["update_report"]
    assert report["schema"] == "update.report.v1"
    assert report["install_version"] == "0.2.0"
    assert report["target"] == "0.2.0"
    assert report["serve"] == [
        {"pid": 111, "from": "0.1.0", "to": "0.2.0", "moved": True, "instance": "abc"},
        {"pid": 222, "from": "0.2.0", "to": "0.2.0", "moved": False, "instance": "def"},
    ]
    assert report["daemons"] == [
        {"name": "browser bridge", "status": "refreshed", "version": "0.2.0"},
        {"name": "tunnel", "status": "already", "version": "0.2.0"},
        {"name": "mobile", "status": "failed", "version": ""},
        {"name": "wakes supervisor", "status": "unsupervised", "version": ""},
    ]


def _reported_failure(captured: Any) -> dict[str, Any]:
    """The report on stdout's LAST line, parsed the way the desktop app does."""
    lines = captured.out.strip().splitlines()
    assert lines, "a failing exit must still print the report"
    payload = json.loads(lines[-1])
    assert "update_report" in payload, "the report line must be last on stdout"
    return payload["update_report"]


def test_a_successful_report_says_ok_true_and_keeps_every_existing_key(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``ok`` is ADDITIVE: the desktop app's frozen fields do not move.

    The app keys its post-update verification off ``schema``, ``install_version``,
    ``target``, ``serve`` and ``daemons``; ``ok`` tells a *new* reader that the
    line is a success without changing what an existing one reads.
    """
    stage = update_mod.StageReport(
        serve=(
            update_mod.ServeMove(pid=7, before="0.1.0", after="0.2.0", moved=True, instance="i"),
        ),
        daemons=(update_mod.DaemonStatus("mobile", "refreshed"),),
    )
    update_mod._emit_update_report(install_version="0.2.0", target="0.2.0", stage=stage)
    report = _reported_failure(capsys.readouterr())
    assert report["ok"] is True
    assert report["schema"] == "update.report.v1"
    assert report["install_version"] == "0.2.0"
    assert report["target"] == "0.2.0"
    assert report["serve"] == [
        {"pid": 7, "from": "0.1.0", "to": "0.2.0", "moved": True, "instance": "i"}
    ]
    assert report["daemons"] == [{"name": "mobile", "status": "refreshed", "version": "0.2.0"}]
    assert "failure" not in report


@pytest.mark.parametrize("capacity", [True, False])
def test_recovery_capacity_code_survives_wrapped_command_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    capacity: bool,
) -> None:
    """Exercise the public report boundary without any installer or live root.

    Identical English from an ordinary exception must NOT grant the machine
    code: only the typed cause survives the wrapper as persistent pressure.
    """
    from local_operator import install_transaction as tx

    sentence = "update recovery records are at capacity; inspect pending operations"
    cause = tx.RecoveryCapacityError(sentence) if capacity else RuntimeError(sentence)

    def refused(**_kwargs: Any) -> int:
        # Mirror the REAL raise site: ``install_into_generation`` marks
        # ``environment`` before ``start_operation`` and wraps its refusal with
        # this exact prefix. Raising at the tracker's initial ``check`` stage
        # instead would be classified ``network`` by the frozen stage table —
        # a fake stage, not the path a full recovery store takes.
        update_mod._reach("environment")
        raise UpdateError(f"could not persist update recovery: {sentence}") from cause

    monkeypatch.setattr(update_mod, "_update_command_body", refused)
    monkeypatch.setattr(update_mod, "installed_version", lambda: "0.0.0")
    assert update_command(check=False) == 1
    report = _reported_failure(capsys.readouterr())
    assert report["ok"] is False
    assert report["schema"] == "update.report.v1"
    assert report["failure"]["step"] == "environment"
    assert report["failure"]["kind"] == "unknown"
    assert report["failure"]["detail"] == ""
    assert report["failure"]["error"] == f"could not persist update recovery: {sentence}"
    if capacity:
        assert report["failure"]["code"] == "update_recovery_capacity"
    else:
        assert "code" not in report["failure"]


def test_full_recovery_store_reaches_the_bodys_own_catch_with_its_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round 1, M4: the INNER catch around ``perform_upgrade`` is the real path.

    ``perform_upgrade`` is faked only as far as ``install_into_generation``'s
    recovery step: it marks ``environment`` exactly as that function does, runs
    the REAL legacy ``start_operation`` against a synthetic root holding 255 v1
    and 1 v2 entries (the shared cap), and wraps the refusal with the real
    prefix. ``_update_command_body`` itself is NOT replaced, so the report comes
    from its ``except UpdateError`` -> ``_fail(..., failure_code=...)``.
    """
    from local_operator import fenced_operation
    from local_operator import install_transaction as tx

    root = tmp_path / "stable-root"
    legacy = root / tx.OPERATION_DIR
    legacy.mkdir(parents=True, mode=0o700)
    for index in range(tx.RecoveryCapacityError.active_limit - 1):
        (legacy / f"{index:032x}.json").write_text("{}")
    fenced_operation.start_operation(root, baseline="A", target="B", route="default-cli")

    def upgrade(**_kwargs: object) -> str:
        update_mod._reach("environment")
        try:
            tx.start_operation(root, baseline="0.27.0", target="0.28.0", route="latest")
        except tx.InstallTransactionError as exc:
            raise UpdateError(f"could not persist update recovery: {exc}") from exc
        raise AssertionError("a full recovery store must refuse admission")

    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.27.0", "0.28.0", True))
    monkeypatch.setattr(update_mod, "install_kind", lambda: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)
    monkeypatch.setattr(update_mod, "perform_upgrade", upgrade)

    assert update_command(check=False) == 1
    report = _reported_failure(capsys.readouterr())
    assert report["ok"] is False
    assert report["failure"]["step"] == "environment"
    assert report["failure"]["kind"] == "unknown"
    assert report["failure"]["code"] == "update_recovery_capacity"
    assert report["failure"]["error"] == (
        "could not persist update recovery: "
        "update recovery records are at capacity; inspect pending operations"
    )
    assert len(list(legacy.iterdir())) == tx.RecoveryCapacityError.active_limit - 1


def test_recovery_failure_code_follows_context_without_classifying_plain_text() -> None:
    from local_operator import install_transaction as tx

    wrapper = UpdateError("outer")
    wrapper.__context__ = tx.RecoveryCapacityError("inner")
    assert update_mod._failure_code(wrapper) == "update_recovery_capacity"
    assert update_mod._failure_code(RuntimeError("update_recovery_capacity")) is None
    assert update_mod._failure_code(None) is None


def test_the_report_vocabularies_are_the_frozen_contract() -> None:
    """The two closed vocabularies the desktop parser will switch on."""
    assert update_mod._UPDATE_STEPS == (
        "check",
        "publish",
        "download",
        "environment",
        "install",
        "promote",
        "services",
        "lock",
        "report",
    )
    assert update_mod._UPDATE_FAILURE_KINDS == (
        "network",
        "publication",
        "lock",
        "disk",
        "ownership",
        "serve",
        "refused",
        "unknown",
    )


def test_the_kind_table_reads_the_cause_when_it_can() -> None:
    """errno families are attributed; anything else is honestly ``unknown``."""
    import errno as errno_mod

    assert update_mod._classify_failure("install", OSError(errno_mod.ENOSPC, "full")) == "disk"
    assert (
        update_mod._classify_failure("install", PermissionError(errno_mod.EACCES, "denied"))
        == "ownership"
    )
    assert update_mod._classify_failure("install", None) == "unknown"
    assert update_mod._classify_failure("services", None) == "serve"


def test_a_failed_check_reports_step_check_kind_network(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreachable index is the simplest failing exit: one sentence + report."""
    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.88.4", None, False))

    assert update_command(check=False) == 1

    captured = capsys.readouterr()
    report = _reported_failure(captured)
    assert report["ok"] is False
    assert report["failure"] == {
        "step": "check",
        "kind": "network",
        "exit_code": 1,
        "error": "could not reach PyPI to learn the latest version",
        "detail": "",
    }
    assert report["install_version"] == "0.88.4"
    assert report["target"] == ""
    assert report["serve"] == [] and report["daemons"] == []
    assert "could not reach PyPI" in captured.err


def test_the_publication_race_reports_step_publish_kind_publication(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 2026-10-24 incident, as the report must describe it.

    The guard's own sentence is the ``error``: it already names the observed
    version, the target and the retry, which is exactly what the modal shows.
    """
    sentence = "fresh PyPI latest is 0.88.4, not 0.89.0; retry lop update"
    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.88.4", "0.89.0", True))
    monkeypatch.setattr(update_mod, "install_kind", lambda: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise update_mod.PublicationError(sentence)

    monkeypatch.setattr(update_mod, "_fresh_publication", refuse)

    assert update_command(check=False) == 1

    captured = capsys.readouterr()
    report = _reported_failure(captured)
    assert report["failure"]["step"] == "publish"
    assert report["failure"]["kind"] == "publication"
    assert report["failure"]["exit_code"] == 1
    assert report["failure"]["error"] == sentence
    assert report["install_version"] == "0.88.4"
    assert report["target"] == "0.89.0"
    assert sentence in captured.err


def test_the_publication_guard_rereads_before_it_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale project-JSON answer is retried, and a recovered read proceeds.

    The wait is the injected ``_sleep``: the test asserts three reads happened
    and that each gap was the bounded 5 s, which is the total-bound evidence
    without a 10 s wall clock in the suite.
    """
    reads = iter(
        [
            update_mod._PypiRead(version="0.88.4", answered=True, named_version="0.88.4"),
            update_mod._PypiRead(version="0.88.4", answered=True, named_version="0.88.4"),
            update_mod._PypiRead(version="0.89.0", answered=True, named_version="0.89.0"),
        ]
    )
    sleeps: list[float] = []

    class _ReachedDocument(Exception):
        pass

    monkeypatch.setattr(update_mod, "_fetch_pypi_read", lambda **kwargs: next(reads))
    monkeypatch.setattr(update_mod, "_sleep", sleeps.append)
    monkeypatch.setattr(
        update_mod,
        "_pypi_release_document",
        lambda _target: (_ for _ in ()).throw(_ReachedDocument()),
    )

    with pytest.raises(_ReachedDocument):
        update_mod._fresh_publication("0.89.0", "latest")

    assert sleeps == [update_mod._PUBLICATION_CONFIRM_DELAY_S] * 2


def test_the_publication_guard_refuses_after_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three stale reads exhaust the bound and refuse in the SAME sentence.

    The guard's semantics do not move: the retry buys time, it never turns a
    disagreement into a promotion.
    """
    sleeps: list[float] = []
    monkeypatch.setattr(
        update_mod,
        "_fetch_pypi_read",
        lambda **kwargs: update_mod._PypiRead(
            version="0.88.4", answered=True, named_version="0.88.4"
        ),
    )
    monkeypatch.setattr(update_mod, "_sleep", sleeps.append)

    with pytest.raises(update_mod.PublicationError) as caught:
        update_mod._fresh_publication("0.89.0", "latest")

    assert str(caught.value) == "fresh PyPI latest is 0.88.4, not 0.89.0; retry lop update"
    assert sleeps == [update_mod._PUBLICATION_CONFIRM_DELAY_S] * (
        update_mod._PUBLICATION_CONFIRM_ATTEMPTS - 1
    )


def test_a_failed_install_reports_the_installers_sentence(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.27.0", "0.28.0", True))
    monkeypatch.setattr(update_mod, "install_kind", lambda: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)

    def explode(**_kwargs: object) -> str:
        raise update_mod.UpdateError("installer exited 2")

    monkeypatch.setattr(update_mod, "perform_upgrade", explode)

    assert update_command(check=False) == 1
    report = _reported_failure(capsys.readouterr())
    assert report["failure"]["step"] == "install"
    assert report["failure"]["kind"] == "unknown"
    assert report["failure"]["error"] == "installer exited 2"


def test_a_held_lock_reports_step_lock_and_kind_lock(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded wait fails with a NAMED cause; the report keeps that name.

    ``LockBusy`` is a class rather than a message prefix precisely so this
    classification cannot drift with wording.
    """
    from local_operator import install_transaction

    sentence = "another install mutation owns /tmp/root; retry when it settles"
    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.27.0", "0.28.0", True))
    monkeypatch.setattr(update_mod, "install_kind", lambda: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)

    def busy(**_kwargs: object) -> str:
        raise install_transaction.LockBusy(sentence)

    monkeypatch.setattr(update_mod, "perform_upgrade", busy)

    assert update_command(check=False) == 1
    report = _reported_failure(capsys.readouterr())
    assert report["failure"]["step"] == "lock"
    assert report["failure"]["kind"] == "lock"
    assert report["failure"]["error"] == sentence


def test_a_failed_services_tail_fails_the_run_and_names_serve(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An install that lands but cannot move the fleet is still a failed exit.

    Nothing may print after the report line, so the wrapper (not the body) owns
    this exit: the body's success path would otherwise have returned 0.
    """
    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.27.0", "0.28.0", True))
    monkeypatch.setattr(update_mod, "install_kind", lambda: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)
    monkeypatch.setattr(update_mod, "perform_upgrade", lambda **_kwargs: "0.28.0")
    monkeypatch.setattr(update_mod, "_print_current_generation", lambda: None)

    def no_fleet(*, services: bool, installed: bool = False) -> update_mod.StageReport:
        raise update_mod.UpdateError("the serve daemon did not move")

    monkeypatch.setattr(update_mod, "_run_services_tail", no_fleet)

    assert update_command(services=True) == 1
    report = _reported_failure(capsys.readouterr())
    assert report["failure"]["step"] == "services"
    assert report["failure"]["kind"] == "serve"
    assert report["failure"]["error"] == "the serve daemon did not move"


def test_the_cli_update_passes_team_signing_prompt_consent(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 (PR #3691): only the ``lop update`` CLI entry may let codesign prompt.

    The TUI's ``/update`` reaches ``perform_upgrade`` too, with a TTY, in the
    middle of a session; it leaves ``team_signing_prompt`` at its False default.
    """
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(update_mod, "check_latest", _check_latest_double("0.27.0", "0.28.0", True))
    monkeypatch.setattr(update_mod, "install_kind", lambda: update_mod.InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)

    def record(**kwargs: object) -> str:
        seen.append(kwargs)
        raise update_mod.UpdateError("stop after the call under test")

    monkeypatch.setattr(update_mod, "perform_upgrade", record)

    update_command(check=False)
    capsys.readouterr()
    assert [call.get("team_signing_prompt") for call in seen] == [True]


def test_a_failed_wheel_route_reports_step_publish_and_kind_publication(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """B1: the wheel route used to print and return — the one exit with no report.

    The failure comes from inside the REAL ``install_into_generation`` (its
    publication gate), so the step is the one the pipeline marks, not one the
    test supplied.
    """
    from local_operator import update

    sentence = "cannot freshly confirm published 0.89.0: version disagrees; retry lop update"
    source = update.SnapshotSource(path=tmp_path, commit="c" * 12, ref="v0.89.0", version="0.89.0")
    monkeypatch.setattr(update, "install_kind", lambda **kwargs: update.InstallKind.UV_TOOL)
    monkeypatch.setattr(update, "resolve_snapshot", lambda value: source)
    monkeypatch.setattr(
        update,
        "classify_snapshot_downgrade",
        # An empty classification means "not a downgrade": ``is_downgrade`` is
        # the classifier's answer, not a comparison of the two fields.
        lambda snapshot, allow_downgrade=False: update.SnapshotDowngrade(),
    )
    monkeypatch.setattr(
        update,
        "classify_snapshot_install",
        lambda snapshot: update.SnapshotRoute(
            install_from_wheel=True, version="0.89.0", artifact="local_operator-0.89.0.whl"
        ),
    )
    monkeypatch.setattr(update, "disk_build", lambda: None)
    monkeypatch.setattr(update, "generation_layout_supported", lambda: True)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise update.PublicationError(sentence)

    monkeypatch.setattr(update, "_fresh_publication", refuse)

    assert update_command(from_snapshot="v0.89.0", services=False) == 1

    report = _reported_failure(capsys.readouterr())
    assert report["failure"]["step"] == "publish"
    assert report["failure"]["kind"] == "publication"
    assert report["failure"]["error"] == sentence
    assert report["failure"]["exit_code"] == 1
    assert report["target"] == "0.89.0"


def _fake_generation(root: Path, version: str = "0.90.0") -> Path:
    """A generation root whose OWN dist-info answers ``generation_version``.

    Real layout, real reader: nothing here patches the metadata probe, so a
    regression in the promoted path's shape fails the test rather than passing
    against a stub.
    """
    generation = root / "generations" / f"20261024T234457Z-{version}"
    site = generation / "tools" / "local-operator" / "lib" / "python3.12" / "site-packages"
    dist = site / f"local_operator-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
        encoding="utf-8",
    )
    return generation


def _drive_snapshot_route(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    wheel: bool,
    install_result: Path | None = None,
    install_error: Exception | None = None,
) -> Path:
    """Point ``_snapshot_command`` at one route with the install seam replaced.

    Everything before the install is real except the network/index answers
    (which a test cannot own) and the installer (which would build a venv).
    """
    from local_operator import update

    source_dir = tmp_path / "src"
    source_dir.mkdir(exist_ok=True)
    source = update.SnapshotSource(
        path=source_dir, commit="c" * 12, ref="v0.90.0", version="0.90.0"
    )
    monkeypatch.setattr(update, "install_kind", lambda **kwargs: update.InstallKind.UV_TOOL)
    monkeypatch.setattr(update, "resolve_snapshot", lambda value: source)
    monkeypatch.setattr(
        update,
        "classify_snapshot_downgrade",
        lambda snapshot, allow_downgrade=False: update.SnapshotDowngrade(),
    )
    monkeypatch.setattr(
        update,
        "classify_snapshot_install",
        lambda snapshot: (
            update.SnapshotRoute(
                install_from_wheel=True, version="0.90.0", artifact="local_operator-0.90.0.whl"
            )
            if wheel
            else update.SnapshotRoute()
        ),
    )
    monkeypatch.setattr(update, "disk_build", lambda: None)
    monkeypatch.setattr(update, "refresh_daemons_after_upgrade", lambda: [])
    monkeypatch.setattr(update, "_roll_after_update", lambda **kwargs: None)

    def install(*_args: object, **_kwargs: object) -> Path:
        if install_error is not None:
            raise install_error
        assert install_result is not None
        return install_result

    monkeypatch.setattr(update, "install_into_generation", install)
    return install_result if install_result is not None else source_dir


@pytest.mark.parametrize("wheel", [True, False], ids=["wheel-route", "source-route"])
def test_a_snapshot_install_reports_the_candidate_it_promoted(
    wheel: bool,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both ``--from-snapshot`` routes must pass the promoted tree to the report.

    2026-10-24, v0.90.0 wheel route: the install landed (pointer, ``.lop-source``
    and serve all said 0.90.0) while the report said ``core_installed: false``
    and ``promoted`` was empty, because ``_snapshot_command`` discarded
    ``install_into_generation``'s return value. The PyPI path already passed it.
    """
    from local_operator import update

    promoted = _fake_generation(tmp_path, version="0.90.0")
    # A DIFFERENT tree than the one this run promoted — a concurrent writer
    # flipping the pointer after our install. ``promoted`` must still name the
    # tree the install call returned; deriving it from the pointer would make
    # this assertion FAIL (review round 1, M1).
    concurrent = _fake_generation(tmp_path / "concurrent", version="0.90.1")
    _drive_snapshot_route(monkeypatch, tmp_path, wheel=wheel, install_result=promoted)
    monkeypatch.setattr(update, "current_generation", lambda: concurrent)

    assert update_command(from_snapshot="v0.90.0", services=False) == 0

    report = _reported_failure(capsys.readouterr())
    assert report["ok"] is True
    rolling = report["rolling"]
    assert rolling["core_installed"] is True
    assert rolling["promoted"]["generation"] == str(promoted)
    assert rolling["promoted"]["version"] == "0.90.0"
    assert rolling["now_current"]["generation"] == str(concurrent)
    assert (
        rolling["now_current"]["version"] == "0.90.1"
    ), "the pointer moved on; only the promoted candidate may be claimed as promoted"
    # The frozen success fields stay exactly as they were.
    assert {"schema", "ok", "install_version", "target", "serve", "daemons"} <= set(report)


@pytest.mark.parametrize("wheel", [True, False], ids=["wheel-route", "source-route"])
def test_a_failed_snapshot_install_claims_no_core(
    wheel: bool,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused install has no promoted candidate, and must not pretend to."""
    from local_operator import update

    _drive_snapshot_route(
        monkeypatch,
        tmp_path,
        wheel=wheel,
        install_error=update.UpdateError("installer exited 2"),
    )

    assert update_command(from_snapshot="v0.90.0", services=False) == 1

    report = _reported_failure(capsys.readouterr())
    assert report["ok"] is False
    assert report["failure"]["error"] == "installer exited 2"
    assert "rolling" not in report
    assert update._rolling_receipt(None, update.StageReport())["core_installed"] is False


def test_the_success_payload_keeps_every_frozen_key(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ok``/``rolling`` are additive; no existing success key moved."""
    # The base payload has no ``rolling`` on a mutable install; pin that shape
    # here so the assertion does not depend on the host having a generation.
    monkeypatch.setattr(update_mod, "_is_generation_install", lambda _root=None: False)
    stage = update_mod.StageReport(daemons=(update_mod.DaemonStatus("mobile", "refreshed"),))
    update_mod._emit_update_report(install_version="0.90.0", target="0.90.0", stage=stage)
    report = _reported_failure(capsys.readouterr())
    assert set(report) == {
        "schema",
        "ok",
        "install_version",
        "target",
        "serve",
        "daemons",
    }
    assert report["schema"] == "update.report.v1"


def test_a_dead_index_at_the_publish_gate_is_network_not_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B2: no answer is a transport fault; a different answer is the cache race.

    A dead route must be refused immediately — the bounded re-read exists for a
    STALE answer, not for an absent one — and classified ``network``.
    """
    sleeps: list[float] = []
    monkeypatch.setattr(
        update_mod,
        "_fetch_pypi_read",
        lambda **kwargs: update_mod._PypiRead(version=None),
    )
    monkeypatch.setattr(update_mod, "_sleep", sleeps.append)

    with pytest.raises(update_mod.PublicationFetchError) as caught:
        update_mod._fresh_publication("0.89.0", "latest")

    assert (
        str(caught.value) == "could not reach PyPI to confirm 0.89.0 is published; retry lop update"
    )
    assert sleeps == [], "a transport fault must not burn the publication retry"
    assert update_mod._classify_failure("publish", caught.value) == "network"


def test_a_layout_refusal_is_an_environment_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B6: the gate raises before any install work, so the step says environment.

    On the snapshot path the step was still ``download`` when the layout gate
    refused, and the cause read as ``network``.
    """
    from local_operator import update

    update._begin_update()
    monkeypatch.setattr(update, "generation_layout_supported", lambda: False)

    with pytest.raises(update.LayoutRefusal) as caught:
        update.install_into_generation(None, version="0.89.0")

    assert update._progress().step == "environment"
    assert update._classify_failure("environment", caught.value) == "refused"


def test_a_unit_that_raises_is_a_failed_census_not_an_absent_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3: the other unit's statuses must not stand in for the one that died."""
    from local_operator import update

    monkeypatch.setattr(
        update,
        "refresh_service_daemons_after_upgrade",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(
        update,
        "refresh_mobile_after_upgrade",
        lambda **kwargs: update.MobileRefresh(kind="already"),
    )

    refreshes = update.refresh_daemons_after_upgrade()
    statuses = update._collect_daemon_statuses(refreshes)

    assert update.DaemonStatus("service daemons", "failed") in statuses
    assert update.DaemonStatus("mobile", "already") in statuses


def test_the_snapshot_path_emits_the_report_line(capsys: pytest.CaptureFixture[str]) -> None:
    """The THIRD exit the design names: ``--from-snapshot`` emits the line last.

    The snapshot's own pyproject names the version being installed, so both
    ``install_version`` and ``target`` are that version — the app-side flow's
    blocking end (``install_version == target``) — and the emission is the last
    thing the path prints (round 1 review, finding 3).
    """
    with (
        patch.object(update_mod, "_print_current_generation"),
        patch.object(update_mod, "prune_generations", return_value=[]),
        patch.object(update_mod, "prune_notice_lines", return_value=[]),
        patch.object(update_mod, "referenced_install_roots", return_value=[]),
        patch.object(update_mod, "refresh_daemons_after_upgrade", return_value=[]),
    ):
        assert (
            update_mod._generation_upgrade(
                0, services=False, install_version="0.64.9", target="0.64.9"
            )
            == 0
        )
    lines = capsys.readouterr().out.strip().splitlines()
    report = json.loads(lines[-1])["update_report"]
    assert report["install_version"] == "0.64.9"
    assert report["target"] == "0.64.9"
    assert report["serve"] == []


def test_plist_outcomes_map_onto_the_report_vocabulary() -> None:
    """The four-word vocabulary, per outcome kind (see ``_PLIST_STATUS``).

    ``already`` is the bucket for "left alone and not a failure" — already
    current, absent, unaddressable from here, or deliberately left stopped — and
    an unknown kind is left OUT rather than forced into a wrong word.
    """
    assert update_mod._plist_status("repaired") == "refreshed"
    assert update_mod._plist_status("restarted") == "refreshed"
    assert update_mod._plist_status("revived") == "refreshed"
    assert update_mod._plist_status("current") == "already"
    assert update_mod._plist_status("left-stopped") == "already"
    assert update_mod._plist_status("unsupported") == "already"
    assert update_mod._plist_status("not-addressable") == "already"
    assert update_mod._plist_status("not-installed") == "already"
    assert update_mod._plist_status("failed") == "failed"
    assert update_mod._plist_status("something-new") is None


def test_the_bound_label_rounds_to_readable_seconds() -> None:
    """A bound's label is whole seconds; only a sub-second bound keeps decimals.

    Round 1 review, finding 5: a stage-shortened bound is a float difference, and
    the killed-child sentence was rendering it raw (``29.9999s``; QA saw
    ``within 1.99992s``). ``60.0`` must stay byte-for-byte what the sentence
    printed before the label became a function.
    """
    assert update_mod._bound_label(60.0) == "60s"
    assert update_mod._bound_label(30.0) == "30s"
    assert update_mod._bound_label(29.9999) == "30s"
    assert update_mod._bound_label(1.99992) == "2s"
    assert update_mod._bound_label(0.2) == "0.2s"
    assert update_mod._bound_label(0.0) == "0s"


def test_the_stage_budget_never_replaces_a_units_own_bound() -> None:
    """``_bounded_timeout``: None keeps the standalone bound; a deadline caps it."""
    assert update_mod._bounded_timeout(60.0, None) == 60.0
    assert update_mod._bounded_timeout(30.0, None) == 30.0
    deadline = time.monotonic() + 5.0
    assert update_mod._bounded_timeout(60.0, deadline) <= 5.0
    assert update_mod._bounded_timeout(3.0, deadline) == 3.0, "the smaller bound wins"
    assert (
        update_mod._bounded_timeout(60.0, time.monotonic() - 1.0) == update_mod._MIN_STAGE_BOUND_S
    )


def test_the_stage_deadline_words_an_overrun(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage deadline fires with the remedy text (2026-09-30 design).

    STRUCTURAL, not a scheduling window (round 1 review, finding 2): the deadline
    is patched to the PAST, so the stage's joins return immediately and both units
    are provably still inside their bodies — they cannot return until the test
    releases them, and the test releases them only after OBSERVING both inside.
    Nothing here measures machine speed, and the straggler naming cannot race the
    release. The exact sentence text is pinned separately by
    ``test_the_stage_overrun_sentence_names_the_stragglers``.
    """
    import threading

    seen: list[float] = []
    release = threading.Event()
    inside = {name: threading.Event() for name in ("services", "mobile")}

    def services(*, deadline: float) -> update_mod.DaemonRefresh:
        seen.append(deadline)
        inside["services"].set()
        release.wait(timeout=5)
        return update_mod.DaemonRefresh("s")

    def mobile(*, deadline: float) -> update_mod.MobileRefresh:
        seen.append(deadline)
        inside["mobile"].set()
        release.wait(timeout=5)
        return update_mod.MobileRefresh(kind="restarted")

    monkeypatch.setattr(update_mod, "_STAGE_DEADLINE_S", 0.0)
    results: list[list[update_mod.DaemonRefresh]] = []
    with (
        patch.object(update_mod, "refresh_service_daemons_after_upgrade", side_effect=services),
        patch.object(update_mod, "refresh_mobile_after_upgrade", side_effect=mobile),
    ):
        stage_thread = threading.Thread(
            target=lambda: results.append(update_mod.refresh_daemons_after_upgrade())
        )
        stage_thread.start()
        assert inside["services"].wait(timeout=5)
        assert inside["mobile"].wait(timeout=5)
        release.set()
        stage_thread.join(timeout=5)
    assert not stage_thread.is_alive()
    assert len(seen) == 2 and seen[0] == seen[1], "both units share one deadline"
    refreshes = results[0]
    assert [refresh.name for refresh in refreshes[:2]] == ["s", "mobile"]
    stage_entry = refreshes[2]
    assert stage_entry.name == "daemon refresh stage"
    assert len(stage_entry.warnings) == 1
    warning = stage_entry.warnings[0]
    assert warning.startswith("warning: the daemon refresh stage did not finish within 0s")
    assert "run `lop services status`" in warning


def test_the_stage_overrun_sentence_names_the_stragglers() -> None:
    """The naming text, pinned without a schedule (round 1 review, finding 2).

    The overrun test above proves the warning FIRES; this pins what it SAYS —
    the straggler units by name when there are any, and no name when there are
    none (the stage can exceed its budget with everything already returned, e.g.
    a join that drained just past the deadline).
    """
    assert update_mod._stage_overrun_sentence(["services child", "mobile half"]) == (
        "warning: the daemon refresh stage did not finish within 75s — the services "
        "child, mobile half had not returned; run `lop services status` to see what "
        "is still moving"
    )
    assert update_mod._stage_overrun_sentence([]) == (
        "warning: the daemon refresh stage did not finish within 75s; run `lop services "
        "status` to see what is still moving"
    )


def test_update_command_no_plist_prints_only_install_lines(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step under test is the MOBILE one, so the daemons step is pinned quiet.

    Since audit A24 a host whose supervised daemons are not launchd agents adds
    its own "not refreshed" line to the same summary, which would make this
    assertion about an unrelated step. Pinning the daemons branch keeps the exit
    code, the child invocation and the exact output all decided by the mobile
    refresh, which is what the test is named for.
    """
    monkeypatch.setattr(update_mod, "_DAEMONS_ARE_LAUNCHD_AGENTS", True)
    with (
        _upgrade_cmd(),
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(False)),
        patch.object(update_mod, "_mobile_healthz_answers", return_value=False),
        patch("subprocess.run") as run,
    ):
        assert update_command(check=False) == 0
    captured = capsys.readouterr()
    run.assert_not_called()
    lines = captured.out.strip().splitlines()
    assert lines[:3] == [
        "local-operator 0.27.0 (latest is 0.28.0)",
        "upgrading via uv tool…",
        "installed 0.28.0",
    ]
    # The machine-readable report rides AFTER every human line; this run moved
    # nothing (no plists, no serves), and the report says exactly that.
    report = json.loads(lines[-1])["update_report"]
    assert report["install_version"] == "0.28.0"
    assert report["target"] == "0.28.0"
    assert report["serve"] == []
    assert captured.err == ""


def test_update_command_restarted_prints_phone_line(
    capsys: pytest.CaptureFixture[str], branded_image
) -> None:
    with (
        _upgrade_cmd(),
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run,
    ):
        assert update_command(check=False) == 0
    captured = capsys.readouterr()
    # See `test_refresh_restarts_via_new_distribution`: the isolation flag has
    # to survive the `lop update` path too, which is one of the two callers
    # that runs with a user cwd.
    assert run.call_args.args[0] == [
        procname.branded_argv0(procname.LABEL_MOBILE_RESTART),
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.update",
        "--refresh-mobile",
    ]
    # The image travels BESIDE the label and is always a real file — never the
    # label itself, which the kernel would try to execute. It is the branded
    # hardlink wherever one can be planted, and the interpreter where it cannot.
    image = run.call_args.kwargs["executable"]
    assert image != run.call_args.args[0][0]
    assert os.path.basename(image) in {procname.BRAND, os.path.basename(sys.executable)}
    assert "installed 0.28.0" in captured.out
    assert "mobile daemon restarted — refresh the phone UI" in captured.out
    assert captured.err == ""


def test_update_command_refresh_fail_still_zero(capsys: pytest.CaptureFixture[str]) -> None:
    completed = subprocess.CompletedProcess([], 1, stdout="", stderr="kickstart failed")
    with (
        _upgrade_cmd(),
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", return_value=completed) as run,
    ):
        assert update_command(check=False) == 0
    captured = capsys.readouterr()
    assert run.call_count == 1
    assert "installed 0.28.0" in captured.out
    # U1: the failure names the recovery, not just the cause.
    assert "warning: mobile daemon did not restart:" in captured.err
    assert "run lop mobile restart" in captured.err
    assert "kickstart failed" in captured.err


def test_update_command_refresh_missing_binary_still_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        _upgrade_cmd(),
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", side_effect=FileNotFoundError("No such file: launchctl")),
    ):
        assert update_command(check=False) == 0
    captured = capsys.readouterr()
    assert "installed 0.28.0" in captured.out
    assert "warning: mobile daemon did not restart:" in captured.err


def test_update_command_refresh_timeout_still_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        _upgrade_cmd(),
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(True)),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=30)),
    ):
        assert update_command(check=False) == 0
    assert "warning: mobile daemon did not restart:" in capsys.readouterr().err


def test_update_command_unsupervised_warns(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        _upgrade_cmd(),
        patch.object(update_mod, "_mobile_plist_path", return_value=_FakePlist(False)),
        patch.object(update_mod, "_mobile_healthz_answers", return_value=True),
        patch("subprocess.run") as run,
    ):
        assert update_command(check=False) == 0
    captured = capsys.readouterr()
    run.assert_not_called()
    assert "installed 0.28.0" in captured.out
    assert "warning: a mobile daemon is running unsupervised" in captured.err
    # U2: `lop mobile restart` is launchd-only and is NOT the fix here.
    assert "lop mobile serve" in captured.err
    assert "lop mobile restart" not in captured.err


def test_perform_upgrade_does_not_refresh(tmp_path: Path) -> None:
    with (
        patch.object(update_mod, "refresh_mobile_after_upgrade") as refresh,
        patch("subprocess.run") as run,
    ):
        out = perform_upgrade(
            target="0.28.0", kind=InstallKind.UV_TOOL, run=lambda _: 0, prefix=tmp_path
        )
    assert out == "0.28.0"
    refresh.assert_not_called()
    run.assert_not_called()


def test_installed_version_trusts_a_verified_checkout_in_either_direction() -> None:
    """A checkout that IS this install wins outright -- it is the running code.

    This used to take the MAXIMUM of the two, which only ever protected against
    a stray NEWER file. A stray OLDER one dragged the number DOWN, and no
    direction of `max` covers both, because the defect was never the comparison
    -- it was trusting a file whose relationship to the running code was
    unestablished. `_editable_source_version` now proves identity, so ordering
    is irrelevant and the source side is authoritative both ways:

    * forwards, the original bug: metadata never moves with the tree, so a
      checkout at 0.49.0 reported the 0.46.23 it was installed at (QA Q3/UX U13);
    * backwards, which `max` got wrong: an editable checkout deliberately moved
      to an OLDER revision really is running older code, and reporting the newer
      metadata would hide that.
    """
    with (
        patch.object(update_mod, "_editable_source_version", return_value="0.49.0"),
        patch.object(update_mod, "version", return_value="0.46.23"),
    ):
        assert update_mod.installed_version() == "0.49.0"

    with (
        patch.object(update_mod, "_editable_source_version", return_value="0.46.23"),
        patch.object(update_mod, "version", return_value="0.49.0"),
    ):
        assert update_mod.installed_version() == "0.46.23"


def test_installed_version_falls_back_to_metadata_without_a_verified_checkout() -> None:
    """Nothing proven about the tree leaves metadata as the only real input.

    This is the packaged-install case, and now also the case that broke: a
    stray checkout in the working directory yields `""` from the source side
    rather than overriding a correct install version.
    """
    with (
        patch.object(update_mod, "_editable_source_version", return_value=""),
        patch.object(update_mod, "version", return_value="0.49.2"),
    ):
        assert update_mod.installed_version() == "0.49.2"

    with (
        patch.object(update_mod, "_editable_source_version", return_value="0.49.2"),
        patch.object(update_mod, "version", side_effect=update_mod.PackageNotFoundError),
    ):
        assert update_mod.installed_version() == "0.49.2"

    # Neither side readable: empty, never an invented number.
    with (
        patch.object(update_mod, "_editable_source_version", return_value=""),
        patch.object(update_mod, "version", side_effect=update_mod.PackageNotFoundError),
    ):
        assert update_mod.installed_version() == ""


def test_editable_source_version_ignores_a_checkout_that_is_not_the_install(
    tmp_path: Path,
) -> None:
    """The measured defect: adjacency is not identity.

    The old implementation trusted any `pyproject.toml` beside the imported
    package, arguing that a released build has no adjacent project file and so
    could never read a stray one. That was false on a real install: a spawned
    child whose cwd was a checkout of this project imported THAT checkout, so
    `Path(__file__)` pointed into a tree the install had nothing to do with,
    and a 0.51.5 install reported 0.51.0.

    Here the module resolves inside `tmp_path` while the install's editable
    origin is a different directory -- exactly that shape.
    """
    stray = tmp_path / "stray-checkout"
    (stray / "local_operator").mkdir(parents=True)
    (stray / "pyproject.toml").write_text(
        '[project]\nname = "local-operator"\nversion = "0.9.9"\n', encoding="utf-8"
    )
    module = stray / "local_operator" / "update.py"
    module.write_text("", encoding="utf-8")

    with (
        patch.object(update_mod, "__file__", str(module)),
        patch.object(
            update_mod, "_editable_install_root", return_value=tmp_path / "the-real-install"
        ),
    ):
        assert update_mod._editable_source_version() == ""

    # ... and the same tree IS trusted once it is the install's editable source.
    with (
        patch.object(update_mod, "__file__", str(module)),
        patch.object(update_mod, "_editable_install_root", return_value=stray.resolve()),
    ):
        assert update_mod._editable_source_version() == "0.9.9"


def test_editable_source_version_ignores_a_non_editable_install(tmp_path: Path) -> None:
    """A packaged wheel has no editable `direct_url.json`, so no tree is trusted.

    Covers the released-build case directly: `_editable_install_root` returns
    `None`, and a `pyproject.toml` sitting next to the imported package -- which
    is what a stray checkout looks like -- must not be read.
    """
    stray = tmp_path / "checkout"
    (stray / "local_operator").mkdir(parents=True)
    (stray / "pyproject.toml").write_text(
        '[project]\nname = "local-operator"\nversion = "0.9.9"\n', encoding="utf-8"
    )
    with (
        patch.object(update_mod, "__file__", str(stray / "local_operator" / "update.py")),
        patch.object(update_mod, "_editable_install_root", return_value=None),
    ):
        assert update_mod._editable_source_version() == ""


def test_editable_install_root_reads_pep610_direct_url() -> None:
    """`dir_info.editable` plus a `file://` URL is the only accepted evidence."""
    with patch.object(
        update_mod,
        "_direct_url_payload",
        return_value={"url": "file:///tmp/checkout", "dir_info": {"editable": True}},
    ):
        assert update_mod._editable_install_root() == Path("/tmp/checkout").resolve()

    # A non-editable install (a wheel built from a temp dir, as `lop-update`
    # produces) names a path that is NOT the running tree; it must not qualify.
    with patch.object(
        update_mod,
        "_direct_url_payload",
        return_value={"url": "file:///tmp/build-dir", "dir_info": {}},
    ):
        assert update_mod._editable_install_root() is None

    for payload in ({"dir_info": {"editable": True}}, {"url": "https://pypi.org/x"}, None):
        with patch.object(update_mod, "_direct_url_payload", return_value=payload):
            assert update_mod._editable_install_root() is None


def test_editable_source_version_never_raises() -> None:
    """ "Cheap and total": a version readout must degrade to `""`, never throw."""
    with patch.object(update_mod, "_editable_install_root", side_effect=OSError("boom")):
        assert update_mod._editable_source_version() == ""


def _metadata_dir(root: Path, name: str, version: str, direct_url: str | None = None) -> Path:
    """Write a real on-disk metadata directory `importlib.metadata` can discover."""
    path = root / name
    path.mkdir(parents=True)
    key = "METADATA" if name.endswith(".dist-info") else "PKG-INFO"
    (path / key).write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n", encoding="utf-8"
    )
    if direct_url is not None:
        (path / "direct_url.json").write_text(direct_url, encoding="utf-8")
    return path


def test_direct_url_payload_ignores_a_shadowing_egg_info(tmp_path: Path) -> None:
    """A stale `*.egg-info` must not make a real editable install look absent.

    THE REGRESSION THIS PINS. `local_operator.egg-info/` is a gitignored build
    artifact that any `pip install -e` / `setup.py` run leaves in the checkout,
    so it is present in real trees. Whenever the cwd is on `sys.path` it sorts
    AHEAD of site-packages, and `distribution("local-operator")` -- which
    returns the first name match in path order -- resolves to it. Egg-info
    metadata predates PEP 610 and carries no `direct_url.json`, so reading the
    marker through that single lookup answered "not an editable install" for an
    install that plainly was one: `_editable_install_root()` returned `None`,
    the identity check failed against its own tree, and `installed_version()`
    fell through to the stale `PKG-INFO` number.

    Measured on a genuine `uv pip install -e` with `pyproject.toml` at 0.51.7
    and a leftover `PKG-INFO` at 0.46.23, that reported **0.46.23** -- the
    Settings > Updates staleness (QA Q3 / UX U13) reintroduced by the shadow.

    Real metadata directories on disk, not a patched payload: the ordering IS
    the defect, so a fixture that hands over one distribution cannot observe it.
    """
    site = tmp_path / "site"
    # Written egg-info first so it is the earlier entry in discovery order,
    # which is the shape that shadowed the dist-info on a real checkout.
    _metadata_dir(site, "local_operator.egg-info", "0.46.23")
    _metadata_dir(
        site,
        "local_operator-0.51.7.dist-info",
        "0.51.7",
        direct_url='{"url": "file:///real/checkout", "dir_info": {"editable": true}}',
    )

    def _scan(*, name: str) -> list[object]:
        from importlib.metadata import distributions

        return list(distributions(name=name, path=[str(site)]))

    with patch.object(update_mod, "distributions", _scan):
        # The egg-info is found FIRST and has no marker; the dist-info's must
        # still be the answer, or a real editable install reads as no install.
        assert update_mod._direct_url_payload() == {
            "url": "file:///real/checkout",
            "dir_info": {"editable": True},
        }
        assert update_mod._editable_install_root() == Path("/real/checkout").resolve()


def test_installed_version_survives_a_shadowing_egg_info(tmp_path: Path) -> None:
    """End to end: the checkout's version wins over the shadowed stale number.

    `_direct_url_payload` is the unit; this is the number the user actually
    sees. `version("local-operator")` still resolves to the egg-info's stale
    0.46.23 (that shadowing is `importlib.metadata`'s behaviour and not ours to
    change), so this asserts the correction survives all the way out.
    """
    site = tmp_path / "site"
    checkout = tmp_path / "checkout"
    (checkout / "local_operator").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text(
        '[project]\nname = "local-operator"\nversion = "0.51.7"\n', encoding="utf-8"
    )
    _metadata_dir(site, "local_operator.egg-info", "0.46.23")
    _metadata_dir(
        site,
        "local_operator-0.51.7.dist-info",
        "0.51.7",
        direct_url=json.dumps({"url": checkout.resolve().as_uri(), "dir_info": {"editable": True}}),
    )

    def _scan(*, name: str) -> list[object]:
        from importlib.metadata import distributions

        return list(distributions(name=name, path=[str(site)]))

    with (
        patch.object(update_mod, "distributions", _scan),
        patch.object(update_mod, "__file__", str(checkout / "local_operator" / "update.py")),
        # The shadow the egg-info casts over the metadata channel, reproduced.
        patch.object(update_mod, "version", return_value="0.46.23"),
    ):
        assert update_mod.installed_version() == "0.51.7"


# ---------------------------------------------------------------------------
# Build stamps: the comparable token a viewer and a runtime skew against
# ---------------------------------------------------------------------------


def test_source_ref_reads_the_commit_lop_update_recorded(tmp_path: Path) -> None:
    """``.lop-source`` holds ``<git-sha> <tag>``; only the sha identifies a build.

    The tag half repeats across every rebuild of one release, so keying on it
    would report two genuinely different builds as identical — which is the
    exact drift this host produces most often.
    """
    (tmp_path / ".lop-source").write_text(
        "4d3ce1d1a48f4f3b799efdfabb014979e70e0630 v0.49.0\n", encoding="utf-8"
    )
    assert update_mod.source_ref(tmp_path) == "4d3ce1d1a48f4f3b799efdfabb014979e70e0630"


def test_source_ref_is_empty_without_a_marker(tmp_path: Path) -> None:
    """PyPI wheels, pipx installs and editable checkouts have no marker.

    Empty rather than an error: those installs fall back to comparing on the
    distribution version alone, and dev-tree skew is out of scope by design.
    """
    assert update_mod.source_ref(tmp_path) == ""


def test_source_ref_survives_an_unreadable_marker(tmp_path: Path) -> None:
    """A build token is decoration on a diagnostic path.

    It is read at adopt, engage and bind — seams that must never fail because
    a marker file was a directory or had its permissions changed underneath.
    """
    (tmp_path / ".lop-source").mkdir()
    assert update_mod.source_ref(tmp_path) == ""


def test_source_ref_of_an_empty_marker_is_empty(tmp_path: Path) -> None:
    (tmp_path / ".lop-source").write_text("   \n", encoding="utf-8")
    assert update_mod.source_ref(tmp_path) == ""


def test_installed_build_pairs_the_version_with_the_ref(tmp_path: Path) -> None:
    (tmp_path / ".lop-source").write_text("abc1234def v0.49.0\n", encoding="utf-8")
    with patch.object(update_mod, "installed_version", return_value="0.49.0"):
        stamp = update_mod.installed_build(tmp_path)
    assert stamp == update_mod.BuildStamp(version="0.49.0", source_ref="abc1234def")


def test_same_version_rebuilds_are_different_builds() -> None:
    """The case that motivates the ref, stated as an equality.

    ``lop-update`` builds from ``main`` while ``pyproject.toml`` still names
    the last released version, so two different builds share one version
    string. Comparing on version alone reports "no drift" for the drift this
    host actually has.
    """
    before = update_mod.BuildStamp(version="0.49.0", source_ref="aaaaaaa1111")
    after = update_mod.BuildStamp(version="0.49.0", source_ref="bbbbbbb2222")
    assert before != after
    assert before.version == after.version, "the version alone cannot tell them apart"


def test_source_ref_ignores_the_pypi_sentinel(tmp_path: Path) -> None:
    """``pypi <version>`` is an honest "no commit", not a ref to render.

    A PyPI upgrade has no git commit at all. The marker still records what is
    installed, so the file exists — but ``source_ref`` must not hand a caller
    the word ``pypi`` to print as ``0.51.9@pypi``.
    """
    (tmp_path / ".lop-source").write_text("pypi 0.51.9\n", encoding="utf-8")
    assert update_mod.source_ref(tmp_path) == ""
    assert update_mod.installed_build(tmp_path).source_ref == ""


def test_is_git_snapshot_follows_the_token_not_the_files_existence(tmp_path: Path) -> None:
    """The regression this whole change is about, stated as a predicate.

    Before ``/update`` wrote the marker, existence WAS the test — correct only
    while ``lop-update`` was the sole writer. Now a wheel installed over a git
    snapshot leaves a marker behind, and calling that host a git snapshot
    would keep printing "this runtime was built from git" about a wheel.
    """
    marker = tmp_path / ".lop-source"

    marker.write_text("4d3ce1d1a48f4f3b799efdfabb014979e70e0630 main\n", encoding="utf-8")
    assert update_mod.is_git_snapshot(tmp_path) is True

    marker.write_text("pypi 0.51.9\n", encoding="utf-8")
    assert update_mod.is_git_snapshot(tmp_path) is False


def test_write_source_marker_records_a_pypi_install(tmp_path: Path) -> None:
    assert update_mod.write_source_marker(tmp_path, version="0.51.9") is True
    assert (tmp_path / ".lop-source").read_text(encoding="utf-8") == "pypi 0.51.9\n"
    assert update_mod.source_ref(tmp_path) == ""
    assert update_mod.is_git_snapshot(tmp_path) is False


def test_write_source_marker_keeps_lop_updates_two_token_shape(tmp_path: Path) -> None:
    """``lop-update`` is a second writer, out of this tree; the format is the contract.

    It writes ``printf '%s %s\\n' "$COMMIT" "$REF"``. Writing the same shape
    here is what keeps the two interchangeable — a marker written by either
    reads identically through ``source_ref``.
    """
    sha = "4d3ce1d1a48f4f3b799efdfabb014979e70e0630"
    assert update_mod.write_source_marker(tmp_path, version="0.51.9", commit=sha, ref="main")
    assert (tmp_path / ".lop-source").read_text(encoding="utf-8") == f"{sha} main\n"
    assert update_mod.source_ref(tmp_path) == sha
    assert update_mod.is_git_snapshot(tmp_path) is True


def test_write_source_marker_appends_the_fallback_note_as_a_third_token(
    tmp_path: Path,
) -> None:
    """A source build that asked for a release must record WHY it is not one.

    The ``--from-snapshot`` classifier's fallback reason rides into the marker
    as a third token, so "why is a released-looking version not the wheel?" is
    answerable from the installed tree alone. It is an ANNOTATION: readers take
    the commit out of the first token (``source_ref``) and must never read the
    note as part of it.
    """
    sha = "4d3ce1d1a48f4f3b799efdfabb014979e70e0630"
    assert update_mod.write_source_marker(
        tmp_path, version="0.66.0", commit=sha, ref="main", note="unreleased-ref"
    )
    assert (tmp_path / ".lop-source").read_text(encoding="utf-8") == f"{sha} main unreleased-ref\n"
    assert update_mod.source_ref(tmp_path) == sha
    assert update_mod.is_git_snapshot(tmp_path) is True


def test_write_source_marker_replaces_a_stale_marker(tmp_path: Path) -> None:
    """The reported state: a marker naming the build the upgrade DISPLACED."""
    stale = "f1cd77900182616a683c4e7e58f0b0e01be580b3"
    (tmp_path / ".lop-source").write_text(f"{stale} main\n", encoding="utf-8")
    assert update_mod.source_ref(tmp_path) == stale

    update_mod.write_source_marker(tmp_path, version="0.51.9")
    assert update_mod.source_ref(tmp_path) == ""
    assert (tmp_path / ".lop-source").read_text(encoding="utf-8") == "pypi 0.51.9\n"


def test_write_source_marker_never_raises_on_an_unwritable_root(tmp_path: Path) -> None:
    """A failed marker write must not turn a SUCCESSFUL upgrade into an error."""
    missing = tmp_path / "does-not-exist"
    assert update_mod.write_source_marker(missing, version="0.51.9") is False


def test_write_source_marker_leaves_no_temp_file_behind(tmp_path: Path) -> None:
    """Temp-and-rename: a reader must never see a partial marker.

    ``RuntimeServer.__init__`` reads this file, so a torn write would reach
    every runtime on the host (review round 1, R1-2).

    NOT SUFFICIENT ON ITS OWN. A plain ``path.write_text`` leaves no temp file
    either, so this assertion is satisfied by the very implementation it reads
    as rejecting; it passed against both non-atomic mutants in review round 1.
    The two tests below are the ones that discriminate — this one only pins
    that the temp file is cleaned up.
    """
    update_mod.write_source_marker(tmp_path, version="0.51.9")
    assert sorted(p.name for p in tmp_path.iterdir()) == [".lop-source"]


def test_write_source_marker_installs_by_rename_not_by_writing_in_place(
    tmp_path: Path,
) -> None:
    """The destination is only ever reached by a rename, never opened for write.

    THIS IS THE ATOMICITY GUARD, and it is structural rather than timed: a
    rename REPLACES the destination, so the inode a reader would open changes;
    truncating the destination in place (``path.write_text``, or a
    ``shutil.copyfile`` over it) keeps the same inode and exposes a window in
    which a concurrent ``RuntimeServer.__init__`` reads a half-written marker.
    Inode identity is a fact about how the file got there, so this cannot flake
    the way a race-the-writer test would.

    Verified to discriminate (review round 1, R1-1): both the ``write_text``
    and ``copyfile`` mutants keep the inode and fail here.
    """
    marker = tmp_path / ".lop-source"
    marker.write_text("f1cd77900182 main\n", encoding="utf-8")
    before = marker.stat().st_ino

    assert update_mod.write_source_marker(tmp_path, version="0.51.9") is True

    after = marker.stat().st_ino
    assert after != before, (
        "the marker must be installed by renaming a fully-written temp file over it; "
        f"the inode was unchanged ({before}), so the destination was written in place"
    )


def test_a_failed_marker_write_leaves_the_previous_marker_byte_intact(
    tmp_path: Path,
) -> None:
    """A write that cannot start must not damage what is already there.

    The companion to the rename guard above, covering the failure path: with
    the temp file unavailable there is nothing to rename, so the function has
    to report ``False`` and leave the existing marker exactly as it found it.
    An implementation that writes the destination directly reports success and
    overwrites a marker it never managed to replace — which is worse than not
    writing at all, because every runtime on the host then reads it.
    """
    marker = tmp_path / ".lop-source"
    stale = "f1cd77900182 main\n"
    marker.write_text(stale, encoding="utf-8")

    with patch.object(update_mod.tempfile, "mkstemp", side_effect=OSError("no temp")):
        assert update_mod.write_source_marker(tmp_path, version="0.51.9") is False

    assert marker.read_text(encoding="utf-8") == stale


def test_upgrading_a_uv_tool_records_what_it_just_installed(tmp_path: Path) -> None:
    """End to end over ``perform_upgrade``: the marker follows the payload.

    Nothing in Python wrote ``.lop-source`` before this, so an upgrade driven
    from ``lop update`` or the TUI's ``/update`` left it naming the displaced
    build for as long as the host lived.
    """
    stale = "f1cd77900182616a683c4e7e58f0b0e01be580b3"
    (tmp_path / ".lop-source").write_text(f"{stale} main\n", encoding="utf-8")

    perform_upgrade(target="0.51.9", kind=InstallKind.UV_TOOL, run=lambda _: 0, prefix=tmp_path)

    assert (tmp_path / ".lop-source").read_text(encoding="utf-8") == "pypi 0.51.9\n"
    assert update_mod.source_ref(tmp_path) == "", "no commit may be invented for a wheel"


def test_a_failed_upgrade_leaves_the_marker_alone(tmp_path: Path) -> None:
    """The marker describes what is INSTALLED, and a failed install changed nothing."""
    stale = "f1cd77900182616a683c4e7e58f0b0e01be580b3"
    (tmp_path / ".lop-source").write_text(f"{stale} main\n", encoding="utf-8")

    with pytest.raises(UpdateError):
        perform_upgrade(target="0.51.9", kind=InstallKind.UV_TOOL, run=lambda _: 1, prefix=tmp_path)

    assert update_mod.source_ref(tmp_path) == stale


def test_only_the_uv_tool_layout_gets_a_marker(tmp_path: Path) -> None:
    """pipx and pip installs never had a marker and gain nothing from one."""
    perform_upgrade(target="0.51.9", kind=InstallKind.PIPX, run=lambda _: 0, prefix=tmp_path)
    assert not (tmp_path / ".lop-source").exists()


def test_build_marker_age_reads_the_newest_write_not_the_marker(tmp_path: Path) -> None:
    """The settle guard must not be disarmed by a marker older than the payload.

    A stale marker reported a minutes-old install as ~19000 s old on the
    reporting host. Taking the most recent of marker and dist-info can only
    make the age smaller, and a smaller age makes the guard wait longer —
    the safe direction.
    """
    marker = tmp_path / ".lop-source"
    marker.write_text("pypi 0.51.9\n", encoding="utf-8")
    old = time.time() - 19_000
    os.utime(marker, (old, old))

    dist_dir = tmp_path / "local_operator-0.51.9.dist-info"
    dist_dir.mkdir()

    class _Located:
        _path = dist_dir

    with patch.object(update_mod, "distribution", return_value=_Located()):
        age = update_mod.build_marker_age_s(tmp_path)

    assert age is not None
    assert age < 60, f"the fresh dist-info must win over the stale marker, got {age}"


def test_build_marker_age_is_none_without_either_signal(tmp_path: Path) -> None:
    with patch.object(update_mod, "distribution", side_effect=PackageNotFoundError()):
        assert update_mod.build_marker_age_s(tmp_path) is None


def test_a_build_label_names_the_ref_only_when_there_is_one() -> None:
    """Notice copy: ``0.49.0`` on a wheel, ``0.49.0@4d3ce1d`` on a snapshot."""
    assert update_mod.BuildStamp(version="0.49.0").label() == "0.49.0"
    assert (
        update_mod.BuildStamp(version="0.49.0", source_ref="4d3ce1d1a48").label()
        == "0.49.0@4d3ce1d"
    )
    assert update_mod.BuildStamp(version="").label() == "unknown"


def test_installed_version_rereads_disk_within_one_process(tmp_path: Path) -> None:
    """The empirical claim the whole design rests on, pinned as a test.

    Drift detection compares what THIS process loaded against what is on disk
    NOW, which only works if ``importlib.metadata`` actually re-reads. It
    does, because the dist-info DIRECTORY NAME carries the version, so even a
    path-keyed cache misses. Asserted on a synthetic distribution so the test
    owns both sides and never depends on the real install.
    """
    import sys as _sys
    from importlib.metadata import version as _version

    site = tmp_path / "site"
    old = site / "skewpkg-0.46.23.dist-info"
    old.mkdir(parents=True)
    (old / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: skewpkg\nVersion: 0.46.23\n", encoding="utf-8"
    )
    _sys.path.insert(0, str(site))
    try:
        assert _version("skewpkg") == "0.46.23"
        new = site / "skewpkg-0.49.0.dist-info"
        new.mkdir()
        (new / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: skewpkg\nVersion: 0.49.0\n", encoding="utf-8"
        )
        import shutil

        shutil.rmtree(old)
        assert _version("skewpkg") == "0.49.0", (
            "importlib.metadata must re-read disk in a live process, or a TUI "
            "can never notice that lop-update replaced the install under it"
        )
    finally:
        _sys.path.remove(str(site))


def test_cli_version_flag_reports_the_running_build(tmp_path: Path) -> None:
    """`--version` must answer from `installed_version()`, not raw metadata.

    THE SURFACE THE USER CHECKS FIRST. Install metadata is written once and
    never moves when the checkout's `pyproject.toml` does, so
    `importlib.metadata.version("local-operator")` reports the version an
    editable install was CREATED at rather than the one it is running — and a
    leftover `*.egg-info` shadows the real dist-info downward on top of that.
    `installed_version()` corrects both; `--version` used to bypass it, so the
    one surface a user reads to answer "which build am I on?" was also the one
    still answering from the stale channel. That was the reported symptom this
    change ships with, so shipping it uncorrected invites a duplicate report of
    the bug it fixes.

    THE FIXTURE HAS TO CREATE THE DIVERGENCE, or the test is vacuous: in a
    clean checkout both channels agree, so asserting they match passes just as
    well on the bypassing form (verified — the first version of this test did).
    So the editable source is pinned to a version the metadata does not have,
    which is the ordinary state of any editable checkout after a release bump.

    Driven as a REAL SUBPROCESS through the parser builder, because the value
    is baked in at construction time by an `argparse` `action="version"`: an
    in-process call reads whatever the already-imported `cli` module captured,
    which is exactly what a stale `.pyc` would hide.
    """
    repo = Path(__file__).resolve().parents[2]
    marker = "9.9.9"
    # Force the two channels apart: `_editable_source_version` is the input
    # `installed_version()` prefers, and no real metadata can report 9.9.9.
    probe = (
        "import local_operator.update as u;"
        f"u._editable_source_version=lambda: {marker!r};"
        "import local_operator.cli as c;"
        "p=c.build_cli_parser();"
        "a=[x for x in p._actions if '--version' in getattr(x,'option_strings',[])][0];"
        "print(a.version)"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd=str(repo)
    )
    assert out.returncode == 0, f"probe failed:\n{out.stderr[-2000:]}"
    printed = out.stdout.strip().splitlines()[-1]
    assert printed == f"v{marker}", (
        "`--version` did not read through installed_version(): "
        f"got {printed!r}, expected 'v{marker}'. A raw "
        "importlib.metadata.version() call reports the installed metadata and "
        "cannot see the running checkout's version."
    )


def test_from_snapshot_builds_the_mobile_bundle_before_installing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two installers used to disagree about whether a snapshot has a UI.

    `~/.local/bin/lop-update` builds the bundle into the tree it prepares; the
    in-package `--from-snapshot` path did not, so the generation it installed
    carried the web SOURCES and no `dist/` — the phone answered 503 "bundle not
    built" until someone ran `lop mobile install` on that machine (2026-09-19).
    """
    snapshot = tmp_path / "snapshot"
    web = snapshot / "local_operator" / "mobile" / "web"
    web.mkdir(parents=True)
    (web / "package.json").write_text("{}", encoding="utf-8")
    order: list[str] = []

    def build(web_dir: Path, runner: list[str] | None = None) -> str | None:
        order.append(f"build{tuple(runner or ())}")
        (web_dir / "dist").mkdir()
        (web_dir / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
        return None

    def install(path: Path, **kwargs: Any) -> None:
        order.append("installed")
        # Before uv copies the tree, not after: a bundle built afterwards never
        # reaches the generation.
        assert (path / web.relative_to(snapshot) / "dist" / "index.html").is_file()

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "resolve_snapshot", return_value=SnapshotSource(path=snapshot)),
        patch.object(install_mod, "_package_runner", return_value=(["pnpm"], None)),
        patch.object(install_mod, "_build_bundle", side_effect=build),
        patch.object(update_mod, "install_into_generation", side_effect=install),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 0

    assert order == ["build('pnpm',)", "installed"]
    assert "lop-update: mobile web bundle: built" in capsys.readouterr().out


def test_from_snapshot_without_node_refuses_to_install_a_ui_less_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No Node, and web sources present: the update REFUSES rather than flipping.

    This test used to assert the opposite — no Node was a documented skip that
    installed anyway, on the theory that the daemon heals itself at `lop mobile
    install` on a host that has Node. The measured record says the healing never
    happened: the skip is exactly the path that flipped generations
    0.61.13-0.61.16, 0.61.18 and 0.62.0 to `current` with no UI, exit 0, a phone
    answering 503 and `lop mobile status` still reporting `healthy: yes`. A
    snapshot with web sources and no servable dist is now a failed update whose
    remedy is printed; the tolerance that remains is for a tree with NO web
    sources at all (see
    :func:`test_from_snapshot_without_web_sources_still_installs`).
    """
    snapshot = tmp_path / "snapshot"
    web = snapshot / "local_operator" / "mobile" / "web"
    web.mkdir(parents=True)
    (web / "package.json").write_text("{}", encoding="utf-8")
    installed: list[Path] = []

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "resolve_snapshot", return_value=SnapshotSource(path=snapshot)),
        patch.object(install_mod.shutil, "which", return_value=None),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: installed.append(path),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 1

    assert installed == [], "a generation with no UI must never be flipped to current"
    captured = capsys.readouterr()
    assert (
        "lop-update: mobile web bundle: skipped (node not installed; build at `lop mobile install`)"
        in captured.out
    )
    assert "skipped (node not installed; build at `lop mobile install`)" in captured.out
    assert "refusing to install this build" in captured.err
    assert "lop mobile install" in captured.err, "the refusal names the remedy"


def test_from_snapshot_does_not_install_when_the_bundle_build_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """THE DEFECT, in one reading: a failed bundle build must not install.

    ``snapshot_bundle`` returns a status STRING and never raises, and the caller
    printed it and installed anyway — so a snapshot whose bundle did not build
    was flipped to `current` with no UI and exit 0. The status here is the exact
    spelling ``snapshot_bundle`` produces on a failed build, and the install
    call is asserted ABSENT rather than merely expected to be harmless: the
    generation flip is the damage.
    """
    snapshot = tmp_path / "snapshot"
    web = snapshot / "local_operator" / "mobile" / "web"
    web.mkdir(parents=True)
    (web / "package.json").write_text("{}", encoding="utf-8")
    installed: list[Path] = []

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "resolve_snapshot", return_value=SnapshotSource(path=snapshot)),
        patch.object(
            install_mod, "snapshot_bundle", return_value="FAILED (pnpm build failed: boom)"
        ),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: installed.append(path),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 1

    assert installed == [], "the install call must not be made at all"
    captured = capsys.readouterr()
    # The status keeps its own line on stdout; the refusal does NOT re-splice it
    # (design round 1, D1), so the two are asserted on the streams they belong to.
    assert "FAILED (pnpm build failed: boom)" in captured.out
    assert "FAILED (pnpm build failed: boom)" not in captured.err
    assert "refusing to install this build" in captured.err
    # One vocabulary for the thing that is missing (D3): the sentence says "mobile
    # web UI" and does not spend "bundle"/"UI"/"generation" on the same object.
    assert "mobile web UI to serve" in captured.err
    assert "generation" not in captured.err
    # The primary remedy is named unconditionally; the npx clause only where npx
    # resolves, exactly as `_pin_mismatch` builds its own route list — so the
    # assertion moves with the host rather than pinning a command this machine may
    # not have (the same shape the bundle-bound suite uses for its routes).
    assert "lop mobile install" in captured.err
    assert ("npx --yes pnpm@11.22.0" in captured.err) == (install_mod._shim_argv("npx") is not None)
    assert ("pnpm@11.22.0" in captured.err) == (install_mod._shim_argv("npx") is not None)


def test_from_snapshot_refusal_names_a_typed_fetch_only_for_an_exact_pin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A range pin must not be advertised as something the reader can fetch (D2).

    ``_runner_or_refusal`` refuses to auto-fetch a range, so recommending
    ``npx --yes pnpm@^11`` in the same breath says "we will not do this" and then
    "you do it" — and ``pnpm@^11`` is not a version ``npx`` can be asked for. For
    a range the refusal names the pin as a range and says a by-hand fetch has to
    name a concrete version; the typed ``npx`` command is offered only for an
    exact pin.
    """
    snapshot = tmp_path / "snapshot"
    web = snapshot / "local_operator" / "mobile" / "web"
    web.mkdir(parents=True)
    (web / "package.json").write_text('{"packageManager":"pnpm@^11"}', encoding="utf-8")

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "resolve_snapshot", return_value=SnapshotSource(path=snapshot)),
        patch.object(install_mod, "snapshot_bundle", return_value="FAILED (boom)"),
        patch.object(update_mod, "install_into_generation") as install,
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 1

    install.assert_not_called()
    err = capsys.readouterr().err
    assert "pins a range (`pnpm@^11`)" in err
    assert "name a concrete version" in err
    assert "npx --yes pnpm@^11" not in err, "a range is not something the reader can fetch"


def test_from_snapshot_refusal_reclaims_a_temporary_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal path must reclaim a ref snapshot's extracted tree.

    ``--from-snapshot <ref>`` is the form that EXTRACTS: ``resolve_snapshot``
    untars the archive into ``$TMPDIR/lop-snapshot-*`` and marks the source
    ``temporary=True``, and the ``finally`` that removes it is the only thing
    standing between repeated refused updates and a full /tmp (~95 MB per
    extract, measured). The guard's early return used to sit ABOVE that
    ``finally``, so every refusal leaked one — invisible to the directory-form
    tests, where ``temporary`` is False and nothing is ever extracted.

    The tree is asserted GONE, not merely "the install did not run": the leak is
    the finding.
    """
    snapshot = tmp_path / "extract"
    web = snapshot / "local_operator" / "mobile" / "web"
    web.mkdir(parents=True)
    (web / "package.json").write_text("{}", encoding="utf-8")
    installed: list[Path] = []

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=SnapshotSource(path=snapshot, ref="main", temporary=True),
        ),
        patch.object(
            install_mod, "snapshot_bundle", return_value="FAILED (pnpm build failed: boom)"
        ),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: installed.append(path),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 1

    assert installed == []
    assert not snapshot.exists(), "a refused ref snapshot leaked its extracted tree"
    assert "refusing to install this build" in capsys.readouterr().err


def test_from_snapshot_refusal_survives_an_unremovable_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed reclaim must not turn the refusal into a traceback.

    ``_remove_tree`` is best-effort by contract, and the refusal's own exit code
    and message are what the caller acts on — an exception out of the ``finally``
    would replace a clear refusal with a traceback and a different exit status.
    """
    snapshot = tmp_path / "extract"
    web = snapshot / "local_operator" / "mobile" / "web"
    web.mkdir(parents=True)

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=SnapshotSource(path=snapshot, ref="main", temporary=True),
        ),
        patch.object(install_mod, "snapshot_bundle", return_value="FAILED (boom)"),
        patch.object(update_mod, "_remove_tree", return_value=False),
        patch.object(update_mod, "install_into_generation") as install,
    ):
        assert update_mod._snapshot_command("main") == 1

    install.assert_not_called()


def test_from_snapshot_refuses_a_truncated_web_tree_with_no_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `web/` tree that lost its manifest is BROKEN, not UI-less.

    ``_bundle_state`` answers ``missing-sources`` for any tree with neither
    `dist/` nor `package.json`, so a tolerance keyed on that classifier alone
    treats a shallow copy that kept ``web/src/`` and dropped the manifest as "no
    UI either way" and installs it. It is not "no UI either way" — it is a web
    tree that cannot build, which is the state the guard exists to refuse. The
    `web/` DIRECTORY is what distinguishes the two, so that is what the guard
    keys on.
    """
    snapshot = tmp_path / "snapshot"
    web = snapshot / "local_operator" / "mobile" / "web"
    (web / "src").mkdir(parents=True)
    (web / "src" / "main.tsx").write_text("export {};\n", encoding="utf-8")
    installed: list[Path] = []

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "resolve_snapshot", return_value=SnapshotSource(path=snapshot)),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: installed.append(path),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 1

    assert installed == [], "a web tree that cannot build must not be installed"
    assert "refusing to install this build" in capsys.readouterr().err


def test_from_snapshot_without_web_sources_still_installs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tolerance the guard KEEPS: a tree with no web directory installs.

    ``snapshot_bundle`` says ``skipped (no web sources in snapshot)`` for such a
    tree, and there is no UI for the snapshot to be missing — so refusing it
    would break the non-web snapshots this command legitimately installs. Both
    halves are asserted, because a guard that refused everything would pass the
    tests above and be just as wrong.

    The tolerance keys on ``web/`` being ABSENT rather than on ``package.json``:
    see :func:`test_from_snapshot_refuses_a_truncated_web_tree_with_no_manifest`,
    the shallow-copy case the classifier alone would have waved through.
    """
    snapshot = tmp_path / "snapshot"
    (snapshot / "local_operator").mkdir(parents=True)
    installed: list[Path] = []

    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "resolve_snapshot", return_value=SnapshotSource(path=snapshot)),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: installed.append(path),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 0

    assert installed == [snapshot]
    assert (
        "lop-update: mobile web bundle: skipped (no web sources in snapshot)"
        in capsys.readouterr().out
    )


# ---------------------------------------------------------------------------
# The --from-snapshot ROUTE: a ref that IS a published release installs the
# published macOS wheel — the only artifact carrying lop-keyagent.app — and
# every other ref, and every inability to CONFIRM, keeps the source build and
# says so. See ``update.classify_snapshot_install``.
# ---------------------------------------------------------------------------


def _git_run(repo: Path, *args: str) -> str:
    """Run git in a throwaway repository; identity/signing are pinned per call
    so a developer's global config cannot change the result."""
    proc = subprocess.run(
        [
            "git",
            "-c",
            "user.email=route@example.invalid",
            "-c",
            "user.name=route",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _release_repo(
    tmp_path: Path, *, tag: str | None = "v1.2.3", version: str = "1.2.3"
) -> tuple[Path, str]:
    """A one-commit repository whose ``pyproject.toml`` names ``version``.

    Real git, not a double: the classifier's whole point is the EXACT
    tag-at-commit question, and a fake for ``git tag --points-at`` would be a
    second implementation of the thing under test.
    """
    repo = tmp_path / "checkout"
    repo.mkdir(parents=True)
    _git_run(repo, "init", "-q")
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "local-operator"\nversion = "{version}"\n', encoding="utf-8"
    )
    _git_run(repo, "add", "-A")
    _git_run(repo, "commit", "-q", "-m", "one")
    commit = _git_run(repo, "rev-parse", "HEAD").strip()
    if tag:
        _git_run(repo, "tag", tag)
    return repo, commit


def _ref_snapshot(path: Path, *, commit: str, version: str, ref: str = "main") -> SnapshotSource:
    return SnapshotSource(path=path, commit=commit, ref=ref, version=version, temporary=True)


def _snapshot_dir(tmp_path: Path) -> Path:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    return snapshot


def _wheel_entry(filename: str, *, yanked: bool = False) -> dict[str, Any]:
    return {"filename": filename, "packagetype": "bdist_wheel", "yanked": yanked}


def _release_document(version: str, *entries: dict[str, Any]) -> dict[str, Any]:
    return {"info": {"version": version, "yanked": False}, "urls": list(entries)}


def test_classify_routes_a_released_ref_to_the_published_macos_wheel(tmp_path: Path) -> None:
    """The exact YES: tag at the commit, matching version, universal2 wheel on
    PyPI. The artifact named must be the one the release pipeline injected the
    signed key agent into (``make_macos_wheel.py``) — not the
    ``py3-none-any`` wheel, which has no bundle, and not the sdist."""
    repo, commit = _release_repo(tmp_path)
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")
    document = _release_document(
        "1.2.3",
        _wheel_entry("local_operator-1.2.3-py3-none-any.whl"),
        _wheel_entry("local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl"),
        {"filename": "local_operator-1.2.3.tar.gz", "packagetype": "sdist", "yanked": False},
    )

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")),
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.install_from_wheel is True
    assert route.version == "1.2.3"
    assert route.artifact == "local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl"


def test_classify_an_unreleased_commit_falls_back_without_asking_pypi(tmp_path: Path) -> None:
    """The common fleet case (``main`` the day after a release): no tag at the
    commit. The route must be the source build AND must not even ask PyPI — a
    tree's version string still names the LAST release, so "is this version on
    PyPI" would answer yes for the wrong reason."""
    repo, commit = _release_repo(tmp_path, tag=None)
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(update_mod, "_pypi_release_document") as pypi,
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.install_from_wheel is False
    assert route.reason == update_mod.FALLBACK_UNRELEASED
    assert route.detail == f"no release tag points at main @ {commit[:12]}"
    pypi.assert_not_called()


def test_classify_a_commit_merely_reachable_from_a_release_is_not_released(
    tmp_path: Path,
) -> None:
    """THE discriminator the classifier turns on: ``git describe`` would answer
    ``v1.2.3-1-g<sha>`` for this commit, and a describe-based route would
    install the release wheel for a tree the tag does NOT name. The commit must
    carry the tag ITSELF."""
    repo = tmp_path / "checkout"
    repo.mkdir(parents=True)
    _git_run(repo, "init", "-q")
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    _git_run(repo, "add", "-A")
    _git_run(repo, "commit", "-q", "-m", "one")
    _git_run(repo, "tag", "v1.2.3")
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    _git_run(repo, "add", "-A")
    _git_run(repo, "commit", "-q", "-m", "two")
    tip = _git_run(repo, "rev-parse", "HEAD").strip()
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=tip, version="1.2.3")

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(update_mod, "_pypi_release_document") as pypi,
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.reason == update_mod.FALLBACK_UNRELEASED
    assert route.detail == f"no release tag points at main @ {tip[:12]}"
    pypi.assert_not_called()


def test_classify_a_tag_naming_another_version_falls_back(tmp_path: Path) -> None:
    """A tag AT the commit is not enough: if it does not name the tree's own
    version, two releases claim one commit and the honest answer is "cannot
    confirm" — fail toward source, and say what WAS found."""
    repo, commit = _release_repo(tmp_path, tag="v9.9.9")
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(update_mod, "_pypi_release_document") as pypi,
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.reason == update_mod.FALLBACK_UNRELEASED
    assert route.detail == f"main @ {commit[:12]} is tagged 9.9.9, not version 1.2.3"
    pypi.assert_not_called()


def test_classify_off_macos_falls_back_before_any_release_check(tmp_path: Path) -> None:
    """Presence is a macOS capability; the platform check is the DECISIVE one
    elsewhere, so neither git nor PyPI is consulted — and the recorded reason
    is the platform, not a missing release (which would be untrue)."""
    repo, commit = _release_repo(tmp_path)
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", False),
        patch.object(update_mod, "_release_versions_at") as tags,
        patch.object(update_mod, "_pypi_release_document") as pypi,
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.install_from_wheel is False
    assert route.reason == update_mod.FALLBACK_PLATFORM
    tags.assert_not_called()
    pypi.assert_not_called()


def test_classify_a_release_without_its_macos_wheel_falls_back(tmp_path: Path) -> None:
    """The v0.62.39 shape and every pre-keyagent release: a tag the repo knows,
    but PyPI serves no universal2 wheel for it. Installing anything here would
    be a presence-less build wearing the wheel's promise."""
    repo, commit = _release_repo(tmp_path)
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")
    document = _release_document("1.2.3", _wheel_entry("local_operator-1.2.3-py3-none-any.whl"))

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")),
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.reason == update_mod.FALLBACK_WHEEL
    assert route.version == "1.2.3"
    assert route.detail == (
        f"main @ {commit[:12]} (release 1.2.3) is release-tagged, but "
        "PyPI serves no macOS universal2 wheel for it"
    )


def test_classify_a_yanked_macos_wheel_falls_back(tmp_path: Path) -> None:
    """PyPI keeps serving a yanked release; yanking is how a broken one is
    retired. The promise this route makes is presence, so a yanked file is not
    evidence."""
    repo, commit = _release_repo(tmp_path)
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")
    document = _release_document(
        "1.2.3",
        _wheel_entry("local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl", yanked=True),
    )

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")),
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.reason == update_mod.FALLBACK_WHEEL
    assert route.detail == (
        f"main @ {commit[:12]} (release 1.2.3) is release-tagged, but "
        "its macOS universal2 wheel is yanked on PyPI"
    )


def test_classify_an_unreachable_pypi_falls_back_with_the_complaint(tmp_path: Path) -> None:
    """A check that cannot be MADE is a check that was not passed. The
    complaint the fetch returned is what the notice and the marker carry."""
    repo, commit = _release_repo(tmp_path)
    snapshot = _ref_snapshot(_snapshot_dir(tmp_path), commit=commit, version="1.2.3")

    with (
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "_pypi_release_document",
            return_value=(None, "PyPI could not be reached to check it"),
        ),
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route.reason == update_mod.FALLBACK_WHEEL
    assert route.detail == (
        f"main @ {commit[:12]} (release 1.2.3) is release-tagged, but "
        "PyPI could not be reached to check it"
    )


def test_classify_never_touches_a_directory_snapshot(tmp_path: Path) -> None:
    """A directory is installed AS IT STANDS — its working tree may differ from
    its HEAD — so even a HEAD that IS a release commit is not evidence about
    the bytes. No reason is recorded because nothing was declined: the shape
    was never a candidate."""
    repo, commit = _release_repo(tmp_path)
    snapshot = SnapshotSource(path=_snapshot_dir(tmp_path), commit=commit, version="1.2.3")

    with (
        patch.object(update_mod, "_release_versions_at") as tags,
        patch.object(update_mod, "_pypi_release_document") as pypi,
    ):
        route = update_mod.classify_snapshot_install(snapshot, repo=repo)

    assert route == update_mod.SnapshotRoute()
    tags.assert_not_called()
    pypi.assert_not_called()


class _StubResponse:
    """A minimal httpx.Response double: status, raise-for-status, payload."""

    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("GET", "https://pypi.org/"),
                response=httpx.Response(self.status_code),
            )

    def json(self) -> Any:
        return self._payload


class _StubClient:
    """A minimal httpx.Client double: one queued item per call — a response to
    return, or an exception to raise."""

    def __init__(self, *items: Any) -> None:
        self._queue = list(items)

    def get(self, url: str, timeout: Any = None) -> Any:
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_pypi_release_document_separates_missing_from_unreachable() -> None:
    """``why-not`` strings reach the fallback notice AND the marker, so "the
    release was never published" and "the check could not be made" must not
    collapse into one sentence."""
    document = _release_document("1.2.3")
    found, complaint = update_mod._pypi_release_document(
        "1.2.3", client=_StubClient(_StubResponse(200, document))
    )
    assert found == document
    assert complaint == ""

    missing, complaint = update_mod._pypi_release_document(
        "1.2.3", client=_StubClient(_StubResponse(404))
    )
    assert missing is None
    assert complaint == "PyPI does not serve it"

    dead, complaint = update_mod._pypi_release_document(
        "1.2.3", client=_StubClient(httpx.ConnectError("no route to host"))
    )
    assert dead is None
    assert complaint == "PyPI could not be reached to check it"


def test_pypi_release_document_refuses_a_document_that_is_not_this_release() -> None:
    """Belt and braces for the POSITIVE-confirmation rule: a 200 whose payload
    is some other release's document (a proxy, a mirror, a double) is not
    confirmation of THIS release, and must answer no."""
    wrong = _release_document("9.9.9")
    found, complaint = update_mod._pypi_release_document(
        "1.2.3", client=_StubClient(_StubResponse(200, wrong))
    )
    assert found is None
    assert complaint == "PyPI's answer did not match the release"


def test_macos_universal2_wheel_ignores_any_wheels_yanked_files_and_other_names() -> None:
    """The picker must find exactly the presence-bearing shape and nothing
    else: not the platform-independent wheel (no bundle), not a yanked file,
    not a differently-versioned wheel sharing the index entry."""
    universal2 = "local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl"
    document = _release_document(
        "1.2.3",
        _wheel_entry("local_operator-1.2.3-py3-none-any.whl"),
        _wheel_entry(universal2, yanked=True),
        _wheel_entry("local_operator-1.2.4-py3-none-macosx_11_0_universal2.whl"),
        {"filename": "local_operator-1.2.3.tar.gz", "packagetype": "sdist", "yanked": False},
    )
    assert update_mod._macos_universal2_wheel(document, "1.2.3") == ""

    document["urls"].append(_wheel_entry(universal2))
    assert update_mod._macos_universal2_wheel(document, "1.2.3") == universal2

    document["info"]["yanked"] = True
    assert update_mod._macos_universal2_wheel(document, "1.2.3") == ""


def test_route_lines_promise_presence_only_where_it_can_be_delivered() -> None:
    """One owner for both texts, and the review-round-1 rule (design D2/D4):
    a fallback NAMES the route and the reason and never a capability, while
    the wheel announcement — the one route where presence is certain — may say
    the key agent rides the wheel. The adversarial property is asserted, not
    assumed: no fallback line may read as presence being present, likely or
    restorable."""
    snapshot = SnapshotSource(
        path=Path("unused-snapshot"),
        commit="a" * 40,
        ref="v1.2.3",
        version="1.2.3",
        temporary=True,
    )
    wheel_route = update_mod.SnapshotRoute(
        install_from_wheel=True,
        version="1.2.3",
        artifact="local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl",
    )
    wheel_lines = update_mod.snapshot_route_lines(snapshot, wheel_route)
    assert wheel_lines[0] == (
        "lop-update: v1.2.3 matches published release 1.2.3; installing the "
        "published macOS wheel instead of building this tree"
    )
    assert wheel_lines[1] == (
        "lop-update: wheel: local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl "
        "— carries the macOS key agent (lop-keyagent.app)"
    )

    fallback = update_mod.SnapshotRoute(
        reason=update_mod.FALLBACK_UNRELEASED,
        detail="no release tag points at v1.2.3 @ aaaaaaaaaaaa",
    )
    fallback_lines = update_mod.snapshot_route_lines(snapshot, fallback)
    assert fallback_lines[0] == (
        "warning: building from source — no release tag points at v1.2.3 @ aaaaaaaaaaaa"
    )
    assert fallback_lines[1] == (
        "warning: this source build has no key agent of its own; a verified "
        "lop-keyagent.app is carried from an existing generation, or Secure "
        "Enclave hosts refuse the install if none is available"
    )

    platform = update_mod.SnapshotRoute(
        reason=update_mod.FALLBACK_PLATFORM, detail="this host is not macOS"
    )
    platform_lines = update_mod.snapshot_route_lines(snapshot, platform)
    assert platform_lines[0] == (
        "warning: building from source — this host is not macOS; the key agent "
        "(lop-keyagent.app) exists only on macOS"
    )
    assert platform_lines[1] == "warning: the macOS key agent is not available on this platform"
    assert "does not carry" not in platform_lines[1], "off macOS nothing is 'missing' to repair"

    # The adversarial check: nothing in a fallback may be readable as "presence
    # is fine here" or "presence will come back" — the only affirmative claim
    # lives on the wheel route, which this loop deliberately excludes.
    for lines in (fallback_lines, platform_lines):
        joined = " ".join(lines)
        assert "carries the macOS key agent" not in joined
        assert "will" not in joined and "restore" not in joined

    assert update_mod.snapshot_route_lines(snapshot, update_mod.SnapshotRoute()) == ()


def test_from_snapshot_released_ref_installs_the_wheel_and_skips_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The wheel route through the command, with the REAL classifier: the tag
    check runs against the repository the classifier resolves from cwd, the
    install takes the PyPI path (no source), no mobile-bundle work happens at
    all (the wheel ships the built bundle), the announcement is printed, and
    the temporary extract is still reclaimed."""
    repo, commit = _release_repo(tmp_path)
    previous = tmp_path / "generations" / "previous"
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    document = _release_document(
        "1.2.3", _wheel_entry("local_operator-1.2.3-py3-none-macosx_11_0_universal2.whl")
    )
    calls: list[tuple[Any, dict[str, Any]]] = []
    # R2-3: the previous build must be read BEFORE the install flips current.
    order: list[str] = []

    def install(source: Any, **kwargs: Any) -> None:
        order.append("install")
        calls.append((source, kwargs))

    def read_previous() -> Path:
        order.append("previous")
        return previous

    monkeypatch.chdir(repo)  # ``resolve_snapshot`` archived the ref out of here
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="1.2.3", ref="v1.2.3"),
        ),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")),
        patch.object(install_mod, "snapshot_bundle") as bundle,
        # The hook's ``before`` is captured from the pointer; pinned here so the
        # tail assertion below is deterministic rather than a fact about the
        # machine the suite runs on (S3b).
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="1.2.2")),
        # The pre-flip ``current`` the snapshot path reads for the prune (R2),
        # pinned like ``disk_build`` so the tail kwarg is the fixture's, not the
        # host's: this fixture's pointer names ``previous``.
        patch.object(update_mod, "previous_generation_for_reclaim", side_effect=read_previous),
        patch.object(update_mod, "install_into_generation", side_effect=install),
        patch.object(update_mod, "_generation_upgrade", return_value=0) as tail,
    ):
        assert update_mod._snapshot_command("v1.2.3") == 0

    assert order == ["previous", "install"], order

    # ``lop update --from-snapshot`` is a CLI entry, so the operator is at the
    # terminal and may answer the signing dialog (review round 1, R2).
    assert calls == [(None, {"version": "1.2.3", "note": "", "team_signing_prompt": True})]
    bundle.assert_not_called()
    assert not snapshot.exists(), "the wheel route must still reclaim the ref extract"
    out = capsys.readouterr().out
    assert "v1.2.3 matches published release 1.2.3" in out
    assert "installing the published macOS wheel" in out
    assert "carries the macOS key agent" in out
    assert "warning:" not in out, "the wheel route is progress, not a warning"
    tail.assert_called_once_with(
        0,
        services=True,
        install_version="1.2.3",
        target="1.2.3",
        roll=True,
        before_version="1.2.2",
        via="snapshot",
        promoted_generation=None,
        previous_generation=previous,
    )


def test_from_snapshot_unreleased_ref_falls_back_loudly_and_records_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The required loud fallback, with the REAL classifier: the reason is
    printed BEFORE any install work and the same token rides into the marker
    through ``note``."""
    repo, commit = _release_repo(tmp_path, tag=None)
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    calls: list[tuple[Any, dict[str, Any]]] = []

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="1.2.3"),
        ),
        patch.object(install_mod, "snapshot_bundle", return_value="built"),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: calls.append((path, kwargs)),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 0

    assert len(calls) == 1
    assert calls[0][0] == snapshot
    assert calls[0][1]["note"] == "unreleased-ref"
    assert not snapshot.exists(), "the fallback still reclaims the ref extract"
    captured = capsys.readouterr()
    assert (
        f"warning: building from source — no release tag points at main @ {commit[:12]}"
        in captured.err
    )
    assert (
        "warning: this source build has no key agent of its own; a verified "
        "lop-keyagent.app is carried from an existing generation" in captured.err
    )
    assert "building from source" not in captured.out, "the fallback is a warning, not progress"


def test_from_snapshot_refuses_a_strictly_older_release_before_the_classifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """THE INCIDENT, pinned at the command that caused it (2026-10-10).

    ``lop-update v0.68.23`` under a 0.68.24 install built generation
    ``20261010T153510Z-0.68.23``, flipped ``current`` onto it and moved the
    serve process and every daemon down — an innocent explicit-tag install
    reached the installer without ever comparing its version against the
    install the pointer named. This is the wheel route (the ref is exactly a
    published release), and the refusal must land before any install work: no
    route announcement, no PyPI consult, no installer call, extract reclaimed.
    """
    repo, commit = _release_repo(tmp_path, tag="v0.9.8", version="0.9.8")
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    document = _release_document(
        "0.9.8", _wheel_entry("local_operator-0.9.8-py3-none-macosx_11_0_universal2.whl")
    )
    calls: list[tuple[Any, dict[str, Any]]] = []

    def install(source: Any, **kwargs: Any) -> None:
        calls.append((source, kwargs))

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.8", ref="v0.9.8"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")) as pypi,
        patch.object(update_mod, "install_into_generation", side_effect=install),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("v0.9.8") == 1

    assert calls == [], "a refused downgrade must not reach the installer"
    assert not snapshot.exists(), "the refusal still reclaims the ref extract"
    captured = capsys.readouterr()
    assert (
        "matches published release" not in captured.out
    ), "the refusal lands before the route announcement"
    assert (
        "refusing to install an older build — 0.9.8 is older than this machine's "
        "current install (0.9.9); nothing was installed." in captured.err
    ), "the refusal names both versions and the state of the install"
    assert (
        "  To downgrade deliberately, re-run from the repository: "
        "`lop update --from-snapshot v0.9.8 --allow-downgrade`" in captured.err
    ), "the refusal names the explicit override, spelled as a runnable command"
    # The classifier is what pays this consult for a release-tagged ref, so the
    # pin is that the refusal lands BEFORE it — a gate moved after
    # ``classify_snapshot_install`` consults PyPI here and fails this line
    # (agent review round 1, F1).
    pypi.assert_not_called()


def test_from_snapshot_refuses_a_strictly_older_source_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other route: a plain older ref (no release tag) is refused too.

    The wheel route is the incident's shape; the source route is the same
    decision one ref over — a SHA, a branch tip, an unreleased tag. The tree's
    own ``pyproject.toml`` names the version there, and it must not be able to
    move the fleet down either. The refusal lands before the mobile-bundle
    build, the installer, and the fallback notice — so it is never buried
    under the notice that would otherwise announce a source build.
    """
    repo, commit = _release_repo(tmp_path, tag=None, version="0.9.8")
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    calls: list[tuple[Any, dict[str, Any]]] = []

    def install(source: Any, **kwargs: Any) -> None:
        calls.append((source, kwargs))

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.8"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(update_mod, "_release_versions_at") as tags,
        patch.object(update_mod, "_pypi_release_document") as pypi,
        patch.object(install_mod, "snapshot_bundle") as bundle,
        patch.object(update_mod, "install_into_generation", side_effect=install),
        patch.object(update_mod, "_generation_upgrade", return_value=0) as tail,
    ):
        assert update_mod._snapshot_command("main") == 1

    assert calls == [], "a refused downgrade must not reach the installer"
    bundle.assert_not_called()
    tail.assert_not_called()
    assert not snapshot.exists(), "the refusal still reclaims the ref extract"
    captured = capsys.readouterr()
    assert (
        "building from source" not in captured.out + captured.err
    ), "the refusal lands before the fallback notice"
    assert (
        "refusing to install an older build — 0.9.8 is older than this machine's "
        "current install (0.9.9); nothing was installed." in captured.err
    )
    assert (
        "`lop update --from-snapshot main --allow-downgrade`" in captured.err
    ), "the remedy names the ref the caller actually passed"
    # The ordering pin for THIS route: a gate moved after
    # ``classify_snapshot_install`` would run the classifier's first read, the
    # tags lookup; the PyPI mock is the same pin for the routes that consult
    # (an untagged ref never reaches that consult, so it cannot bite here —
    # agent review round 1, F1).
    tags.assert_not_called()
    pypi.assert_not_called()


def test_from_snapshot_allow_downgrade_installs_the_wheel_and_records_the_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The override path on the wheel route: it installs, loudly, and the marker
    note records the deliberate downgrade rather than the silent one."""
    repo, commit = _release_repo(tmp_path, tag="v0.9.8", version="0.9.8")
    previous = tmp_path / "generations" / "previous"
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    document = _release_document(
        "0.9.8", _wheel_entry("local_operator-0.9.8-py3-none-macosx_11_0_universal2.whl")
    )
    calls: list[tuple[Any, dict[str, Any]]] = []
    # R2-3: the previous build must be read BEFORE the install flips current.
    order: list[str] = []

    def install(source: Any, **kwargs: Any) -> None:
        order.append("install")
        calls.append((source, kwargs))

    def read_previous() -> Path:
        order.append("previous")
        return previous

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.8", ref="v0.9.8"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")),
        # The pre-flip ``current`` the snapshot path reads for the prune (R2),
        # pinned like ``disk_build`` so the tail kwarg is the fixture's, not the
        # host's: this fixture's pointer names ``previous``.
        patch.object(update_mod, "previous_generation_for_reclaim", side_effect=read_previous),
        patch.object(update_mod, "install_into_generation", side_effect=install),
        patch.object(update_mod, "_generation_upgrade", return_value=0) as tail,
    ):
        assert update_mod._snapshot_command("v0.9.8", allow_downgrade=True) == 0

    assert order == ["previous", "install"], order

    # ``lop update --from-snapshot`` is a CLI entry, so the operator is at the
    # terminal and may answer the signing dialog (review round 1, R2).
    assert calls == [
        (
            None,
            {"version": "0.9.8", "note": "downgrade-allowed", "team_signing_prompt": True},
        )
    ], "the override installs the older wheel and the marker note records it"
    tail.assert_called_once_with(
        0,
        services=True,
        install_version="0.9.8",
        target="0.9.8",
        roll=True,
        before_version="0.9.9",
        via="snapshot",
        promoted_generation=None,
        previous_generation=previous,
    )
    captured = capsys.readouterr()
    assert (
        "warning: downgrading on purpose — current install 0.9.9, snapshot 0.9.8; "
        "the install marker will record downgrade-allowed" in captured.err
    ), "the override warns loudly, naming both versions"
    assert "matches published release" in captured.out, "the install still runs its route"
    assert not snapshot.exists(), "the override path reclaims the extract like any install"


def test_from_snapshot_allow_downgrade_composes_the_note_with_the_fallback_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both facts ride the marker note: the fallback rationale, then the token."""
    repo, commit = _release_repo(tmp_path, tag=None, version="0.9.8")
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    calls: list[tuple[Any, dict[str, Any]]] = []

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.8"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(install_mod, "snapshot_bundle", return_value="built"),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: calls.append((path, kwargs)),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main", allow_downgrade=True) == 0

    assert len(calls) == 1
    assert (
        calls[0][1]["note"] == "unreleased-ref downgrade-allowed"
    ), "the fallback reason and the downgrade record share the annotation slot"
    assert "downgrading on purpose" in capsys.readouterr().err


def test_from_snapshot_equal_version_still_rebuilds_the_stale_main_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stale local ``main`` is the SAME version — the case the gate must NOT block.

    ``main``'s ``pyproject.toml`` names the last release until the next bump, so
    a stale checkout and a fresh one carry equal versions; rebuilding for a
    same-version snapshot is the documented reason ``lop-update`` may run
    against a not-yet-advanced ``main``, and the gate must preserve it —
    equality is not a downgrade.
    """
    repo, commit = _release_repo(tmp_path, tag=None, version="0.9.9")
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    calls: list[tuple[Any, dict[str, Any]]] = []

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.9"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(install_mod, "snapshot_bundle", return_value="built"),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: calls.append((path, kwargs)),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 0

    assert len(calls) == 1, "a same-version rebuild is a normal install"
    assert calls[0][1]["note"] == "unreleased-ref"
    captured = capsys.readouterr()
    assert "refusing" not in captured.err
    assert "downgrading on purpose" not in captured.err


def test_from_snapshot_newer_version_installs_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NEWER snapshot passes the gate and rides the wheel route unchanged."""
    repo, commit = _release_repo(tmp_path, tag="v0.9.10", version="0.9.10")
    snapshot = tmp_path / "extract"
    snapshot.mkdir()
    document = _release_document(
        "0.9.10", _wheel_entry("local_operator-0.9.10-py3-none-macosx_11_0_universal2.whl")
    )
    calls: list[tuple[Any, dict[str, Any]]] = []

    def install(source: Any, **kwargs: Any) -> None:
        calls.append((source, kwargs))

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.10", ref="v0.9.10"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(update_mod, "_pypi_release_document", return_value=(document, "")),
        patch.object(update_mod, "install_into_generation", side_effect=install),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("v0.9.10") == 0

    # CLI entry: the signing dialog may be answered (review round 1, R2).
    assert calls == [(None, {"version": "0.9.10", "note": "", "team_signing_prompt": True})]
    captured = capsys.readouterr()
    assert "refusing" not in captured.err
    assert "downgrading on purpose" not in captured.err


def test_from_snapshot_downgrade_gate_is_silent_without_two_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No positive evidence of an ordering, no refusal — the fail-open rule.

    (a) a target version this module cannot order (an ``rc`` spelling): the
    comparison is refused, not the install; (b) an install side it cannot read
    (no pointer, no distribution): same. Both proceed exactly as they did
    before the gate existed — a refusal that cannot be defended must not block
    an install the caller asked for, the same rule :func:`is_behind` follows.
    """
    repo, commit = _release_repo(tmp_path, tag=None, version="0.9.8rc1")
    snapshot = tmp_path / "extract-a"
    snapshot.mkdir()
    calls: list[tuple[Any, dict[str, Any]]] = []

    monkeypatch.chdir(repo)
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot, commit=commit, version="0.9.8rc1"),
        ),
        patch.object(update_mod, "disk_build", return_value=update_mod.BuildStamp(version="0.9.9")),
        patch.object(install_mod, "snapshot_bundle", return_value="built"),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: calls.append((path, kwargs)),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 0, "an unorderable target proceeds"
        assert len(calls) == 1
        assert "refusing" not in capsys.readouterr().err

    calls.clear()
    snapshot_b = tmp_path / "extract-b"
    snapshot_b.mkdir()
    with (
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_HOST_IS_MACOS", True),
        patch.object(
            update_mod,
            "resolve_snapshot",
            return_value=_ref_snapshot(snapshot_b, commit=commit, version="0.9.8"),
        ),
        patch.object(update_mod, "disk_build", return_value=None),
        patch.object(install_mod, "snapshot_bundle", return_value="built"),
        patch.object(
            update_mod,
            "install_into_generation",
            side_effect=lambda path, **kwargs: calls.append((path, kwargs)),
        ),
        patch.object(update_mod, "_generation_upgrade", return_value=0),
    ):
        assert update_mod._snapshot_command("main") == 0, "an unreadable install proceeds"
        assert len(calls) == 1
        assert "refusing" not in capsys.readouterr().err


def test_update_command_refuses_allow_downgrade_without_from_snapshot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The override answers nothing on the PyPI path, so it is refused there.

    ``check_latest``'s ``behind`` gate only ever installs NEWER versions, so
    ``--allow-downgrade`` alone is the same category error ``--check
    --from-snapshot`` is, and takes the same refusal shape — and it must not
    even consult the index on the way out.
    """
    with patch.object(update_mod, "check_latest") as latest:
        assert update_mod.update_command(allow_downgrade=True) == 1
    latest.assert_not_called()
    assert "--allow-downgrade applies to --from-snapshot" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# S3b: the update exits drive the mesh-roll hook
# ---------------------------------------------------------------------------


def _seed_mesh(root: Path, members: list[tuple[str, mesh_types.MemberKind]] | None = None) -> None:
    """One network record on disk, the shape the trigger's walk reads."""
    from local_operator.network import store

    record = mesh_types.NetworkRecord(
        network_id="n_updtest00000000000000000000001",
        name="home-net",
        self_device_id="d_origin",
        members=[
            mesh_types.MemberRecord(device_id="d_origin", name="origin"),
            *[
                mesh_types.MemberRecord(device_id=device, name=device, kind=kind)
                for device, kind in (members or [("d_a", "device")])
            ],
        ],
    )
    store.save(record, root)


def _audit_rows(root: Path, event: str) -> list[dict[str, Any]]:
    audit = root / "network" / "audit.jsonl"
    if not audit.exists():
        return []
    lines = [json.loads(line) for line in audit.read_text().splitlines() if line.strip()]
    return [row for row in lines if row.get("event") == event]


def _upgrade_patches() -> Any:
    """The seams every cell here drives the PyPI exit through.

    ``_services_stage`` returns ``None``, which ``_run_services_tail``
    documents as a tolerated stand-in — the daemon half is not what these cells
    are about, and it keeps the run bounded.
    """
    return (
        patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.28.0", True)),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "perform_upgrade", return_value="0.28.0"),
        patch.object(update_mod, "_services_stage", return_value=None),
    )


def test_a_successful_update_queues_the_mesh_roll_before_the_report_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    _seed_mesh(root, [("d_a", "device"), ("d_b", "device")])
    with ExitStack() as stack:
        for patcher in _upgrade_patches():
            stack.enter_context(patcher)
        assert update_command(check=False) == 0
    out = capsys.readouterr().out.strip().splitlines()
    # The summary precedes the frozen report line (note §3), and names the set.
    assert "queued: d_a, d_b" in out[-2], out
    report = json.loads(out[-1])["update_report"]
    assert report["install_version"] == "0.28.0"

    from local_operator.network import rollouts

    record = rollouts.latest_active(root=root)
    assert record is not None, "the exit opened no record"
    assert record["target"]["version"] == "0.28.0"
    assert record["authority"]["via"] == "update"
    rows = _audit_rows(root, "update_rollout_started")
    assert len(rows) == 1 and rows[0]["network_id"] == record["network"], rows


def test_no_roll_queues_nothing_and_records_the_suppression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    _seed_mesh(root)
    with ExitStack() as stack:
        for patcher in _upgrade_patches():
            stack.enter_context(patcher)
        assert update_command(check=False, roll=False) == 0

    from local_operator.network import rollouts

    assert rollouts.latest_active(root=root) is None
    rows = _audit_rows(root, "update_rollout_suppressed")
    assert len(rows) == 1, rows
    assert rows[0]["detail"] == {"via": "update", "policy": "auto", "flag": "--no-roll"}, rows[0]


def test_a_failing_roll_hook_is_one_sentence_and_the_exit_code_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    _seed_mesh(root)

    from local_operator.network import rollouts

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(rollouts, "open_record", _boom)
    with ExitStack() as stack:
        for patcher in _upgrade_patches():
            stack.enter_context(patcher)
        assert update_command(check=False) == 0
    captured = capsys.readouterr()
    assert (
        "updated, but the mesh roll could not be queued: boom — "
        "run `lop network update` to roll by hand" in captured.err
    ), captured.err
    # The machine report line is still the last stdout line: a failed queue
    # never un-says the install.
    assert json.loads(captured.out.strip().splitlines()[-1])["update_report"]


def test_the_nothing_to_install_exit_queues_no_roll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    _seed_mesh(root)
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(update_mod, "check_latest", return_value=_check("0.27.0", "0.27.0", False))
        )
        stack.enter_context(patch.object(update_mod, "_services_stage", return_value=None))
        mocked = stack.enter_context(patch("local_operator.network.rollouts.open_after_update"))
        assert update_command(check=False) == 0
    mocked.assert_not_called()
    from local_operator.network import rollouts

    assert rollouts.latest_active(root=root) is None


def test_perform_upgrade_runs_the_shared_post_promotion_reclaim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PyPI tail hands the promoted build to the ONE reclaim step (2026-11-16).

    Automatic collection replaced the frozen tail after a fleet node reached 113
    generations; it must go through ``reclaim_after_promotion`` (the guarded
    ``lop install prune`` policy) with the caller's ``on_prune`` reporter, and
    never call ``prune_generations`` directly from this tail.
    """
    # (promoted, previous, on_prune): the stub records all three reclaim inputs.
    reclaims: list[tuple[Path | None, Path | None, Any]] = []
    direct: list[dict[str, Any]] = []
    notices: list[Any] = []
    generation = tmp_path / "owned-generation"
    generation.mkdir()
    # Match the real positional-source call, while observing the tail's intent;
    # this is not installer/publication/signature proof.
    installs: list[tuple[str | Path | None, dict[str, Any]]] = []
    # R2-3: the previous build must be read BEFORE the install flips current.
    order: list[str] = []

    def install(source: str | Path | None, **kwargs: Any) -> Path:
        order.append("install")
        installs.append((source, kwargs))
        return generation

    before = tmp_path / "before-generation"

    def read_previous() -> Path:
        order.append("previous")
        return before

    monkeypatch.setattr(update_mod, "previous_generation_for_reclaim", read_previous)
    monkeypatch.setattr(update_mod, "install_into_generation", install)
    monkeypatch.setattr(
        update_mod,
        "reclaim_after_promotion",
        lambda promoted, *, previous=None, on_prune=None: reclaims.append(
            (promoted, previous, on_prune)
        ),
    )
    monkeypatch.setattr(update_mod, "prune_generations", lambda **kwargs: direct.append(kwargs))
    assert (
        update_mod.perform_upgrade(
            target="0.70.19", kind=update_mod.InstallKind.UV_TOOL, on_prune=notices.append
        )
        == "0.70.19"
    )
    # perform_upgrade defaults to no signing dialog: it also runs unattended
    # (auto-update), where nobody can answer one (review round 1, R2).
    assert installs == [
        (
            None,
            {
                "version": "0.70.19",
                "commit": "",
                "ref": "",
                "target_mode": "latest",
                "team_signing_prompt": False,
            },
        )
    ]
    # R2: the pointer's target read BEFORE the install travels as ``previous``.
    assert reclaims == [(generation, before, notices.append)]
    assert order == ["previous", "install"], order
    assert direct == []


def test_the_generation_tail_orders_the_hook_between_services_and_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[Any] = []
    monkeypatch.setattr(update_mod, "_print_current_generation", lambda: None)
    # No ``promoted_generation`` means this run promoted nothing, so the shared
    # reclaim must not prune. Recording calls (rather than raising in a
    # best-effort prune) detects even a swallowed attempt.
    collections: list[dict[str, Any]] = []
    monkeypatch.setattr(
        update_mod, "prune_generations", lambda **kwargs: collections.append(kwargs)
    )
    monkeypatch.setattr(update_mod, "prune_notice_lines", lambda plan: ())
    monkeypatch.setattr(update_mod, "referenced_install_roots", lambda: [])
    monkeypatch.setattr(
        update_mod,
        "_run_services_tail",
        lambda services: order.append("services") or update_mod.StageReport(),
    )
    monkeypatch.setattr(
        update_mod, "_roll_after_update", lambda **kwargs: order.append(("roll", kwargs))
    )
    monkeypatch.setattr(update_mod, "_emit_update_report", lambda **kwargs: order.append("report"))
    assert (
        update_mod._generation_upgrade(
            0,
            install_version="0.28.0",
            target="0.28.0",
            roll=False,
            before_version="0.27.0",
            via="snapshot",
        )
        == 0
    )
    assert not collections
    assert [item if isinstance(item, str) else item[0] for item in order] == [
        "services",
        "roll",
        "report",
    ], order
    assert order[1][1] == {
        "before": "0.27.0",
        "after": "0.28.0",
        "via": "snapshot",
        "roll": False,
    }, order


def test_the_snapshot_tail_reclaims_the_promoted_build_before_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lop-update`` lands on this tail; it must prune like the PyPI path (2026-11-16).

    The reclaim gets THIS run's promoted generation and the CLI printer, and runs
    right after the ``current`` line — before services, the roll and the report —
    so the removals print where the PyPI path prints them (design review D4).
    """
    order: list[Any] = []
    promoted = tmp_path / "promoted"
    previous = tmp_path / "previous"
    monkeypatch.setattr(update_mod, "_print_current_generation", lambda: order.append("current"))
    monkeypatch.setattr(
        update_mod,
        "reclaim_after_promotion",
        lambda generation, *, previous=None, on_prune=None: order.append(
            ("reclaim", generation, previous, on_prune)
        ),
    )
    monkeypatch.setattr(
        update_mod,
        "_run_services_tail",
        lambda services: order.append("services") or update_mod.StageReport(),
    )
    monkeypatch.setattr(update_mod, "_roll_after_update", lambda **kwargs: order.append("roll"))
    monkeypatch.setattr(update_mod, "_emit_update_report", lambda **kwargs: order.append("report"))
    assert (
        update_mod._generation_upgrade(
            0,
            install_version="0.28.0",
            target="0.28.0",
            roll=False,
            before_version="0.27.0",
            via="snapshot",
            promoted_generation=promoted,
            previous_generation=previous,
        )
        == 0
    )
    assert order == [
        "current",
        "services",
        ("reclaim", promoted, previous, update_mod._print_prune_notice),
        "roll",
        "report",
    ], order


def test_main_dispatches_the_no_roll_flag_and_the_default_rolls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.cli import main

    for argv, expected in ((["lop", "update"], True), (["lop", "update", "--no-roll"], False)):
        monkeypatch.setattr("sys.argv", argv)
        with patch("local_operator.update.update_command", return_value=0) as cmd:
            assert main() == 0
            assert cmd.call_args.kwargs["roll"] is expected, (argv, cmd.call_args)


def test_a_generation_install_refreshes_the_supervised_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The generation path no longer short-circuits the supervised repairs.

    A generation install USED to return every unit `pending` here. It now runs the
    same stage body the mutable path runs, because a supervisor bounce does not
    kill session runtimes (they are separate child processes).
    """
    ran: list[str] = []
    restored = update_mod.DaemonRefresh(
        "service daemons", statuses=(update_mod.DaemonStatus("network relay", "refreshed"),)
    )
    monkeypatch.setattr(update_mod, "_is_generation_install", lambda _root=None: True)
    monkeypatch.setattr(
        update_mod,
        "refresh_service_daemons_after_upgrade",
        lambda **k: ran.append("services") or restored,
    )
    monkeypatch.setattr(
        update_mod, "refresh_mobile_after_upgrade", lambda **k: ran.append("mobile") or None
    )
    monkeypatch.setattr(
        update_mod,
        "_mobile_daemon_refresh",
        lambda _result: update_mod.DaemonRefresh(
            "mobile", statuses=(update_mod.DaemonStatus("mobile", "refreshed"),)
        ),
    )

    out = update_mod.refresh_daemons_after_upgrade()
    assert "services" in ran, "the supervised services unit did not run on a generation install"
    statuses = {status.status for refresh in out for status in getattr(refresh, "statuses", ())}
    assert "pending" not in statuses, "a generation install still reported a unit pending"
    assert statuses == {"refreshed", "refreshed"} or statuses == {"refreshed"}


def test_a_session_runtime_is_spawned_detached() -> None:
    """Provenance anchor: a session runtime is spawned DETACHED — the real fact.

    Survival across a supervisor bounce rests on the CHILD's own detachment, NOT
    on launchd abandoning descendants (round-4 corrected exactly that claim: the
    generated plists carry no ``AbandonProcessGroup``, so launchd's default would
    reap a same-group descendant). This asserts the detachment itself — a phone
    session's spawn calls ``spawn_disclaimed`` (own session plus the macOS
    responsibility disclaim), whose fallback is ``detached_popen_kwargs()``, whose
    POSIX arm is ``start_new_session=True`` (``setsid``) — so a future edit that drops the
    detachment is caught here rather than silently making the continuity claim
    false. The behaviour it implies is exercised by the synthetic group-signal
    controls below; this cell is the SOURCE fact, not a bounce.
    """
    import inspect

    from local_operator import macos_disclaim, procstate
    from local_operator.mobile import daemon as daemon_mod

    spawn = inspect.getsource(daemon_mod.MobileDaemon._spawn_session)
    assert (
        "_spawn_watched_runtime," in spawn
    ), "the session spawn stopped detaching; the continuity claim is now false"
    assert "spawn_disclaimed(argv" in inspect.getsource(daemon_mod._spawn_watched_runtime)
    assert "detached_popen_kwargs()" in inspect.getsource(macos_disclaim._fallback_popen)
    assert procstate.detached_popen_kwargs() == {"start_new_session": True}


@pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
def test_a_detached_child_survives_a_supervisor_bounce(tmp_path: Path) -> None:
    """A DETACHED child (``setsid``) outlives a supervisor bounce.

    WHAT THIS IS: a SYNTHETIC process-group proof. It models the killing
    semantics the real bounce uses — ``bootout``+``bootstrap``
    (``launchd.reload_job``) and ``kickstart -k`` (``restart_if_build_moved``) —
    by signal-killing the supervisor's WHOLE PROCESS GROUP (``killpg`` on the
    supervisor's pgid), which is the shape that reaches an undetached child. It
    is NOT an actual launchd bounce and does not exercise ``launchctl``; that is
    stated plainly rather than implied, and real launchd coverage is a QA item.

    WHAT IT PROVES: with the group signalled, the child that called ``os.setsid()``
    (its own session — the shape ``process._install_sighup_ignore`` gives a session
    runtime) keeps working. Liveness is proven by WORK, not ``kill(pid, 0)`` (a
    zombie still answers that): the heartbeat file must keep GROWING. The paired
    :func:`test_a_nondetached_child_dies_with_the_supervisor_group` is the negative
    control that makes this discriminating — without it, this would pass with or
    without ``setsid``.
    """
    beat = tmp_path / "beat.txt"
    running = tmp_path / "running"
    child_pid_file = tmp_path / "child.pid"
    unit_main = tmp_path / "unit_main.py"
    unit_main.write_text(
        "import os, signal, sys, time\n"
        "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
        "beat, running, pidfile = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.setsid()\n"
        "    signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
        "    open(pidfile, 'w').write(str(os.getpid()))\n"
        "    while True:\n"
        "        with open(beat, 'a') as handle:\n"
        "            handle.write('x')\n"
        "        time.sleep(0.1)\n"
        "open(running, 'w').write('1'); time.sleep(30)\n",
        encoding="utf-8",
    )
    unit = subprocess.Popen(
        [sys.executable, str(unit_main), str(beat), str(running), str(child_pid_file)],
        start_new_session=True,
    )
    try:
        for _ in range(200):
            if running.exists() and beat.exists() and child_pid_file.exists():
                break
            time.sleep(0.05)
        _bounce_group(unit)
        grown_at = beat.stat().st_size
        time.sleep(0.5)
        assert (
            beat.stat().st_size > grown_at
        ), "the detached child stopped writing after the supervisor bounce"
    finally:
        # REAP THE DETACHED CHILD TOO: it survived the bounce on purpose, so
        # nothing else will end it. Its own pid is the only handle — it is in its
        # own session, so the supervisor's group never covered it.
        with contextlib.suppress(Exception):
            os.kill(int(child_pid_file.read_text()), signal.SIGKILL)
        with contextlib.suppress(Exception):
            unit.kill()


@pytest.mark.skipif(os.name != "posix", reason="process-group semantics are POSIX")
def test_a_nondetached_child_dies_with_the_supervisor_group(tmp_path: Path) -> None:
    """NEGATIVE CONTROL (synthetic): an UNDETACHED child does NOT survive.

    Same shape as its sibling EXCEPT the child never calls ``os.setsid()``, so it
    stays in the supervisor's process group. When that group is signal-killed (the
    ``killpg`` shape of a real bounce), a child that did not detach is reaped —
    which is exactly why survival rests on the child's OWN ``setsid`` and not on
    any launchd courtesy. This is what makes the sibling test discriminating.
    """
    beat = tmp_path / "beat.txt"
    running = tmp_path / "running"
    child_pid_file = tmp_path / "child.pid"
    unit_main = tmp_path / "unit_main.py"
    unit_main.write_text(
        "import os, signal, sys, time\n"
        "beat, running, pidfile = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    open(pidfile, 'w').write(str(os.getpid()))\n"
        "    while True:\n"
        "        with open(beat, 'a') as handle:\n"
        "            handle.write('x')\n"
        "        time.sleep(0.1)\n"
        "open(running, 'w').write('1'); time.sleep(30)\n",
        encoding="utf-8",
    )
    unit = subprocess.Popen(
        [sys.executable, str(unit_main), str(beat), str(running), str(child_pid_file)],
        start_new_session=True,
    )
    try:
        for _ in range(200):
            if running.exists() and beat.exists() and child_pid_file.exists():
                break
            time.sleep(0.05)
        _bounce_group(unit)
        grown_at = beat.stat().st_size
        time.sleep(0.5)
        assert beat.stat().st_size == grown_at, (
            "the undetached child kept writing after a group kill — the control is not "
            "discriminating, so the sibling test proves nothing"
        )
    finally:
        with contextlib.suppress(Exception):
            os.kill(int(child_pid_file.read_text()), signal.SIGKILL)
        with contextlib.suppress(Exception):
            unit.kill()


def _bounce_group(unit: subprocess.Popen[bytes]) -> None:
    """Signal-kill the supervisor's WHOLE PROCESS GROUP, as a real bounce does.

    ``unit`` is spawned ``start_new_session=True``, so its pgid IS its pid; this
    reaches an undetached descendant (the detached one has left the group).
    """
    with contextlib.suppress(ProcessLookupError):
        os.killpg(os.getpgid(unit.pid), signal.SIGTERM)
    with contextlib.suppress(Exception):
        unit.wait(timeout=10)


# -- disk_build on an install that upgrades IN PLACE ---------------------------------


class TestDiskBuildInPlace:
    """No pointer means the tree this process imports from IS the tree a fresh ``lop`` loads.

    ``disk_build`` answered ``None`` there, so the build watch could never see a pipx
    upgrade and idle runtimes on the old build were never retired (six runtimes sat on
    0.123.13 over a 0.127.14 tree). The reader is real in every cell below; only the
    tree it reads is synthetic.
    """

    def test_a_pipx_tree_without_a_pointer_answers_with_its_own_dist_info(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "pipx" / "venvs" / "local-operator", "0.127.14")
        run_as_pipx(monkeypatch, tmp_path, tree)
        assert not update_mod.pointer_path().is_symlink()
        assert update_mod.disk_build() == update_mod.BuildStamp(version="0.127.14", source_ref="")

    def test_the_marker_in_that_tree_supplies_the_ref(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.127.14")
        (tree / ".lop-source").write_text("c" * 40 + " main\n", encoding="utf-8")
        run_as_pipx(monkeypatch, tmp_path, tree)
        assert update_mod.disk_build() == update_mod.BuildStamp(
            version="0.127.14", source_ref="c" * 40
        )

    def test_the_read_is_fresh_after_an_in_place_rewrite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The runtime's own metadata is cached at import; the disk read must not be."""
        from tests.unit.pipx_disk import make_pipx_tree, rewrite_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.123.13")
        run_as_pipx(monkeypatch, tmp_path, tree)
        assert update_mod.disk_build() == update_mod.BuildStamp(version="0.123.13")
        rewrite_pipx_tree(tree, "0.127.14")
        assert update_mod.disk_build() == update_mod.BuildStamp(version="0.127.14")

    @pytest.mark.parametrize("kind", [InstallKind.PIP, InstallKind.UV_TOOL])
    def test_pip_and_a_non_generation_uv_tool_read_the_same_way(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: InstallKind
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.127.14")
        run_as_pipx(monkeypatch, tmp_path, tree)
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: kind)
        assert update_mod.disk_build() == update_mod.BuildStamp(version="0.127.14")

    @pytest.mark.parametrize("kind", [InstallKind.EDITABLE, InstallKind.UNKNOWN])
    def test_an_editable_or_unknown_install_still_has_no_disk_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: InstallKind
    ) -> None:
        """Negative control: a worktree's tree is its own, and must never read as a move."""
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.127.14")
        run_as_pipx(monkeypatch, tmp_path, tree)
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: kind)
        assert update_mod.disk_build() is None

    def test_a_missing_dist_info_is_no_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.127.14")
        for child in next(tree.glob("lib/*/site-packages/*.dist-info")).iterdir():
            child.unlink()
        next(tree.glob("lib/*/site-packages/*.dist-info")).rmdir()
        run_as_pipx(monkeypatch, tmp_path, tree)
        assert update_mod.disk_build() is None

    def test_an_unreadable_dist_info_is_no_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dist-info that names no distribution is mid-rewrite, not a build."""
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.127.14")
        dist = next(tree.glob("lib/*/site-packages/*.dist-info"))
        (dist / "METADATA").write_bytes(b"\xff\xfe not metadata")
        run_as_pipx(monkeypatch, tmp_path, tree)
        assert update_mod.disk_build() is None

    def test_a_pointer_wins_over_sys_prefix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Negative control: with a pointer the generation answers, never the running tree."""
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.123.13")
        run_as_pipx(monkeypatch, tmp_path, tree)
        generation = _fake_generation(update_mod.stable_root(), version="0.127.14")
        update_mod.pointer_path().symlink_to(generation)
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.UV_TOOL)
        assert update_mod.disk_build() == update_mod.BuildStamp(version="0.127.14")

    def test_a_pointer_that_does_not_resolve_stays_no_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A generation layout whose target is gone must not fall back to the running tree."""
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.123.13")
        run_as_pipx(monkeypatch, tmp_path, tree)
        update_mod.pointer_path().parent.mkdir(parents=True, exist_ok=True)
        update_mod.pointer_path().symlink_to(tmp_path / "pruned-away")
        monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.UV_TOOL)
        assert update_mod.disk_build() is None

    def test_the_explicit_root_seam_is_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.unit.pipx_disk import make_pipx_tree, run_as_pipx

        tree = make_pipx_tree(tmp_path / "venv", "0.123.13")
        run_as_pipx(monkeypatch, tmp_path, tree)
        other = make_pipx_tree(tmp_path / "other", "0.99.0")
        assert update_mod.disk_build(other) == update_mod.BuildStamp(version="0.99.0")


class TestWindowsRollbackCommand:
    """`lop install rollback` on a Windows uv-tool install restores the replaced tree."""

    def _wire(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        restore: Any,
        *,
        windows: bool = True,
    ) -> list[Any]:
        from local_operator import windows_install

        calls: list[Any] = []

        def fake_restore(root: Path, *, stable_root: Path) -> Any:
            calls.append(("restore", root, stable_root))
            return restore(root, stable_root)

        monkeypatch.setattr(windows_install, "restore_previous", fake_restore)
        monkeypatch.setattr(update_mod, "install_kind", lambda *a, **k: InstallKind.UV_TOOL)
        monkeypatch.setattr(update_mod.procstate, "is_windows", lambda: windows)
        monkeypatch.setattr(update_mod, "_STABLE_ROOT", str(tmp_path / "stable"))
        monkeypatch.setattr(update_mod, "_admit_install", lambda: None)
        monkeypatch.setattr(update_mod, "installed_version", lambda: "0.132.10")
        monkeypatch.setattr(sys, "prefix", str(tmp_path / "tools/local-operator"))
        return calls

    def test_rolls_back_the_previous_tree_under_the_install_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from local_operator import install_transaction

        real = install_transaction.transaction
        depth = {"locks": 0}
        events: list[Any] = []

        @contextmanager
        def tracking(root: Path, *, operation: str, timeout: float = 10.0):
            depth["locks"] += 1
            events.append(("enter", Path(root), operation))
            try:
                with real(root, operation=operation, timeout=timeout):
                    yield
            finally:
                events.append(("exit", operation))
                depth["locks"] -= 1

        def restore(root: Path, stable_root: Path) -> str:
            assert depth["locks"] == 1, "restore_previous must run inside the install lock"
            events.append(("restore", root, stable_root))
            return "0.132.9"

        monkeypatch.setattr(install_transaction, "transaction", tracking)
        calls = self._wire(monkeypatch, tmp_path, restore)

        assert update_mod.install_rollback_command(generation=None, services=False) == 0
        out = capsys.readouterr().out
        fields = dict(line.split(":", 1) for line in out.splitlines() if ":" in line)
        assert fields["status"].strip() == "rolled back"
        assert fields["previous"].strip() == "0.132.10"
        assert fields["restored"].strip() == "0.132.9"
        root = tmp_path / "tools/local-operator"
        stable = tmp_path / "stable"
        assert calls == [("restore", root, stable)]
        assert events == [
            ("enter", stable, "rollback install"),
            ("restore", root, stable),
            ("exit", "rollback install"),
        ]

    def test_no_previous_version_is_reported_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._wire(monkeypatch, tmp_path, lambda root, stable: None)
        assert update_mod.install_rollback_command(generation=None, services=False) == 1
        captured = capsys.readouterr()
        assert "no previous version" in captured.err
        assert "rolled back" not in captured.out

    def test_a_damaged_record_is_reported_on_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from local_operator import install_transaction

        def restore(root: Path, stable: Path) -> str:
            raise install_transaction.InstallTransactionError("the update record is damaged")

        self._wire(monkeypatch, tmp_path, restore)
        assert update_mod.install_rollback_command(generation=None, services=False) == 1
        captured = capsys.readouterr()
        assert "the update record is damaged" in captured.err
        assert captured.out == ""

    def test_a_generation_name_is_refused_on_windows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        calls = self._wire(monkeypatch, tmp_path, lambda root, stable: "unreachable")
        assert update_mod.install_rollback_command(generation="old-generation", services=False) == 1
        assert calls == []
        assert "generation" in capsys.readouterr().err

    def test_the_services_tail_runs_after_a_rollback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tails: list[dict[str, Any]] = []
        monkeypatch.setattr(update_mod, "_run_services_tail", lambda **kw: tails.append(kw))
        self._wire(monkeypatch, tmp_path, lambda root, stable: "0.132.9")
        assert update_mod.install_rollback_command(generation=None, services=True) == 0
        assert tails == [{"services": True}]

    def test_posix_keeps_the_generation_layout_refusal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        calls = self._wire(monkeypatch, tmp_path, lambda root, stable: "unreachable", windows=False)
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: False)
        assert update_mod.install_rollback_command(generation=None, services=False) == 1
        assert calls == []
        assert "generation layout" in capsys.readouterr().err
