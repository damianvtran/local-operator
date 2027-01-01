"""``desktop_team_bridge`` never executes a module import on the event loop.

WHY (live receipt 2027-01-01, serve 0.136.27, 02:39-02:47 EST). A serve move
under host load 66-159 logged 21.6 / 25.1 / 11.1 / 75.9 s event-loop stalls
(152.8 s episode) and ``/health`` timed out. The loop stack was
``routes/desktop_team_bridge.py list_holds`` -> a function-level import of
``server/utils/desktop_team_bridge_holds.py`` -> ``team_bridge/hold_release.py``
-> ``team_bridge/model_boundary.py``: the first request after the move paid a
whole lazy import graph ON the loop.

The route module is included through ``include_lazy_router``: its body runs on
the off-loop, chunked, paint-gated hydration pass. It therefore pre-imports the
MODULES its handlers name-import inside the request, so each handler-time
``from ... import ...`` is a resident ``sys.modules`` hit (the attribute is
still resolved at call time, keeping monkeypatched module attributes visible).
The three cells here pin the contract: the boot graph stays light, the route
module import leaves no handler dependency cold, and the ``list_holds`` route
handler executes zero module loads.
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import importlib._bootstrap as import_bootstrap
import importlib.util
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[3]
_ROUTE_SOURCE = _REPO / "local_operator/server/routes/desktop_team_bridge.py"
_HOLDS_SOURCE = _REPO / "local_operator/server/utils/desktop_team_bridge_holds.py"


def _nested_import_candidates(path: Path) -> set[str]:
    """Every module a function-level ``import``/``from ... import`` in ``path`` names.

    Includes ``module.alias`` for ``from package import submodule`` spellings so
    a submodule imported inside a handler (``team_bridge.approvals``) is checked
    too. Imports at module scope (and the ``if TYPE_CHECKING`` block, which is
    not inside a function) are ignored: those are the eager imports themselves.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()

    def walk(node: ast.AST, inside_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            nested = inside_function or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            if nested and isinstance(child, ast.ImportFrom) and child.module:
                found.add(child.module)
                for alias in child.names:
                    found.add(f"{child.module}.{alias.name}")
            elif nested and isinstance(child, ast.Import):
                for alias in child.names:
                    found.add(alias.name)
            walk(child, nested)

    walk(tree, False)
    return found


def _resolvable_modules(candidates: set[str]) -> list[str]:
    """Keep the candidates that name a real importable module (drop attributes)."""
    modules: list[str] = []
    for name in sorted(candidates):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            continue
        if spec is not None:
            modules.append(name)
    return modules


def test_server_app_import_keeps_the_route_module_and_httpx_off_the_boot_graph() -> None:
    """The lazy route include still holds: ``import server.app`` imports neither."""
    code = (
        "import sys; "
        "import local_operator.server.app; "
        "assert 'httpx' not in sys.modules, 'httpx is back on the boot graph'; "
        "assert 'local_operator.team_bridge.client' not in sys.modules, "
        "'team_bridge.client is back on the boot graph'; "
        "assert 'local_operator.server.routes.desktop_team_bridge' not in sys.modules, "
        "'the route module is back on the boot graph'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_importing_the_route_module_leaves_no_handler_import_cold() -> None:
    """Every module a route/holds handler imports by name is resident after import.

    A fresh interpreter imports ONLY the route module; a module the handlers
    still name-import at call time would then be loaded on the event loop by
    the first request (the stall this test exists for).
    """
    candidates = _nested_import_candidates(_ROUTE_SOURCE) | _nested_import_candidates(
        _HOLDS_SOURCE
    )
    modules = _resolvable_modules(candidates)
    # Guard the guard: the AST walk must have found the known heavy modules.
    for expected in (
        "local_operator.server.utils.desktop_team_bridge_holds",
        "local_operator.team_bridge.model_boundary",
        "local_operator.team_bridge.client",
    ):
        assert expected in modules, f"AST walk lost {expected}"
    code = (
        "import json, sys; "
        "import local_operator.server.routes.desktop_team_bridge; "
        f"names = {json.dumps(modules)}; "
        "print(json.dumps([n for n in names if n not in sys.modules]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    missing = json.loads(result.stdout.strip().splitlines()[-1])
    assert missing == [], (
        "handler-level imports cold after importing routes.desktop_team_bridge "
        f"(pre-import them at that module's scope): {missing}"
    )
    # The stall chain's middle link is a module-scope import of ``holds``: it
    # must land with the route module import too.
    chain = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "import local_operator.server.routes.desktop_team_bridge; "
            "assert 'local_operator.team_bridge.hold_release' in sys.modules, "
            "'hold_release cold after importing the route module'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chain.returncode == 0, chain.stderr


def test_list_holds_route_handler_executes_no_module_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calling ``list_holds`` loads no module on the calling (event-loop) thread."""
    from local_operator.server.routes import desktop_team_bridge as routes
    from local_operator.server.utils import desktop_team_bridge_holds as holds
    from local_operator.team_bridge import read_context

    loads: list[tuple[str, str]] = []
    real_load_unlocked = getattr(import_bootstrap, "_load_unlocked")

    def recording_load_unlocked(spec: Any, *args: Any, **kwargs: Any) -> Any:
        loads.append((spec.name, threading.current_thread().name))
        return real_load_unlocked(spec, *args, **kwargs)

    # Negative control: a genuinely cold import IS recorded (the hook can fail).
    probe = "lop_cold_import_probe_for_holds_routes"
    (tmp_path / f"{probe}.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(import_bootstrap, "_load_unlocked", recording_load_unlocked, raising=False)
    importlib.import_module(probe)
    assert [name for name, _ in loads] == [probe], loads
    loads.clear()

    owner = SimpleNamespace(account_id="acc_recv", endpoint_id="ep_1", tenant_id="ten_1")

    async def fake_resolve_read_context(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(owner=owner)

    async def fake_recheck_read_owner(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(read_context, "resolve_read_context", fake_resolve_read_context)
    monkeypatch.setattr(read_context, "recheck_read_owner", fake_recheck_read_owner)
    monkeypatch.setattr(read_context, "wire_for", lambda _config_dir: None)
    monkeypatch.setattr(
        holds, "list_holds", lambda _config_dir, _owner: {"items": [], "count": 0}
    )

    request: Any = SimpleNamespace(query_params={"expected_account_id": "acc_recv"})
    response: Any = SimpleNamespace(headers={})
    config_manager: Any = SimpleNamespace(config_dir=tmp_path)

    result = asyncio.run(
        routes.list_holds(
            request, response, expected_account_id="acc_recv", config_manager=config_manager
        )
    )

    assert result.result == {"items": [], "count": 0}
    assert response.headers["Cache-Control"] == routes.OWNER_AUDIT_CACHE_CONTROL
    assert loads == [], (
        "the list_holds handler executed a module import on the loop: "
        f"{loads}"
    )
