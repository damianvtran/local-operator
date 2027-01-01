"""Import-graph guards for the startup path.

Startup cost is invisible in review: adding one module-level ``import`` to a
module the CLI already touches costs every invocation — ``--version``, shell
completion, every scheduler tick — and nothing fails. These tests pin the
modules that were deliberately moved OFF the startup path so a revert shows up
as a red test rather than as a slow CLI nobody profiles.

Every module listed below has a measured cost recorded next to it. The numbers
come from ``scripts/bench_base_overhead.py`` on this repo (Python 3.13, Apple
M3 Max); re-run it before changing any of them.

Each check runs in a FRESH SUBPROCESS. An in-process ``sys.modules`` assertion
is worthless here: pytest has already imported half the tree by the time a test
body runs, so a module the CLI wrongly pulls would look "already imported" and
the assertion would pass on a real regression.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent.parent

# Dump the exact module set a virgin interpreter ends up with after importing
# one target. Printed as JSON on stdout so a stray warning on stderr cannot
# corrupt the result.
_PROBE = """
import json, importlib, sys
importlib.import_module(sys.argv[1])
print(json.dumps(sorted(sys.modules)))
"""

# Every read-only virgin-interpreter target probed by this module. Prewarmed in
# parallel under a ThreadPoolExecutor when multiple tests from this file run so
# `--dist loadfile` executes ~25 independent subprocesses concurrently instead
# of serially.
_PREWARM_TARGETS: tuple[str, ...] = (
    "local_operator.cli",
    "local_operator.session_factory",
    "local_operator.model.configure",
    "local_operator.tui.app",
    "local_operator.web_defaults",
    "local_operator.install_defaults",
    "local_operator.memory_arguments",
    "local_operator.harness.wake_limits",
    "local_operator.server.utils.desktop_sessions",
    "local_operator.tui.sidebar_pins",
    "local_operator.tools.registry",
    "local_operator.asks.store",
    "local_operator.asks.dismiss",
    "local_operator.wakes.store",
    "local_operator.wakes.spooled",
    "local_operator.wakes.triggers",
    "local_operator.wakes.triggers.sources",
    "local_operator.wakes.deliveries",
    "local_operator.monitors.store",
    "local_operator.monitors.state",
    "local_operator.server.app",
    "local_operator.session.runtime.rescue",
    "local_operator.session.subagent_ledger",
    "local_operator.session",
    "local_operator.session.delegated_retention",
    "local_operator.remote_compute",
    "local_operator.web_search",
)

_PROBE_CACHE: dict[str, frozenset[str]] = {}


def _probe_target(target: str) -> frozenset[str]:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, target],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert proc.returncode == 0, f"importing {target} failed:\n{proc.stderr[-3000:]}"
    return frozenset(json.loads(proc.stdout.strip().splitlines()[-1]))


def _probe_target_safe(target: str) -> tuple[str, frozenset[str] | None]:
    try:
        return target, _probe_target(target)
    except Exception:
        # Leave uncached so the owning test runs `_probe_target` directly and
        # reports the exact failure on that test rather than poisoning module setup.
        return target, None


@pytest.fixture(scope="module", autouse=True)
def _prewarm_import_probes(request: pytest.FixtureRequest) -> None:
    """Spawn independent virgin-python probes concurrently when running the file."""
    mod = sys.modules[__name__]
    mod_items = [item for item in request.session.items if getattr(item, "module", None) is mod]
    if len(mod_items) <= 2:
        return
    missing = [target for target in _PREWARM_TARGETS if target not in _PROBE_CACHE]
    if not missing:
        return
    workers = min(4, os.cpu_count() or 2, len(missing))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for target, loaded in pool.map(_probe_target_safe, missing):
            if loaded is not None:
                _PROBE_CACHE[target] = loaded


def _imported_modules(target: str) -> set[str]:
    cached = _PROBE_CACHE.get(target)
    if cached is None:
        cached = _probe_target(target)
        _PROBE_CACHE[target] = cached
    return set(cached)


@pytest.fixture(scope="module")
def cli_modules() -> set[str]:
    """Modules loaded by importing the console-script entry point."""
    return _imported_modules("local_operator.cli")


@pytest.fixture(scope="module")
def session_factory_modules() -> set[str]:
    """Modules loaded by importing the composition root every host funnels
    through (server, scheduler, exec worker — not just the CLI)."""
    return _imported_modules("local_operator.session_factory")


@pytest.fixture(scope="module")
def configure_modules() -> set[str]:
    """Modules loaded by importing ``local_operator.model.configure``, which
    ``session_factory._prepare`` imports on every session build."""
    return _imported_modules("local_operator.model.configure")


def _assert_absent(modules: set[str], top_level: str, why: str) -> None:
    """Fail when ``top_level`` (or any submodule of it) got imported."""
    offenders = sorted(m for m in modules if m == top_level or m.startswith(top_level + "."))
    assert not offenders, f"{top_level} is back on the startup path ({why}); saw {offenders[:5]}"


# The chart is not composed at conversation startup. Pin the optional closure,
# not a millisecond ceiling: fleet load must not make an eager import look safe.
_ORG_CHART_CLOSURE = (
    "local_operator.tui.widgets.org_chart_view",
    "local_operator.org_chart",
    "local_operator.tui.org_render",
    "local_operator.tui.org_layout",
    "local_operator.teams",
    "local_operator.types",
    "local_operator.display_labels",
    "local_operator.model.suggestion",
)


def test_app_import_leaves_org_chart_optional() -> None:
    modules = _imported_modules("local_operator.tui.app")
    for module in _ORG_CHART_CLOSURE:
        _assert_absent(modules, module, "only a valid chart request needs this closure")


def test_ordinary_boot_leaves_org_chart_optional() -> None:
    # Use the real app/CSS and a provider-free session, in a virgin interpreter:
    # collection of chart behavior tests must not pre-load the optional module.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio, json, sys
from local_operator.tui.app import OperatorApp
from tests.unit.tui.test_app_pilot import FakeSession, _factory
from tests.unit.tui.conftest import await_session_boot

async def main():
    session = FakeSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(120, 40)) as pilot:
        # Wait on the boot worker, not a fixed count of pauses: adoption
        # crosses a warm-up THREAD hop that pilot.pause() does not wait for,
        # so 40 turns lost on loaded CI runners (main run 43726959431 job
        # 132862940562; #4539 guards job 138383648578). The helper's 30 s
        # guard bounds a wedged factory inside the 90 s subprocess timeout.
        await await_session_boot(app)
        assert app._session is session, (
            'boot worker finished without adopting the FakeSession'
        )
        assert app._editor().is_attached
        assert app._editor().display
        assert app._transcript_view().display
        optional = (
            'local_operator.tui.widgets.org_chart_view',
            'local_operator.org_chart', 'local_operator.tui.org_render',
            'local_operator.tui.org_layout',
        )
        # Check useful boot before even touching an optional command/registry.
        assert not any(name in sys.modules for name in optional)
        # Missing attachment/unknown name do not need the optional renderer.
        app._run_slash_command('/team chart')
        app._run_slash_command('/team chart nonexistent-import-probe')
        await pilot.pause()
        assert app._org_chart_view is None
        print(json.dumps(sorted(sys.modules)))
        from local_operator.teams import TeamRegistry, TeamEditFields
        from pathlib import Path
        import tempfile
        registry = TeamRegistry(Path(tempfile.mkdtemp()))
        registry.create_team(TeamEditFields(name='import-probe', manager='manager'))
        session.team_registry = registry
        app._run_slash_command('/team chart import-probe')
        await pilot.pause()
        assert all(name in sys.modules for name in optional)
        assert app._org_chart_view._root is not None
        assert app._org_chart_view.team_name == 'import-probe'

asyncio.run(main())
""",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    modules = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    # The invalid-command registry lookup may load team models, but must not
    # load the view, resolver, renderer or layout engine.
    for module in _ORG_CHART_CLOSURE[:4]:
        _assert_absent(modules, module, "ordinary useful boot/invalid chart request")


@pytest.mark.parametrize(
    "first",
    [
        "local_operator.tui.app",
        "local_operator.tui.widgets.org_chart_messages",
        "local_operator.tui.widgets.org_chart_view",
    ],
)
def test_chart_message_import_order_and_runtime_hints(first: str) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib, sys, typing
importlib.import_module(sys.argv[1])
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.org_chart_messages import OrgChartViewDismissed
handler_hints = typing.get_type_hints(OperatorApp.on_org_chart_view_dismissed)
assert handler_hints['message'] is OrgChartViewDismissed
from local_operator.tui.widgets import org_chart_view as widget
assert widget.OrgChartViewDismissed is OrgChartViewDismissed
assert OrgChartViewDismissed().handler_name == 'on_org_chart_view_dismissed'
assert typing.get_type_hints(widget.OrgChartView.show)['root'] is widget.OrgNode
assert typing.get_type_hints(widget.OrgChartView.__init__)['team_name'] is str
result_hints = typing.get_type_hints(widget.OrgChartView.last_result.fget)
assert result_hints['return'] == widget.RenderResult | None
assert typing.get_type_hints(widget.render_org)['tier'] == widget.Tier
print('message identity, runtime hints and handler_name preserved')
""",
            first,
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "message identity, runtime hints and handler_name preserved" in proc.stdout


# --- CLI entry point ---------------------------------------------------------


def test_cli_import_does_not_load_asyncio(cli_modules: set[str]) -> None:
    # The single heaviest item on the CLI's import graph: 34.4 ms, +6.5 MB RSS
    # and +77 modules. Only the interactive TUI/REPL tail in main() needs an
    # event loop, so `import asyncio` lives inside that branch — `--version`,
    # `--help`, shell completion and the config/credential/agents/login
    # subcommands all return before it, and `exec`/`serve` bring their own loop
    # from exec_mode/the server module. A module-scope `import asyncio` in
    # cli.py (or in anything cli.py imports) silently reverts the batch's
    # largest saving, which is exactly what this pin exists to make loud.
    _assert_absent(cli_modules, "asyncio", "34.4 ms / 6.5 MB; only the interactive tail needs it")


def test_cli_import_does_not_load_pillow(cli_modules: set[str]) -> None:
    # Pillow + pillow-heif cost 23.4 ms and +7.6 MB RSS (+75 modules) and exist
    # solely to decode image inputs — HEIC/HEIF attachments, and files the
    # `read` tool returns as image blocks. cli.py imports helpers.py for
    # setup_cross_platform_environment; helpers.py used to probe these two at
    # module scope, so every run paid for an input almost no run has. They now
    # load inside helpers.pillow_image_module() / helpers.heif_image_module(),
    # and read's magic-byte sniff decides whether to call them at all so a text
    # read never pays either.
    _assert_absent(cli_modules, "PIL", "23.4 ms / 7.6 MB; only image decoding needs it")
    _assert_absent(cli_modules, "pillow_heif", "part of the same 23.4 ms / 7.6 MB probe")


def test_cli_import_does_not_load_local_operator_types(cli_modules: set[str]) -> None:
    # local_operator.types builds its pydantic model classes at import time:
    # 51.7 ms total, ~35 ms of which is model construction on top of pydantic
    # itself. helpers.py needed exactly one name from it (ResponseJsonSchema, in
    # process_json_response), so it moved to a function-local import plus a
    # TYPE_CHECKING binding for the annotation.
    _assert_absent(
        cli_modules,
        "local_operator.types",
        "~35 ms of pydantic model construction; keep it lazy in helpers.py",
    )


def test_cli_import_does_not_load_pydantic(cli_modules: set[str]) -> None:
    """The headline of the startup work, guarded by a count rather than a timing.

    ``import local_operator.cli`` used to load **43** pydantic modules — 40 of
    them pulled in by ``config.py`` importing two ``DEFAULT_*_CONFIG`` constants
    from their pydantic settings modules. Those constants now live in
    ``web_defaults.py`` / ``install_defaults.py`` and the model modules import
    from there, so the CLI path loads **zero** and the import measured 154.4 ->
    82.9 ms of CPU (interleaved A/B, min-of-n).

    Asserted as a SET rather than a timing on purpose: AGENTS.md asks for a
    structural invariant wherever one expresses the property, and "which modules
    loaded" is identical on an idle laptop and a wedged runner where a
    millisecond ceiling is a bet on machine load. It fails the moment anyone
    re-adds a module-level pydantic import to a file the CLI touches, which is
    the way this cost came back twice already.
    """
    offenders = sorted(
        name
        for name in cli_modules
        if name == "pydantic" or name.startswith(("pydantic.", "pydantic_core"))
    )
    assert not offenders, (
        "importing local_operator.cli now loads pydantic: "
        f"{offenders[:6]}{' …' if len(offenders) > 6 else ''} "
        f"({len(offenders)} modules). That is the 40-module stack the startup work "
        "removed from every invocation — check for a module-level import of a "
        "pydantic model module in something the CLI reaches."
    )

    # The two DEFAULTS modules must stay pydantic-free — that is their entire
    # purpose: they exist so the pydantic settings modules are not on the CLI
    # path. `harness.wake_types` is deliberately NOT in this list even though the
    # startup work created it too: its DTOs ARE pydantic models, so it imports
    # pydantic by design, and what it must avoid is importing the SCHEDULER (that
    # is `test_wake_types_split.py`'s subject).
    for leaf in (
        "local_operator.web_defaults",
        "local_operator.install_defaults",
        "local_operator.memory_arguments",
        "local_operator.harness.wake_limits",
    ):
        loaded = _imported_modules(leaf)
        assert not any(n == "pydantic" or n.startswith("pydantic") for n in loaded), (
            f"{leaf} must stay import-cheap: it exists so the pydantic settings "
            "modules are not on the CLI path"
        )


def test_cli_import_does_not_load_tokenizer(cli_modules: set[str]) -> None:
    # tiktoken itself is only 7.8 ms, but the cl100k_base encoding it exists to
    # provide costs 84 ms and +43.6 MB RSS. compaction/tokens.py loads it on
    # first estimate, never at import.
    _assert_absent(cli_modules, "tiktoken", "84 ms / 43.6 MB once the encoding loads")


def test_cli_import_does_not_load_tui_or_browser_stacks(cli_modules: set[str]) -> None:
    # The TUI is one of several front ends and the headless paths (exec, serve,
    # config, credential) must never pay for it; likewise no browser automation
    # SDK belongs on an import that `--version` performs.
    _assert_absent(cli_modules, "textual", "TUI front end; headless paths never render")
    _assert_absent(cli_modules, "playwright", "browser automation; not a startup concern")


def test_cli_import_does_not_load_http_stacks(cli_modules: set[str]) -> None:
    # requests costs 53.7 ms and +12.6 MB RSS (+228 modules) from cold; httpx
    # costs 88.2 ms / +16.5 MB. Neither belongs on an import that may only be
    # about to print a version string — both arrive with the provider layer,
    # which is lazy-imported at the point of use.
    _assert_absent(cli_modules, "requests", "53.7 ms / 12.6 MB; provider layer loads it lazily")
    _assert_absent(cli_modules, "httpx", "88.2 ms / 16.5 MB; provider layer loads it lazily")


def test_cli_import_does_not_load_scientific_stack(cli_modules: set[str]) -> None:
    # Neither is a declared runtime dependency of the harness. They are pinned
    # anyway because tool code is the natural place for someone to reach for a
    # dataframe, and a module-level import there would land on every startup.
    _assert_absent(cli_modules, "numpy", "not a startup dependency at all")
    _assert_absent(cli_modules, "pandas", "not a startup dependency at all")


# --- Composition root --------------------------------------------------------


def test_session_factory_import_stays_off_the_heavy_stacks(
    session_factory_modules: set[str],
) -> None:
    # session_factory is the composition root for the server, the scheduler and
    # the exec worker as well as the CLI, and its whole design is that the
    # engine, registry and provider modules load inside the functions that need
    # them. These four are the ones that would silently undo that.
    _assert_absent(session_factory_modules, "PIL", "23.4 ms / 7.6 MB")
    _assert_absent(session_factory_modules, "pillow_heif", "23.4 ms / 7.6 MB")
    _assert_absent(session_factory_modules, "tiktoken", "84 ms / 43.6 MB with the encoding")
    _assert_absent(session_factory_modules, "textual", "TUI front end; the server has no terminal")


# --- The desktop session adapter ----------------------------------------------


@pytest.fixture(scope="module")
def server_sessions_modules() -> set[str]:
    """Modules loaded by importing the desktop session adapter."""
    return _imported_modules("local_operator.server.utils.desktop_sessions")


@pytest.fixture(scope="module")
def sidebar_pins_modules() -> set[str]:
    """Modules loaded by importing the sidebar's durable pin store."""
    return _imported_modules("local_operator.tui.sidebar_pins")


def test_server_session_adapter_import_stays_textual_free(
    server_sessions_modules: set[str],
) -> None:
    # The adapter reaches into `local_operator.tui` on purpose: the sidebar's pin
    # store (`tui/sidebar_pins.py`, added for the desktop pin route) and
    # `tui/move_targets.py` are deliberately widget-free, so the desktop plane
    # reuses the TUI's own index rather than keeping a second copy of the format.
    # The whole value of that reuse depends on those modules staying
    # front-end-free, and nothing else forbids the server from growing a real
    # Textual dependency through one of them — `session_factory_modules` above
    # pins the composition root, which this module is not on. A `textual` import
    # here would put a terminal stack on every backend serving the desktop API.
    #
    # ONLY `textual` IS PINNED HERE, deliberately. `rich` is ALREADY on this
    # graph before the pin store is imported at all — `session.attached` pulls it
    # in for `rich.cells`, measured on the commit this suite was written against
    # — so asserting it absent would be a red test about the base commit rather
    # than a guard on this module, and the next author would have to work out
    # which half was the regression. The store's own graph is pinned separately
    # below, where the widget-free promise actually lives.
    _assert_absent(server_sessions_modules, "textual", "the server has no terminal")


def test_sidebar_pin_store_import_is_widget_free(sidebar_pins_modules: set[str]) -> None:
    # The promise `tui/sidebar_pins.py` makes in its own docstring — Textual-free,
    # so a non-Textual frontend can ask which sessions a user pinned — is what
    # makes the adapter's module-level import of it legitimate. That promise was
    # prose until the desktop plane started depending on it, so it is pinned
    # here: this module is now read on the backend's request path and must load
    # neither front end's stack.
    _assert_absent(sidebar_pins_modules, "textual", "a non-Textual reader must not need it")
    _assert_absent(sidebar_pins_modules, "rich", "a non-Textual reader must not need it")


# --- The tool registry -------------------------------------------------------


@pytest.fixture(scope="module")
def tools_registry_modules() -> set[str]:
    """Modules loaded by importing the table every session build walks."""
    return _imported_modules("local_operator.tools.registry")


def test_tool_registry_import_does_not_load_jedi(
    tools_registry_modules: set[str],
) -> None:
    # jedi is the `lsp` extra, and its import executes the whole inference
    # graph — 108 ms measured on an M-series box, against ~600 ms for the whole
    # of create_session with its own imports pre-warmed. tools/registry.py
    # imports the lsp module EAGERLY to fill its factory table, so a
    # module-scope `import jedi` in tools/lsp.py puts that 108 ms on every
    # session construction whether or not the model ever asks a symbol
    # question. On the desktop plane a session construction is a fresh runtime
    # child, which makes it a cost paid on every attach. tools/lsp.py now
    # probes with find_spec and imports on first USE; this pin is what makes a
    # revert loud.
    _assert_absent(
        tools_registry_modules,
        "jedi",
        "108 ms of inference-graph import per session build; only an `lsp` call needs it",
    )


# --- Per-session model configuration -----------------------------------------


def test_configure_import_does_not_load_requests(configure_modules: set[str]) -> None:
    # model/configure.py is imported by session_factory._prepare on EVERY
    # session build, and its only requests caller is validate_model, an
    # interactive credential check. Cold, requests costs 53.7 ms / +12.6 MB /
    # +228 modules; alongside the httpx stack a real session already loads it
    # still costs +5.8 ms / +2.9 MB / +127 modules. It now imports inside
    # validate_model.
    _assert_absent(
        configure_modules,
        "requests",
        "+2.9 MB / +127 modules per session; only validate_model needs it",
    )


# --- The ask queue -----------------------------------------------------------


@pytest.fixture(scope="module")
def ask_store_modules() -> set[str]:
    """Modules loaded by importing the queued-ask log/index."""
    return _imported_modules("local_operator.asks.store")


def test_ask_store_import_is_stdlib_only(ask_store_modules: set[str]) -> None:
    # ``local_operator.asks.store`` is read where the harness must not be
    # loaded: the aggregate "all my open asks" view, and the cleanup sweep that
    # drops an orphaned index entry while a junk reap runs. It is pinned for
    # every reason ``wakes.store`` is, plus one of its own — the fold is the
    # answer-vs-deadline arbiter, so it must be answerable from a cold process
    # with no event loop and no session (a timeout notice is delivered by a
    # runtime that booted for the row, and whether one is owed is a pure
    # question about the log).
    _assert_absent(ask_store_modules, "asyncio", "the fold is pure; only the queue has a timer")
    _assert_absent(ask_store_modules, "pydantic", "questions are plain dicts on this side")
    _assert_absent(ask_store_modules, "local_operator.session", "the store never opens a session")
    _assert_absent(ask_store_modules, "local_operator.harness", "platform types only, lazily")
    _assert_absent(ask_store_modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(ask_store_modules, "local_operator.tui", "no front end")
    _assert_absent(ask_store_modules, "local_operator.tools", "the tool layer reaches INTO this")
    _assert_absent(ask_store_modules, "textual", "no front end")
    _assert_absent(ask_store_modules, "httpx", "no provider layer")
    _assert_absent(ask_store_modules, "requests", "no provider layer")
    # ``asks.surfaces`` joins the closure because the fold stamps the WEAKEST
    # surface across an ask's contributing writes (``weakest_surface``). It is
    # admitted here rather than inlined into ``store`` or imported lazily
    # because it imports nothing at all (constants plus two pure functions), so
    # it cannot carry anything the checks above forbid — and they run on the
    # whole transitive set, so a future import added to ``surfaces`` is caught
    # here just as one added to ``store`` would be. Keeping one home for the
    # labels also keeps the queue, the store and the runtime stamp on the same
    # ordering instead of two copies that could drift.
    ours = sorted(m for m in ask_store_modules if m.startswith("local_operator"))
    assert ours == [
        "local_operator",
        "local_operator.asks",
        "local_operator.asks.store",
        "local_operator.asks.surfaces",
    ], ours


# --- The cold dismissal door --------------------------------------------------


@pytest.fixture(scope="module")
def cold_dismiss_modules() -> set[str]:
    """Modules loaded by importing the no-boot dismissal door."""
    return _imported_modules("local_operator.asks.dismiss")


def test_cold_dismiss_import_stays_off_the_mobile_client(
    cold_dismiss_modules: set[str],
) -> None:
    # ``asks/dismiss.py`` first asked the MOBILE client who owned the session
    # (``mobile.attach_client.find_runtime_record``) and threw the record away,
    # keeping only the pid — so the door paid the client's whole cold closure
    # (approval, keychain, signing) to read a liveness marker. The pid probe it
    # actually wanted is ``resume.live_runtime_pid``, which the client function
    # calls underneath (agent review round 1, NIT).
    _assert_absent(
        cold_dismiss_modules,
        "local_operator.mobile",
        "the door asks the liveness probe, not the phone client",
    )


# --- The wake index ----------------------------------------------------------


@pytest.fixture(scope="module")
def wake_store_modules() -> set[str]:
    """Modules loaded by importing the wake index store."""
    return _imported_modules("local_operator.wakes.store")


def test_wake_store_import_is_stdlib_only(wake_store_modules: set[str]) -> None:
    # ``local_operator.wakes.store`` is read by two processes that must not
    # carry the harness: the wake supervisor (a ~40 MB always-on trigger whose
    # whole justification is that it does NOT load a session) and the TUI's
    # picker at boot, before any session exists. Every heavy stack pinned on
    # the CLI path is pinned here too, plus the two that would be the most
    # natural to reach for from a wake module: asyncio (the live
    # ``WakeScheduler`` needs it; the store never does) and the session/
    # engine packages (the store describes schedules; it never runs one).
    # Measured at this commit: 128 modules total, three of them ours.
    _assert_absent(wake_store_modules, "asyncio", "the supervisor is a plain loop, no event loop")
    _assert_absent(wake_store_modules, "pydantic", "WakeSchedule is TYPE_CHECKING-only here")
    _assert_absent(wake_store_modules, "local_operator.session", "the store never opens a session")
    _assert_absent(wake_store_modules, "local_operator.harness", "pure-layer types only, lazily")
    _assert_absent(wake_store_modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(wake_store_modules, "local_operator.tui", "no front end")
    _assert_absent(wake_store_modules, "textual", "no front end")
    _assert_absent(wake_store_modules, "httpx", "no provider layer")
    _assert_absent(wake_store_modules, "requests", "no provider layer")
    _assert_absent(wake_store_modules, "tiktoken", "no tokenizer")
    ours = sorted(m for m in wake_store_modules if m.startswith("local_operator"))
    assert ours == ["local_operator", "local_operator.wakes", "local_operator.wakes.store"], ours


@pytest.fixture(scope="module")
def spooled_store_modules() -> set[str]:
    """Modules loaded by importing the spooled-turn store."""
    return _imported_modules("local_operator.wakes.spooled")


def test_spooled_turn_store_import_is_stdlib_only(spooled_store_modules: set[str]) -> None:
    """The third member of the wake store family, on the same resident set.

    ``local_operator.wakes.spooled`` is read by the wake supervisor on the same
    serve loop as the index and the ledger, so it carries the same contract: no
    asyncio, no pydantic, nothing under ``session``/``harness``/``mobile``/``tui``.
    Pinned in its OWN cell rather than folded into theirs because the failure
    mode differs — this module is the one a future edit is most likely to reach
    into ``session.runtime.inbox`` from, since the two describe the same spool
    from different sides, and that import would drag the harness onto the
    supervisor's resident set.
    """
    _assert_absent(spooled_store_modules, "asyncio", "the supervisor is a plain loop")
    _assert_absent(spooled_store_modules, "pydantic", "the record is a plain dict")
    _assert_absent(
        spooled_store_modules, "local_operator.session", "the store never opens a session"
    )
    _assert_absent(spooled_store_modules, "local_operator.harness", "no harness types")
    _assert_absent(spooled_store_modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(spooled_store_modules, "local_operator.tui", "no front end")
    _assert_absent(spooled_store_modules, "textual", "no front end")
    _assert_absent(spooled_store_modules, "httpx", "no provider layer")
    ours = sorted(m for m in spooled_store_modules if m.startswith("local_operator"))
    assert ours == ["local_operator", "local_operator.wakes", "local_operator.wakes.spooled"], ours


@pytest.fixture(scope="module")
def trigger_layer_modules() -> set[str]:
    """Modules loaded by importing the wake-trigger layer."""
    return _imported_modules("local_operator.wakes.triggers")


@pytest.fixture(scope="module")
def trigger_source_modules() -> set[str]:
    """Modules loaded by importing the trigger SOURCES (the sweep's path)."""
    return _imported_modules("local_operator.wakes.triggers.sources")


def test_wake_trigger_layer_import_is_stdlib_only(trigger_layer_modules: set[str]) -> None:
    """The fourth member of the wake store family, on the resident set for the
    same reason: the supervisor reads and writes trigger records inside its own
    serve loop, so the layer must not drag the harness in at import.

    Pinned in its OWN cell — and, below, the SOURCES separately — because the
    sweep (which runs in the supervisor process) imports the source modules
    lazily, and a future edit reaching into ``session.runtime.registry`` at a
    MODULE scope would not show in this cell at all. The two cells together
    cover both the layer the supervisor always loads and the modules the sweep
    loads on its evaluation path; a heavy import in either fails a test whose
    message names it.
    """
    _assert_absent(trigger_layer_modules, "asyncio", "the layer is plain synchronous I/O")
    _assert_absent(trigger_layer_modules, "pydantic", "records are plain dicts")
    _assert_absent(
        trigger_layer_modules, "local_operator.session", "the layer never opens a session"
    )
    _assert_absent(trigger_layer_modules, "local_operator.harness", "no schedule models")
    _assert_absent(trigger_layer_modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(trigger_layer_modules, "local_operator.tui", "no front end")
    _assert_absent(trigger_layer_modules, "textual", "no front end")
    _assert_absent(trigger_layer_modules, "httpx", "no provider layer")
    ours = sorted(m for m in trigger_layer_modules if m.startswith("local_operator"))
    assert ours == [
        "local_operator",
        "local_operator.wakes",
        "local_operator.wakes.triggers",
    ], ours


def test_wake_trigger_sources_import_is_stdlib_only(trigger_source_modules: set[str]) -> None:
    """The sources load on the SWEEP's path, inside the supervisor process.

    The source modules read project rows as JSON and session stats as stats —
    deliberately NOT through ``local_operator.projects`` or the session layer —
    so importing them must be as cheap as importing the layer. The heavier
    reads they legitimately do (the runtime registry scan for liveness, the
    projects store for the consume-time re-verify) are FUNCTION-LOCAL imports
    on the consuming side, where a failure costs one pass; if one of them ever
    moves to a module scope, this cell fails by name.
    """
    _assert_absent(trigger_source_modules, "asyncio", "the sweep is synchronous")
    _assert_absent(trigger_source_modules, "pydantic", "rows are plain dicts here")
    _assert_absent(
        trigger_source_modules, "local_operator.session", "only a function-local registry scan"
    )
    _assert_absent(trigger_source_modules, "local_operator.harness", "no schedule models")
    _assert_absent(trigger_source_modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(trigger_source_modules, "local_operator.tui", "no front end")
    _assert_absent(trigger_source_modules, "local_operator.projects", "rows are read as JSON")
    ours = sorted(m for m in trigger_source_modules if m.startswith("local_operator"))
    assert ours == [
        "local_operator",
        "local_operator.wakes",
        "local_operator.wakes.triggers",
        "local_operator.wakes.triggers.sources",
        "local_operator.wakes.triggers.sources.project_staleness",
    ], ours


def test_wake_delivery_ledger_import_is_stdlib_only() -> None:
    """The same contract as the index, for the same processes.

    ``local_operator.wakes.deliveries`` is read on the supervisor's serve loop
    (an always-on ~40 MB trigger) and by ``lop wake status`` on its startup
    path, so it must not drag in the harness either. Pinned separately from the
    store rather than folded into it: the two are independent files with
    independent readers, and a future edit that imports a session or a model
    here must fail THIS test, in a way the message names.
    """
    modules = _imported_modules("local_operator.wakes.deliveries")

    _assert_absent(modules, "asyncio", "the ledger is read and written synchronously")
    _assert_absent(modules, "pydantic", "records are plain dicts, like the index entries")
    _assert_absent(modules, "local_operator.session", "the ledger describes attempts, not sessions")
    _assert_absent(modules, "local_operator.harness", "no schedule model is imported")
    _assert_absent(modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(modules, "local_operator.tui", "no front end")
    _assert_absent(modules, "textual", "no front end")
    ours = sorted(m for m in modules if m.startswith("local_operator"))
    assert ours == [
        "local_operator",
        "local_operator.wakes",
        "local_operator.wakes.deliveries",
    ], ours


# --- The monitors index and state -------------------------------------------


@pytest.fixture(scope="module")
def monitor_store_modules() -> set[str]:
    """Modules loaded by importing the monitor index store."""
    return _imported_modules("local_operator.monitors.store")


def test_monitor_store_import_is_stdlib_only(monitor_store_modules: set[str]) -> None:
    # ``local_operator.monitors.store`` is read by the session-cleanup guards,
    # the park marker and the pristine probe — processes that must not carry
    # the scheduler (design monitor-tool.md §10.2: "stdlib-only, pinned by
    # tests/unit/test_import_graph.py"). The monitor package splits its pydantic
    # spec and its asyncio scheduler into SIBLING modules for exactly this
    # reason; an import of either from the store is the regression this cell
    # catches, in a message that names it.
    _assert_absent(monitor_store_modules, "asyncio", "the store is plain synchronous I/O")
    _assert_absent(monitor_store_modules, "pydantic", "rows are plain dicts here")
    _assert_absent(
        monitor_store_modules, "local_operator.session", "the store never opens a session"
    )
    _assert_absent(monitor_store_modules, "local_operator.harness", "no spec model is imported")
    _assert_absent(monitor_store_modules, "local_operator.mobile", "no runtime, no daemon")
    _assert_absent(monitor_store_modules, "local_operator.tui", "no front end")
    _assert_absent(monitor_store_modules, "textual", "no front end")
    _assert_absent(monitor_store_modules, "tiktoken", "no tokenizer")
    ours = sorted(m for m in monitor_store_modules if m.startswith("local_operator"))
    assert ours == [
        "local_operator",
        "local_operator.monitors",
        "local_operator.monitors.store",
    ], ours


def test_monitor_state_import_is_stdlib_only() -> None:
    """The state files' contract, for the same readers.

    ``monitors/state`` (counters + snapshot blobs) is read by the same cold
    processes as the index — and the scheduler itself reads it without
    importing the package's heavier modules — so it carries the identical
    stdlib-only contract, pinned separately so a future edit that reaches for
    the spec model or a datetime helper fails a test that names the file.
    """
    modules = _imported_modules("local_operator.monitors.state")

    _assert_absent(modules, "asyncio", "state files are plain synchronous I/O")
    _assert_absent(modules, "pydantic", "records are plain dicts")
    _assert_absent(modules, "local_operator.session", "the state never opens a session")
    _assert_absent(modules, "local_operator.harness", "no spec model is imported")
    _assert_absent(modules, "local_operator.tui", "no front end")
    ours = sorted(m for m in modules if m.startswith("local_operator"))
    assert ours == [
        "local_operator",
        "local_operator.monitors",
        "local_operator.monitors.state",
    ], ours


# --- The two launch paths: `lop` (TUI) and `lop serve` ------------------------
#
# Backend load report B-F10: `import local_operator.tui.app` was 1.8-2.8 s and
# `import local_operator.server.app` 1.9-3.7 s under fleet load, all of it paid
# before the first frame / the first request. The modules pinned below were
# moved to their call sites because nothing on either path to first paint or
# first request uses them; the figures are `-X importtime` cumulative on the
# commit they were deferred on (2026-09-23, load ~90), so treat them as the
# order of magnitude a revert would cost, not a calibration.


@pytest.fixture(scope="module")
def tui_app_modules() -> set[str]:
    """Modules loaded by importing the TUI application module (every `lop` launch)."""
    return _imported_modules("local_operator.tui.app")


@pytest.fixture(scope="module")
def server_app_modules() -> set[str]:
    """Modules loaded by importing the server application module (every `lop serve`)."""
    return _imported_modules("local_operator.server.app")


def test_tui_app_import_leaves_the_tool_layer_for_first_use(tui_app_modules: set[str]) -> None:
    # `references` (the `@path` resolver) drags in `tools.builtin`. The app
    # imports it at its three call sites; the composer's reference ink imports it
    # only once the draft contains an `@`.
    _assert_absent(tui_app_modules, "local_operator.references", "~270 ms with tools.builtin")
    _assert_absent(tui_app_modules, "local_operator.tools.builtin", "~260 ms; tool bodies")


def test_tui_app_import_leaves_the_provider_stack_for_first_use(tui_app_modules: set[str]) -> None:
    # `providers/__init__` re-exports lazily (PEP 562), so `model.registry` ->
    # `providers.local` no longer imports the wire clients; the model picker's
    # `providers.catalogue` is imported when `/model` opens; `web_fetch.failure`
    # imports httpx inside the one classifier that needs its exception types.
    _assert_absent(tui_app_modules, "local_operator.providers.catalogue", "~190 ms; /model only")
    _assert_absent(tui_app_modules, "local_operator.providers.clients", "the wire clients")
    _assert_absent(tui_app_modules, "httpx", "~120 ms; no request before first paint")


def test_server_app_import_leaves_the_tool_layer_and_tunnel_gateway(
    server_app_modules: set[str],
) -> None:
    # `routes.desktop_profiles` imports `tools.agent_tool` per profile write;
    # `routes.auth` and `routes.desktop_tunnel` import `tunnels.report` (the
    # gateway: PyJWT, starlette app) per request.
    _assert_absent(server_app_modules, "local_operator.tools.builtin", "~160 ms; profile writes")
    _assert_absent(server_app_modules, "local_operator.tunnels.gateway", "~70 ms; tunnel routes")
    _assert_absent(server_app_modules, "jwt", "~65 ms; tunnel gateway only")
    _assert_absent(server_app_modules, "local_operator.providers.clients", "the wire clients")


def test_server_app_import_leaves_the_route_modules_for_first_resolution(
    server_app_modules: set[str],
) -> None:
    """The 63 ``server.routes.*`` modules are included, not imported.

    They were 1.41-1.50 s CPU of the ~1.9 s ``import local_operator.server.app``
    (75-80 % of the module graph; ``routes.desktop_sessions`` ~0.55 s of it)
    while the app object itself is ~3 ms. Each router is included through
    ``utils.lazy_routes.include_lazy_router`` and its module is imported on
    first resolution — the announced daemon's boot warm, or the first request
    that needs it.
    """
    offenders = sorted(
        name for name in server_app_modules if name.startswith("local_operator.server.routes.")
    )
    assert not offenders, (
        f"{len(offenders)} route modules are back on the server.app import graph "
        f"(e.g. {offenders[:5]}); include them through include_lazy_router instead of "
        "`from local_operator.server.routes import ...`"
    )


def test_server_app_import_leaves_the_hub_merge_stack_for_first_use(
    server_app_modules: set[str],
) -> None:
    # The hub update routes and runner import `hub_sync.*` inside handlers and the
    # lifespan; the model-calling resolver (and the merge core it needs) must not be
    # on the import path of a boot that never merges anything (design B8.1).
    _assert_absent(
        server_app_modules, "local_operator.hub_sync.resolver", "model stack; merges only"
    )
    _assert_absent(server_app_modules, "local_operator.hub_sync.merge", "merge core; merges only")


def test_the_lazy_provider_reexports_still_resolve() -> None:
    """The PEP 562 table must name every export the eager imports used to bind."""
    import local_operator.providers as providers

    for name in providers.__all__:
        assert getattr(providers, name) is not None, name
    from local_operator.providers import (
        AuthStore,
        RetrySettings,
        StoredCredential,
        WireClient,
    )
    from local_operator.providers.auth_store import AuthStore as Direct

    assert AuthStore is Direct
    assert RetrySettings and StoredCredential and WireClient
    with pytest.raises(AttributeError):
        providers.no_such_export  # noqa: B018


# --- the wake supervisor's lazily-imported passes ----------------------------


def test_the_rescue_pass_is_not_on_the_startup_path(
    cli_modules: set[str], session_factory_modules: set[str]
) -> None:
    """``session.runtime.rescue`` must stay lazily imported.

    ``rescue.py``'s own docstring claims this file pins it, and the wake
    supervisor imports it from its sweep seat (never at module scope) precisely
    so the supervisor's cheap, harness-free startup holds. A regression that
    pulled it in would cost every invocation that reaches the supervisor and
    every session build that reaches the composition root, and nothing else
    would notice — so it is pinned in a fresh interpreter, like the rest here.
    """
    why = "the rescue pass is stdlib + registry-level and must stay off the startup path"
    _assert_absent(cli_modules, "local_operator.session.runtime.rescue", why)
    _assert_absent(session_factory_modules, "local_operator.session.runtime.rescue", why)


#: The modules importing the rescue pass is ALLOWED to pull in, beyond the
#: stdlib: its own package's leaves and the wake index's store. Stated as a
#: subset test rather than an equality so an added leaf is a decision a reviewer
#: makes in this list, while a harness/module pull-in fails immediately.
_RESCUE_LEAF_MODULES = frozenset(
    {
        "local_operator",
        "local_operator.paths",
        "local_operator.procstate",
        "local_operator.session",
        "local_operator.session.retention",
        "local_operator.session.runtime",
        # The stdlib-free leaf that holds the refusals filename. It arrives through
        # ``session.retention`` (which classifies the file as bookkeeping) and could
        # not live in ``registry``: retention sits BELOW it in the import graph.
        "local_operator.session.runtime.artefact_names",
        "local_operator.session.runtime.registry",
        "local_operator.session.runtime.rescue",
        "local_operator.session.runtime.types",
        # Stdlib-only by its own import contract; ``registry`` keeps a stat-validated
        # cache of each record's folder in it.
        "local_operator.stat_cache",
    }
)


def test_importing_the_rescue_pass_pulls_no_heavy_modules() -> None:
    """The supervisor's rescue pass must stay stdlib + leaf modules.

    The claim ``rescue.py``'s docstring makes — "stdlib plus
    registry/types/retention, nothing that pulls the harness in" — is a COST
    claim about the always-on wake supervisor, and the absence test above cannot
    see it: it only proves the CLI and the composition root do not reach the
    module. A heavy module-scope import added to ``rescue.py`` would pass that
    cell and still put the harness on the supervisor's resident set, so this
    cell imports the pass in a FRESH interpreter and reads what came with it.
    """
    modules = _imported_modules("local_operator.session.runtime.rescue")
    for banned, why in (
        ("asyncio", "the pass is synchronous; the seat owns the loop"),
        ("pydantic", "the supervisor is deliberately pydantic-free"),
        ("local_operator.harness", "the harness must not load in the supervisor"),
        ("local_operator.tui", "no surface loads in the supervisor"),
        ("local_operator.server", "the backend service is not the supervisor's dependency"),
        ("local_operator.model", "no provider/model layer loads in the supervisor"),
    ):
        _assert_absent(modules, banned, why)
    pulled = {m for m in modules if m == "local_operator" or m.startswith("local_operator.")}
    unexpected = sorted(pulled - _RESCUE_LEAF_MODULES)
    assert not unexpected, (
        "the rescue pass grew a module-scope import outside its stated leaf set "
        f"({', '.join(unexpected)}); add it here only if it stays stdlib-level, "
        "otherwise import it lazily inside the pass"
    )
    # The two modules it must keep: the record plane and the store that carries
    # the young-session rule's constants.
    assert "local_operator.session.runtime.registry" in pulled
    assert "local_operator.session.retention" in pulled


# --- The child-attribution ledger --------------------------------------------

_SUBAGENT_LEDGER_LEAF_MODULES = frozenset(
    {
        "local_operator",
        "local_operator.paths",
        "local_operator.session",
        "local_operator.session.coalescing_writer",
        "local_operator.session.subagent_ledger",
    }
)


def test_subagent_ledger_is_stdlib_plus_paths_only() -> None:
    """The child-attribution ledger must stay import-light.

    ``session/subagent_ledger.py`` is imported by heavyweight writers
    (``harness/subagent.py``, ``harness/comms.py`` via the runner, and
    ``session/session.py``) and carries ``subagent.py``'s module-scope import,
    which runs on every child build. Its whole value is that importing it cannot
    widen that closure — so this cell imports it in a FRESH interpreter and
    reads the module set that came with it, because the absence tests above only
    prove the CLI and the composition root do not REACH it. A future
    module-scope ``from local_operator.harness.x import y`` (or a pydantic /
    asyncio dependency) added here would pass every other cell and silently put
    the harness on the child-build path, which is exactly what this pin exists
    to make loud.
    """
    modules = _imported_modules("local_operator.session.subagent_ledger")
    for banned, why in (
        ("asyncio", "the ledger is synchronous; the callers own the loop"),
        ("pydantic", "the ledger is deliberately pydantic-free (stdlib + paths)"),
        ("local_operator.harness", "the harness must not load just for an artifact write"),
        ("local_operator.session.session", "the session package must not load for a write"),
        ("local_operator.tui", "no surface loads for an artifact write"),
        ("local_operator.server", "the backend service is not a ledger dependency"),
        ("local_operator.model", "no provider/model layer loads for an artifact write"),
    ):
        _assert_absent(modules, banned, why)
    pulled = {m for m in modules if m == "local_operator" or m.startswith("local_operator.")}
    unexpected = sorted(pulled - _SUBAGENT_LEDGER_LEAF_MODULES)
    assert not unexpected, (
        "the child-attribution ledger grew a module-scope import outside its "
        f"stated leaf set ({', '.join(unexpected)}); the module must stay "
        "stdlib + local_operator.paths, so import anything else lazily inside "
        "the function that needs it"
    )


def test_the_session_package_init_is_import_light() -> None:
    """``local_operator/session/__init__.py`` must stay a bare namespace package.

    ``tools/builtin.py`` calls ``from local_operator.session import subagent_ledger``
    inside ``jobs op='list'`` and ``hub op='list'`` — a CALL-TIME import, so the
    tool layer's module-scope closure never grows, but the first listing DOES
    execute the ``local_operator.session`` package. Review round 1 (R-MINOR-5)
    pointed out that the comment claiming this kept the session engine off the
    tool layer's path was unpinned: a future import added to ``session/__init__``
    (a re-export, a convenience alias) would reach the tool layer silently. The
    package init is currently EMPTY; this cell is what keeps it that way.
    """
    modules = _imported_modules("local_operator.session")
    for banned, why in (
        ("asyncio", "the package init must not own a loop"),
        ("pydantic", "no model layer loads for a bare package import"),
        ("local_operator.harness", "the harness must not load for a package import"),
        ("local_operator.tui", "no surface loads for a package import"),
        ("local_operator.server", "the backend service is not a package dependency"),
        ("local_operator.model", "no provider/model layer loads for a package import"),
    ):
        _assert_absent(modules, banned, why)
    # And it must not pull a sibling MODULE either: an init that re-exports
    # ``session.session`` would drag the whole engine in behind one listing.
    pulled = sorted(m for m in modules if m.startswith("local_operator.session."))
    assert pulled == [], (
        "local_operator/session/__init__.py now imports sibling modules "
        f"({pulled}); the tool layer reaches this package on a call-time import, "
        "so a re-export here lands the session engine on that path. Keep the "
        "package init empty and import the module you need directly."
    )


# --- The delegated-session retention pass -----------------------------------


@pytest.fixture(scope="module")
def delegated_retention_modules() -> set[str]:
    """Modules loaded by importing the delegated-retention pass."""
    return _imported_modules("local_operator.session.delegated_retention")


def test_delegated_retention_import_is_light(delegated_retention_modules: set[str]) -> None:
    # It runs on the store-maintenance daemon thread of EVERY runtime process
    # (``session_factory._run_delegated_sweeps``), so it must not carry the loop,
    # the harness, a front end or the heavy ``resume`` module: those load lazily
    # inside the functions that need them (``is_delegated_dir`` and the titles).
    for top, why in (
        ("asyncio", "plain synchronous I/O"),
        ("pydantic", "rows are plain dicts here"),
        ("textual", "no front end"),
        ("local_operator.resume", "lazy, for the class predicate only"),
        ("local_operator.harness", "no harness"),
        ("local_operator.mobile", "no daemon"),
        ("local_operator.tui", "no front end"),
    ):
        _assert_absent(delegated_retention_modules, top, why)
    ours = sorted(m for m in delegated_retention_modules if m.startswith("local_operator"))
    # ``session.compression`` is here through ``session.cleanup``'s new
    # codec-aware guards, and it is allowed for the reason the list above is
    # about: it is stdlib-only at MODULE scope by its own contract (see its
    # module docstring's import discipline), so it carries no engine, no loop and
    # no front end onto the maintenance thread. It is NOT the ``resume`` class
    # of import — anything heavier arriving here has to change this list
    # deliberately.
    assert ours == [
        "local_operator",
        "local_operator.procstate",
        "local_operator.session",
        "local_operator.session.cleanup",
        "local_operator.session.compression",
        "local_operator.session.delegated_retention",
        "local_operator.session.retention",
        # ``session.retention`` names the refusals sidecar from the stdlib-free leaf
        # ``runtime.artefact_names`` (a literal would slip past the guard test that
        # pins the name). The leaf has no imports of its own; the package
        # ``__init__`` above it is import-free too, so neither carries the engine,
        # a loop or a front end onto the maintenance thread.
        "local_operator.session.runtime",
        "local_operator.session.runtime.artefact_names",
    ], ours


# --- The remote-compute package and its lazy attestation surface -------------


@pytest.fixture(scope="module")
def remote_compute_modules() -> set[str]:
    """Modules loaded by importing the remote-compute package."""
    return _imported_modules("local_operator.remote_compute")


def test_remote_compute_import_leaves_the_verifier_for_first_use(
    remote_compute_modules: set[str],
) -> None:
    # ``local_operator.remote_compute`` is imported by
    # ``server.features.feature_flags()`` on EVERY capability negotiation, so the
    # crypto backend and the mesh refusal family must stay behind the package's
    # PEP 562 table (``__getattr__``): only a caller that actually verifies a
    # statement pays for them. An eager ``from ...attestation import ...`` here
    # would put an Ed25519 dependency on the handshake path, which no test of the
    # verifier itself would notice.
    _assert_absent(
        remote_compute_modules,
        "cryptography",
        "the crypto backend is imported inside the verifying function only",
    )
    _assert_absent(
        remote_compute_modules,
        "local_operator.remote_compute.attestation",
        "the attestation module is resolved on first access, not on import",
    )


def test_the_remote_compute_attestation_reexports_resolve() -> None:
    """The six names ``__getattr__`` serves must exist on the submodule.

    A name missing from ``_ATTESTATION_NAMES``-driven resolution fails only at
    the caller's use site, in a process where the failure reads as a typo. The
    KEY-SET pair is in the table for the same reason the verifier is: discovery
    and verification are one composition, and a caller that has to reach into the
    submodule to project a parsed set is one that can skip the projection.
    """
    import local_operator.remote_compute as package
    from local_operator.remote_compute import attestation

    for name in (
        "AttestationKey",
        "AttestationRefusal",
        "VerifiedAttestation",
        "parse_attestation_keys",
        "public_keys",
        "verify_attestation",
    ):
        assert name in package.__all__, name
        assert getattr(package, name) is getattr(attestation, name), name


# --- build_cli_parser() and PEP 562 lazy i18n/web_search packages ------------


@pytest.fixture(scope="module")
def build_cli_parser_modules() -> set[str]:
    """Modules loaded by building the full CLI parser in a virgin interpreter."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, local_operator.cli as c; c.build_cli_parser(); "
            "print(json.dumps(sorted(sys.modules)))",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert proc.returncode == 0, f"build_cli_parser failed:\n{proc.stderr[-3000:]}"
    return set(json.loads(proc.stdout.strip().splitlines()[-1]))


def test_build_cli_parser_stays_off_heavy_stacks(build_cli_parser_modules: set[str]) -> None:
    """Every ``lop`` CLI invocation runs ``build_cli_parser()`` before dispatch.

    Keeping ``import local_operator.cli`` light is not enough if parser setup
    re-imports ``pydantic``, ``asyncio``, ``harness.types``, ``compaction``, or
    ``memory`` (which added ~1.5 s and 270+ modules to ``lop secret get`` and
    every short CLI command).
    """
    for heavy, why in (
        ("pydantic", "parser setup must read stdlib-only defaults/limits, not pydantic models"),
        ("pydantic_core", "pulled in with pydantic"),
        ("asyncio", "subcommand handlers import asyncio lazily, not at add_parser time"),
        ("local_operator.harness.types", "heavy harness models do not belong on CLI parser setup"),
        ("local_operator.compaction", "compaction/tokenizers do not belong on CLI parser setup"),
        ("local_operator.memory", "memory_arguments owns parser registration without memory store"),
        ("local_operator.web_search.models", "web_defaults owns PROVIDER_IDS without pydantic"),
        ("httpx", "provider HTTP stack loads lazily at command execution"),
        ("textual", "TUI front end must stay off CLI parser setup"),
        ("PIL", "image decoding loads lazily"),
    ):
        _assert_absent(build_cli_parser_modules, heavy, why)


def test_i18n_keys_import_is_lazy_and_resolves_on_demand() -> None:
    """Importing one namespace from ``local_operator.i18n.keys`` must not load all ~210."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, sys
import local_operator.i18n.keys as keys
from local_operator.i18n.keys import cli_global_help

assert "cli_global_help" in keys.__all__
assert "wire_errors" in keys.__all__
assert "wire_errors" in dir(keys)
before = sorted(m for m in sys.modules if m.startswith("local_operator.i18n.keys."))
assert before == ["local_operator.i18n.keys.cli_global_help"], before

# Attribute access resolves via PEP 562 __getattr__ and caches on the package.
we = keys.wire_errors
assert we.__name__ == "local_operator.i18n.keys.wire_errors"
assert keys.__dict__["wire_errors"] is we
try:
    _ = getattr(keys, "not_a_real_namespace_xyz")
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError for unknown keys namespace")
print(json.dumps({"ok": True}))
""",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == {"ok": True}


def test_web_search_package_import_stays_pydantic_free() -> None:
    """Importing ``local_operator.web_search`` exposes PROVIDER_IDS without pydantic."""
    modules = _imported_modules("local_operator.web_search")
    _assert_absent(modules, "pydantic", "web_search.__init__ must keep SearchProviderId lazy")
    _assert_absent(modules, "local_operator.web_search.models", "models stay lazy on __init__")

    import local_operator.web_search as ws
    from local_operator.web_search import models as ws_models

    assert ws.PROVIDER_IDS == ws_models.PROVIDER_IDS
    assert ws.SearchProviderId == ws_models.SearchProviderId
    with pytest.raises(AttributeError):
        _ = getattr(ws, "not_a_real_web_search_export")


def test_live_feature_flags_avoids_tools_builtin_and_team_bridge_store(tmp_path: Path) -> None:
    """Cold ``GET /v1/capabilities`` must not import ``tools.builtin`` or ``team_bridge.store``."""
    env = dict(**__import__("os").environ, LOCAL_OPERATOR_CONFIG_DIR=str(tmp_path))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, sys
from local_operator.server.features import live_feature_flags, static_feature_flags

live = live_feature_flags()
static = static_feature_flags()
assert static.keys().isdisjoint(live.keys()), set(static) & set(live)
print(json.dumps(sorted(sys.modules)))
""",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    modules = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    for heavy, why in (
        ("local_operator.tools.builtin", "references_flag leaf avoids pulling tools.builtin"),
        ("local_operator.references", "live_feature_flags reads references_flag, not references"),
        ("local_operator.team_bridge.hold_release", "batch_ready leaf avoids hold_release"),
        ("local_operator.team_bridge.store", "batch_ready leaf avoids team_bridge.store"),
        (
            "local_operator.team_bridge.model_boundary",
            "batch_ready leaf avoids model_boundary",
        ),
        ("local_operator.team_bridge.types", "batch_ready leaf avoids team_bridge.types"),
        ("local_operator.team_bridge.settings", "batch_ready leaf avoids team_bridge.settings"),
    ):
        _assert_absent(modules, heavy, why)
