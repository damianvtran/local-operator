"""CLI20's read-only boundary and zero-argument copy contract.

Help must not repair a half-written config or activate the process-wide locale:
argparse exits before ordinary startup has authority to do either. These tests
use real reader bytes, not a mocked YAML result, to cover that boundary.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import gc
import importlib
import importlib.util
import inspect
import logging
import sys
import threading
import time
from pathlib import Path

import pytest

from local_operator import config, gc_policy
from local_operator.i18n import messages, resolve, runtime, text
from tests.unit.i18n import locale_coverage

NAMESPACE = "cli.exec_help"


def _bootstrap():
    # An assertion, not an import error, makes the first RED pin the missing
    # safe entrypoint rather than accidentally testing import machinery.
    spec = importlib.util.find_spec("local_operator.i18n.cli_help")
    assert spec is not None, "Help needs a read-only locale bootstrap"
    return importlib.import_module("local_operator.i18n.cli_help")


@pytest.mark.parametrize(
    "payload, expected",
    [
        (b"values:\n  language: fr\n", "fr"),
        (None, "es"),
        (b"values: [", "es"),
        (b"- not-a-mapping\n", "es"),
        (b"values:\n  language: 7\n", "es"),
        (b"values: []\n", "es"),
        (b"\xff\xfe", "es"),
    ],
)
def test_bootstrap_never_repairs_or_activates(tmp_path, monkeypatch, payload, expected):
    helper = _bootstrap()
    path = tmp_path / "config.yml"
    if payload is not None:
        path.write_bytes(payload)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_LANG", "es")
    monkeypatch.delenv("LOP_I18N", raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("Help must not construct ConfigManager or read implicit config")

    monkeypatch.setattr(config.ConfigManager, "__init__", forbidden)
    monkeypatch.setattr(resolve, "config_value", forbidden)
    previous = text.active_locale()
    assert helper.help_locale() == expected
    assert text.active_locale() == previous
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@contextlib.contextmanager
def _without_slow_gc_telemetry():
    """Keep process-global slow-GC telemetry out of captured stderr for a window.

    Earlier tests on the same pytest worker boot server/runtime/relay/mobile
    processes whose startup calls ``gc_policy.freeze_startup_heap()`` (which
    calls ``tune_serve_gc``), leaving ``_slow_gc_callback`` in process-global
    ``gc.callbacks`` for the REST of the worker process. On a large test heap a
    full ``gc.collect()`` routinely takes >250 ms (SLOW_GC_PAUSE_MS), and
    ``record_locale`` below runs a test-owned ``gc.collect()`` *after* ``cli.main()``
    has pointed root logging's stderr handler at ``capsys``. Without this guard,
    that leaked process-telemetry callback logs "slow GC pause" straight into
    ``output.err`` (merge-gate run 52635951168, 3/3 attempts on shard 3).

    This silences ONLY that process-telemetry callback -- never ``cli.main()``,
    never ``help_locale``, and never any other logger. Pre-drain of leaked Tasks
    still runs BEFORE ``cli.main()`` while logging routes to pytest, and every
    record emitted by the entrypoint still lands in ``output.err`` and fails
    ``assert output.out and not output.err``.
    """

    original_callbacks = list(gc.callbacks)
    original_starts = list(gc_policy._gc_starts)
    original_slow_pause_ms = gc_policy._slow_pause_ms
    gc.callbacks[:] = [cb for cb in gc.callbacks if cb is not gc_policy._slow_gc_callback]
    gc_policy._gc_starts.clear()
    # A >=1 s GC pause before this window (on a large CI worker heap) queues
    # the asynchronous ``gc-heap-histogram`` walk on the persistent worker
    # thread. Wait for any pending/in-flight walk to finish emitting its
    # warning before ``cli.main`` redirects root logging onto ``capsys`` stderr.
    gc_policy.wait_for_heap_histogram(timeout=5.0)
    try:
        yield
    finally:
        # Restore the exact original callback list in order without clobbering
        # unrelated callbacks concurrently added during the window.
        extra = [
            cb
            for cb in gc.callbacks
            if cb is not gc_policy._slow_gc_callback
            and not any(cb is orig for orig in original_callbacks)
        ]
        gc.callbacks[:] = list(original_callbacks) + extra
        gc_policy._gc_starts[:] = original_starts
        gc_policy._slow_pause_ms = original_slow_pause_ms


def _run_real_entrypoint(
    tmp_path, monkeypatch, capsys, payload, expected, argv, *, gc_in_main=False
):
    helper = _bootstrap()
    from local_operator import cli

    path = tmp_path / "config.yml"
    path.write_bytes(payload)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_LANG", "es")
    monkeypatch.delenv("LOP_I18N", raising=False)
    monkeypatch.setattr(sys, "argv", ["lop", *argv])

    def forbidden(*args, **kwargs):
        pytest.fail("argparse exit must precede normal config/credential startup")

    monkeypatch.setattr(config.ConfigManager, "__init__", forbidden)
    monkeypatch.setattr(resolve, "config_value", forbidden)
    actual_resolve = helper.help_locale
    resolved = []

    def record_locale():
        if gc_in_main:
            # Models the collector firing at an arbitrary allocation inside the
            # entrypoint, which is when CPython finalises whatever garbage is
            # still waiting from earlier tests.
            gc.collect()
        locale = actual_resolve()
        resolved.append(locale)
        return locale

    monkeypatch.setattr(helper, "help_locale", record_locale)
    previous = text.active_locale()
    # cli.main() replaces the root logger's handlers with a stderr StreamHandler
    # (configure_cli_logging) whose stream is capsys's buffer for this test. A
    # coroutine/Task leaked by an EARLIER test (e.g. a pending Session
    # "persist-subagent-roster" task) is only finalised when the collector next
    # runs, and asyncio reports that through the root logger: collected before
    # main() it lands in pytest's own capture handlers, collected after it lands
    # in the captured stderr this test asserts is empty. Drain that garbage now,
    # while logging still routes to pytest, so the assertion below sees only what
    # the entrypoint itself wrote. Nothing is silenced: a record the entrypoint
    # emits still fails the test.
    with _without_slow_gc_telemetry():
        gc.collect()
        with pytest.raises(SystemExit) as result:
            cli.main()
        assert result.value.code == 0
        output = capsys.readouterr()
    assert output.out and not output.err
    if argv == ["--version"]:
        # Bare ``lop --version`` fast-paths before parser construction and
        # locale resolution: version output (``v<X.Y.Z>``) is locale-independent
        # and avoids touching config/YAML/argparse entirely.
        assert resolved == []
        assert output.out.startswith("v")
    else:
        assert resolved == [expected]
    assert text.active_locale() == previous
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == payload


@pytest.mark.parametrize(
    "payload, expected", [(b"values:\n  language: fr\n", "fr"), (b"\xff\xfe", "es")]
)
@pytest.mark.parametrize("argv", [["--help"], ["exec", "--help"], ["--version"]])
def test_real_entrypoint_exits_without_startup_side_effects(
    tmp_path, monkeypatch, capsys, payload, expected, argv
):
    _run_real_entrypoint(tmp_path, monkeypatch, capsys, payload, expected, argv)


@pytest.fixture
def leaked_pending_roster_task():
    """Leave a pending, unreachable-but-uncollected Task, as a prior test might.

    Mirrors CI 38630407658: ``Session._persist_subagent_roster`` scheduled as
    ``persist-subagent-roster`` on a loop that is then closed, so its finalisation
    logs "Task was destroyed but it is pending!". Cyclic so only ``gc.collect()``
    frees it, and the collector is held off until the test decides when it runs.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    loop = asyncio.new_event_loop()

    async def roster():
        await asyncio.sleep(3600)

    task = loop.create_task(roster(), name="persist-subagent-roster")
    loop.run_until_complete(asyncio.sleep(0))
    holder: dict[str, object] = {"task": task}
    holder["self"] = holder
    del task, holder
    loop.close()
    try:
        yield
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


def test_real_entrypoint_stderr_is_not_polluted_by_prior_tests_garbage(
    tmp_path, monkeypatch, capsys, leaked_pending_roster_task
):
    _run_real_entrypoint(
        tmp_path,
        monkeypatch,
        capsys,
        b"values:\n  language: fr\n",
        "fr",
        ["--help"],
        gc_in_main=True,
    )


def _restore_gc_state(original_callbacks, original_thresholds) -> None:
    """Remove test-tuned GC state and restore exact prior callbacks/thresholds."""
    gc_policy.reset_for_tests()
    gc.callbacks[:] = list(original_callbacks)
    gc.set_threshold(*original_thresholds)


def test_real_entrypoint_isolates_leaked_slow_gc_telemetry_callback(
    tmp_path, monkeypatch, capsys, caplog
):
    """A leaked slow-GC callback with 0 ms threshold must not pollute stderr,
    while ``gc.collect()`` inside ``record_locale`` still actually runs."""

    original_callbacks = list(gc.callbacks)
    original_thresholds = gc.get_threshold()
    real_collect = gc.collect
    was_enabled = gc.isenabled()
    collections_in_window: list[int] = []
    in_window = False

    def counting_collect(*args, **kwargs):
        collected = real_collect(*args, **kwargs)
        if in_window:
            collections_in_window.append(collected)
        return collected

    # A worker can inherit a root or package logger handler pointing at a closed
    # capture stream. Give the 0 ms probe a fresh sink before even automatic
    # collections can warn, clearing any stale handlers on ancestor package
    # loggers so records propagate cleanly to root ``[caplog.handler]``.
    # cli.main() still replaces the root handler with its real stderr handler below.
    monkeypatch.setattr(logging.getLogger(), "handlers", [caplog.handler])
    for logger_name in ("local_operator", "local_operator.gc_policy"):
        pkg_logger = logging.getLogger(logger_name)
        if pkg_logger.handlers:
            monkeypatch.setattr(pkg_logger, "handlers", [])
    try:
        gc_policy.tune_serve_gc(force=True, slow_pause_ms=0.0)
        assert gc_policy._slow_gc_callback in gc.callbacks

        # Sanity-check the reproducer itself: outside the isolated window the
        # leaked callback DOES log a slow-GC warning on gc.collect() (0 ms
        # threshold guarantees every collection trips it).
        with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
            real_collect()
        assert any(
            "slow GC pause" in record.getMessage() for record in caplog.records
        ), "0 ms threshold callback must warn outside isolation"
        # Cold CLI imports can trigger automatic collections before the guard
        # starts. Drive only the explicit collections (pre-drain and inside
        # record_locale) so the zero-threshold probe measures the guard itself.
        gc.disable()
        # On a large CI worker heap, ``real_collect()`` above can take >=1 s
        # and queue ``gc-heap-histogram``; drain it before clearing caplog/capsys.
        gc_policy.wait_for_heap_histogram(timeout=5.0)
        caplog.clear()
        capsys.readouterr()

        monkeypatch.setattr(gc, "collect", counting_collect)
        in_window = True
        try:
            _run_real_entrypoint(
                tmp_path,
                monkeypatch,
                capsys,
                b"values:\n  language: fr\n",
                "fr",
                ["--help"],
                gc_in_main=True,
            )
        finally:
            in_window = False

        # Collections really ran inside record_locale during cli.main(), yet
        # the leaked process-telemetry callback produced zero warnings and
        # output.err stayed empty.
        assert collections_in_window, "expected gc.collect() inside record_locale"
        assert not [record for record in caplog.records if "slow GC pause" in record.getMessage()]
    finally:
        _restore_gc_state(original_callbacks, original_thresholds)
        if was_enabled:
            gc.enable()


def test_without_slow_gc_telemetry_joins_inflight_histogram_thread(monkeypatch):
    """An in-flight gc-heap-histogram walk must finish before the window yields."""

    finished = threading.Event()

    def _slow_walk(elapsed_ms: float, generation: object, tid: int) -> None:
        del elapsed_ms, generation, tid
        time.sleep(0.03)
        finished.set()

    gc_policy.reset_for_tests()
    try:
        monkeypatch.setenv(gc_policy.GC_HISTOGRAM_ENV, "1")
        gc_policy.tune_serve_gc(force=True, histogram_ms=1_000.0)
        monkeypatch.setattr(gc_policy, "_log_heap_histogram", _slow_walk)
        gc_policy._request_heap_histogram(1_200.0, 2, 1)
        with _without_slow_gc_telemetry():
            assert finished.is_set()
            assert gc_policy._histogram_request is None
            assert not gc_policy._histogram_active.is_set()
    finally:
        gc_policy.reset_for_tests()


def test_real_entrypoint_still_fails_when_entrypoint_emits_log_records(
    tmp_path, monkeypatch, capsys
):
    """Negative control for the guard: entrypoint/help log noise must still fail."""

    from local_operator.i18n import cli_help

    original_callbacks = list(gc.callbacks)
    original_thresholds = gc.get_threshold()
    try:
        gc_policy.tune_serve_gc(force=True, slow_pause_ms=0.0)
        original_help_locale = cli_help.help_locale

        def noisy_help_locale():
            logging.getLogger("local_operator.test_entrypoint").warning("entrypoint noise")
            return original_help_locale()

        # Patch before _run_real_entrypoint captures helper.help_locale.
        monkeypatch.setattr(cli_help, "help_locale", noisy_help_locale)
        with pytest.raises(AssertionError):
            _run_real_entrypoint(
                tmp_path,
                monkeypatch,
                capsys,
                b"values:\n  language: fr\n",
                "fr",
                ["--help"],
                gc_in_main=True,
            )
    finally:
        _restore_gc_state(original_callbacks, original_thresholds)


def test_bootstrap_kill_switch_and_eligibility(tmp_path, monkeypatch):
    helper = _bootstrap()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_LANG", "zh-CN")
    # Chinese ships since the security disposition, so the eligible tag wins.
    assert helper.help_locale() == "zh-CN"
    (tmp_path / "config.yml").write_text("values:\n  language: fr\n")
    monkeypatch.setenv("LOP_I18N", "0")
    assert helper.help_locale() == "en"


# Help follows the ELIGIBLE (shipped) set, never the prompt preference. Every
# shipped locale now renders help - `ur` on its relay.asks wave and `zh-CN` on
# its 2026-10-24 security disposition - so the `unknown` case is what keeps the
# two sets apart here: a tag that is recognisable but unshipped falls back to
# `en` rather than to itself.
@pytest.mark.parametrize(
    "tag, expected",
    [
        ("fr", "fr"),
        ("es", "es"),
        ("ru", "ru"),
        ("vi", "vi"),
        ("hi", "hi"),
        ("ur", "ur"),
        ("zh-CN", "zh-CN"),
        ("unknown", "en"),
    ],
)
def test_bootstrap_uses_eligible_not_prompt_preference(tmp_path, monkeypatch, tag, expected):
    helper = _bootstrap()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_I18N", raising=False)
    monkeypatch.setenv("LOP_LANG", tag)
    monkeypatch.setattr(resolve, "os_language", lambda **kwargs: None)
    assert helper.help_locale() == expected


def test_linux_os_chain_with_explicit_auto(tmp_path, monkeypatch):
    helper = _bootstrap()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_LANG", raising=False)
    monkeypatch.delenv("LOP_I18N", raising=False)
    monkeypatch.setenv("LC_ALL", "vi_VN.UTF-8")
    monkeypatch.setattr(resolve.platform, "system", lambda: "Linux")
    assert helper.help_locale() == "vi"


def test_schema_raw_icu_is_not_literal_text():
    with pytest.raises(runtime.MessageSyntaxError):
        runtime.parse_message("a JSON object {'required_sections': [...]}")


def test_twenty_generated_zero_argument_messages_and_english_fallback():
    _bootstrap()
    from local_operator.i18n import catalogues
    from local_operator.i18n.keys import cli_exec_help as keys

    source = catalogues.load_catalogue("en", NAMESPACE)
    functions = [f for _, f in inspect.getmembers(keys, inspect.isfunction)]
    # 21 since core #3832 added `exec --temporary` (``cli.exec_help.temporary``,
    # audited in every locale); the name keeps the slice's original twenty.
    assert len(source) == len(functions) == 21
    for function in functions:
        assert not inspect.signature(function).parameters
        message = function()
        assert message.params == {}
        for locale in locale_coverage.supported_targets():
            expected = locale_coverage.expected_message(
                locale, NAMESPACE, message.code, message.params
            )
            assert messages.render(message.code, message.params, locale=locale) == expected, locale
        assert messages.render(message.code, message.params, locale="unknown") == messages.render(
            message.code, message.params, locale="en"
        )
    assert "{'required_sections': [...]}" in keys.output_schema().envelope(locale="en")["text"]


def _help_calls():
    root = Path(__file__).resolve().parents[3]
    calls = []
    for rel, receiver in [("cli.py", "exec_parser"), ("exec_startup.py", None)]:
        tree = ast.parse((root / "local_operator" / rel).read_text())
        scope = (
            tree
            if receiver
            else next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "add_startup_arguments"
            )
        )
        for node in ast.walk(scope):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "add_argument":
                continue
            if receiver and (
                not isinstance(node.func.value, ast.Name) or node.func.value.id != receiver
            ):
                continue
            keyword = next((k for k in node.keywords if k.arg == "help"), None)
            if keyword is not None and not isinstance(keyword.value, ast.Attribute):
                calls.append(node)
    return calls


def test_extracted_sites_ratchet_without_activating_legacy_cli(i18n_check):
    # cli.py remains advisory: activating its 772 legacy literals would expand
    # CLI20 into a whole-CLI extraction. Scan only these existing sink calls
    # with the production scanner and prove a reintroduced literal is rejected.
    calls = _help_calls()
    # 21 since LO2 added `exec --saver`: the census counts the help call
    # SITES in `add_startup_arguments`, so a new flag moves it by one. 22 since
    # core #3832 added `exec --temporary`.
    assert len(calls) == 22
    source = "\n".join(ast.unparse(call) for call in calls)
    assert i18n_check.scan_source("local_operator/cli.py", source) == []
    next(k for k in calls[0].keywords if k.arg == "help").value = ast.Constant(
        "New uncatalogued help text"
    )
    counterfactual = "\n".join(ast.unparse(call) for call in calls)
    violations = i18n_check.scan_source("local_operator/cli.py", counterfactual)
    assert len(violations) == 1
    with pytest.raises(AssertionError):
        assert violations == [], "CLI20's new help site must fail the scoped ratchet"
    baseline = i18n_check.load_baseline(i18n_check.BASELINE)
    assert not i18n_check.in_enforced_scope("local_operator/cli.py", baseline["enforced"])
    # 772 -> 807 in the scanner-coverage change that taught the checker to fold
    # `+` and the ternary in argument position: the legacy CLI's own literal
    # count is unchanged, but the improved scanner now SEES more of it. The
    # pin moves with the detector, which is the point of pinning it here.
    #
    # 807 -> 746 in CLI tranche 1 (#2552), 746 -> 702 in help tranche 1
    # (#2558): the ceiling moves with each extraction tranche. Hard-coding it
    # here turned every later tranche into a stale-pin break, so the assertion
    # is now DERIVED (no slack: ceiling == live count) plus a never-rises bound
    # -- the pin's real meaning, without the chain.
    entries = i18n_check.load_allowlist(i18n_check.ALLOWLIST)
    # Scan only ``local_operator/cli.py`` rather than walking all 1,683 files
    # in ``REPO``: the assertion below only inspects ``local_operator/cli.py``.
    cli_source = (i18n_check.REPO / "local_operator/cli.py").read_text(encoding="utf-8")
    scanned = {"local_operator/cli.py": i18n_check.scan_source("local_operator/cli.py", cli_source)}
    live = i18n_check._counts(scanned, entries).get("local_operator/cli.py", 0)
    assert baseline["files"]["local_operator/cli.py"] == live, (
        baseline["files"]["local_operator/cli.py"],
        live,
    )
    assert live <= 702, live
    assert baseline["files"]["local_operator/exec_startup.py"] == 0


def test_standalone_startup_defaults_to_english_without_global_activation():
    _bootstrap()
    from local_operator.exec_startup import add_startup_arguments

    previous = text.active_locale()
    try:
        text.set_active_locale("fr")
        parser = argparse.ArgumentParser()
        add_startup_arguments(parser)
        assert "Attach a saved team" in parser.format_help()
        assert parser.parse_args([]).output_retries is None
        with pytest.raises(SystemExit) as error:
            parser.parse_args(["--goal", "goal", "--clear-goal"])
        assert error.value.code == 2
    finally:
        text.set_active_locale(previous)
