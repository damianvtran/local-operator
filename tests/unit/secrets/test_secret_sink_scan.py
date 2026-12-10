"""The pre-execution secret-sink scan: the rule table, the non-findings, refusal.

**What this file is for.** ``local_operator/harness/secret_sinks.py`` refuses a
bash call or eval cell in which a stored secret reaches a printing sink, before
any child process exists. Everything else in ``tests/unit/secrets`` guards
redaction — a value that has ALREADY been printed, masked on the way out. This
file guards the half that decides not to print, so it is written against the
same three things the module is: the rule table, the four required
non-findings, and the two tools that call it.

Two kinds of test live here deliberately:

* **Table-driven** — every entry in ``RULES.examples`` must fire its own rule and
  every entry in ``RULES.counterexamples`` must not. A rule whose examples stop
  firing fails here rather than drifting into dead policy, and a reviewer can
  read one rule's block and check it without holding the whole table.
* **Behavioural** — the refusal through ``execute_bash``/``execute_eval``, the
  sanctioned form working end to end against a real consumer with a real store,
  and the fail-closed boundary. A unit test that the helper returns its own
  verdict is not evidence that the leak path is closed.

The end-to-end cases run ``lop`` from a **PATH shim that points at this
worktree's own console script**, never the machine's global install: the global
one reads the operator's live store, and a test must never do that.
"""

from __future__ import annotations

import base64
import http.server
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

import pytest

from local_operator.harness.secret_sinks import (
    RULE_LABELS,
    RULES,
    refusal_text,
    scan_command,
    scan_python,
)
from local_operator.harness.types import AbortSignal, ToolContext, ToolResult
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools.eval import execute_eval
from local_operator.variables import VariableStore

#: A synthetic value. Nothing here is a real credential, and the shape is
#: deliberately unlike a token so a failure message cannot be mistaken for one.
_SYNTHETIC = "synthetic-sink-scan-value-9f2c41"
_SECRET_NAME = "SINK_SCAN_TEST_TOKEN"


def _scan(rule_label: str, text: str):  # type: ignore[no-untyped-def]
    spec = next(item for item in RULES if item.label == rule_label)
    return scan_python(text) if spec.lang == "python" else scan_command(text)


@pytest.mark.parametrize("rule_label", [item.label for item in RULES])
def test_every_rule_fires_its_examples_and_not_its_counterexamples(rule_label: str) -> None:
    """The table is the test corpus: one rule, read and checked on its own.

    ``consumer``-verdict rules are the allow half of the table and never appear
    in a finding (the allowance IS the absence of a refusal), so their examples
    assert "allowed and not this rule" instead of "this label fired".
    """
    spec = next(item for item in RULES if item.label == rule_label)
    for example in spec.examples:
        result = _scan(rule_label, example)
        labels = {finding.rule for finding in result.findings}
        if spec.verdict in ("printing", "unresolved"):
            assert spec.label in labels, f"{spec.label} did not fire on {example!r}: {result}"
        else:
            assert not result.refused, f"{spec.label} refused its own example {example!r}"
            assert spec.label not in labels
    for counterexample in spec.counterexamples:
        result = _scan(rule_label, counterexample)
        labels = {finding.rule for finding in result.findings}
        assert spec.label not in labels, f"{spec.label} fired on counterexample {counterexample!r}"


def test_the_table_has_unique_labels_and_the_code_only_uses_table_labels() -> None:
    """Bidirectional: no duplicate rule, and no label the code invents.

    ``_add`` resolves its label through ``rule(label)``, which raises on an
    unknown one — so a typo'd label would be a crash inside a tool call rather
    than a red test. Reading the literals out of the module source catches that
    at the source, and the reachability half (no rule is dead) is covered by
    :func:`test_every_rule_fires_its_examples_and_not_its_counterexamples`.
    """
    labels = [item.label for item in RULES]
    assert len(labels) == len(set(labels))
    source = (
        Path(__file__).resolve().parents[3] / "local_operator" / "harness" / "secret_sinks.py"
    ).read_text(encoding="utf-8")
    used = set(re.findall(r'_add\(\s*"([a-z0-9_.-]+)"', source))
    assert used, "no rule labels found in the module source — the guard is inert"
    assert (
        used <= RULE_LABELS
    ), f"labels used by the code but absent from RULES: {used - RULE_LABELS}"


# ---------------------------------------------------------------------------
# The four required non-findings
# ---------------------------------------------------------------------------


def test_non_finding_i_the_sanctioned_inline_use_is_allowed() -> None:
    """(i) `v=$(lop secret get X)` then a curl header / client argv.

    This is the form the guide recommends, and Case B's intent: the value
    crosses a pipe into the child and never enters the transcript. A guard that
    refused it would be worked around within a day.
    """
    allowed = [
        'v=$(lop secret get GITHUB_TOKEN); curl -H "Authorization: Bearer $v" https://x',
        'curl -H "Authorization: Bearer $(lop secret get GITHUB_TOKEN)" https://x',
        'v=$(lop secret get GITHUB_TOKEN); docker login --username u --password-stdin <<< "$v"',
        'v=$(lop secret get GITHUB_TOKEN); gcloud auth activate-service-account --key-file "$v"',
    ]
    for command in allowed:
        result = scan_command(command)
        assert result.verdict == "consumer", (command, result)
        assert not result.refused


def test_a_copy_of_a_written_value_carries_the_read_rule_with_it() -> None:
    """`cp f g; cat g` is the same leak one path later.

    The read rule tracks the *value*, not one filename: a copy does not print
    anything, but it is what would make a targeted read rule trivial to walk
    around.
    """
    refused = scan_command(
        "lop secret get GITHUB_TOKEN > /tmp/tok; cp /tmp/tok /tmp/copy; cat /tmp/copy"
    )
    assert refused.refused
    assert refused.findings[0].rule == "shell.read-of-secret-file-path"
    # ... and the copy alone is still the guide-sanctioned contained form.
    assert not scan_command("lop secret get GITHUB_TOKEN > /tmp/tok; cp /tmp/tok /tmp/copy").refused


def test_non_finding_ii_length_only_is_allowed() -> None:
    """(ii) `${#VAR}` and `lop secret get X | wc -c` — a length is not a value.

    ``handlers._set`` prints ``len(value)`` on purpose ("reveals nothing"), and
    this is the same claim: the pipeline ends in a sink that cannot return the
    bytes.
    """
    allowed = [
        "lop secret get GITHUB_TOKEN | wc -c",
        "lop secret get GITHUB_TOKEN | wc -m",
        "lop secret get GITHUB_TOKEN | shasum -a 256",
        'v=$(lop secret get GITHUB_TOKEN); echo "${#v}"',
        "v=$(lop secret get GITHUB_TOKEN); printf '%s' \"$v\" | wc -c",
    ]
    for command in allowed:
        assert not scan_command(command).refused, command


def test_non_finding_iii_the_value_free_verbs_are_not_sources() -> None:
    """(iii) `lop secret list`, `get --help`, `describe` — no value exists.

    `list` never decrypts a value (there is no flag that prints one), `--help`
    short-circuits before the handler, and `describe` answers with metadata. So
    there is nothing to refuse, and refusing would train the model away from the
    surfaces that exist to replace reading a value.
    """
    for command in (
        "lop secret list",
        "lop secret list --json",
        "lop secret get --help",
        "lop secret describe GITHUB_TOKEN",
        "lop secret status",
    ):
        result = scan_command(command)
        assert result.verdict == "none", (command, result)
        assert not result.sources


def test_non_finding_iv_a_heredoc_that_only_writes_the_pattern_is_not_flagged() -> None:
    """(iv) Case B's literal shape: a heredoc WRITING a script that contains it.

    The discriminating test, and the reason the module tokenizes instead of
    matching: the pattern is in a REGION, and a quoted here-doc body is literal
    — nothing there is executed, nothing is printed. The unquoted spelling is
    the same write with a real expansion, whose bytes go to the file rather than
    to this result; both must stay unflagged, and both are asserted because a
    pattern match gets the quoted one right by luck and the unquoted one wrong.
    """
    quoted = (
        "cat > /tmp/probe.sh <<'EOF'\n"
        'ADMIN_API_KEY="$(lop secret get MINERVA_API_KEY_DEV)"\n'
        "EOF"
    )
    unquoted = (
        "cat > /tmp/probe.sh <<EOF\n"
        'ADMIN_API_KEY="$(lop secret get MINERVA_API_KEY_DEV)"\n'
        "EOF"
    )
    for command in (quoted, unquoted):
        result = scan_command(command)
        assert not result.refused, (command, result)
    assert scan_command(quoted).verdict == "none", "a literal region is not a source"
    assert scan_command(quoted).sources == ()
    # The same pattern WITHOUT the file target is a different command: `cat`
    # prints the expanded body, so the rule must still fire there.
    assert scan_command("cat <<EOF\n$(lop secret get X)\nEOF").verdict == "printing"


def test_a_refused_printing_form_stays_refused_however_it_is_respelled() -> None:
    """The incident's aggravating act was a re-spelling to defeat the mask.

    ``rev``, ``base64``, a substring, a different quoting, a here-string: the
    rule keys on the flow, so none of them launders it. This is the property
    that makes the guard a guard rather than a filter with a longer word list,
    and it is asserted on the re-spellings the incident used.
    """
    respellings = [
        'v=$(lop secret get GITHUB_TOKEN); echo "$v" | rev',
        'v=$(lop secret get GITHUB_TOKEN); base64 <<< "$v"',
        'v=$(lop secret get GITHUB_TOKEN); echo "$v" | tr -d "-"',
        'v=$(lop secret get GITHUB_TOKEN); echo "${v:0:8}"',
        'v=$(lop secret get GITHUB_TOKEN); printf %s "$v"',
        "lop secret get GITHUB_TOKEN | rev",
        'echo "$(lop secret get GITHUB_TOKEN | rev)"',
        'v=$(lop secret get GITHUB_TOKEN); od -c <<< "$v"',
    ]
    for command in respellings:
        result = scan_command(command)
        assert result.refused, f"a re-spelling evaded the scan: {command!r} -> {result.verdict}"


def test_an_ordinary_command_is_never_touched() -> None:
    """The blast radius is exactly the set of commands that fetch a secret.

    A scan that can refuse a build, a test run or a process listing for a lexing
    fault would be turned off; a guard nobody leaves on protects nothing. The
    `ps`, `set -x` and `grep` cases here are the ones a wider rule WOULD have
    caught.
    """
    ordinary = [
        "ls -la /tmp",
        "python -m pytest -q",
        "terraform apply -auto-approve",
        "ps -ef | grep python",
        "set -x; make build",
        "sh -c 'echo hello'",
        "grep -rn 'lop secret get' docs/",
        "awk '{print $1}' /var/log/system.log",
        'v=$(date); echo "$v"',
        'for f in *.py; do wc -c "$f"; done',
    ]
    for command in ordinary:
        result = scan_command(command)
        assert result.verdict == "none", (command, result)


def test_the_prefilter_is_sound_about_which_text_can_hold_a_source() -> None:
    """The prefilter is what keeps the scan off ordinary commands, so it is
    asserted rather than assumed: text it rejects cannot produce a value, and the
    quoting-piece spelling (`lop sec"ret" get X`) is exactly why it cannot key on
    the literal phrase alone.
    """
    from local_operator.harness.secret_sinks import may_carry_a_shell_source

    assert not may_carry_a_shell_source("ls -la /tmp")
    assert not may_carry_a_shell_source("make build")
    assert not may_carry_a_shell_source("terraform apply -auto-approve")
    assert may_carry_a_shell_source("lop secret get NAME")
    assert may_carry_a_shell_source('echo "$(lop secret get NAME)"')
    assert may_carry_a_shell_source('lop sec"ret" get NAME')


def test_fail_closed_at_the_source_boundary_only() -> None:
    """Unparseable text refuses ONLY when a source could really be in it.

    A false refusal costs one re-spelling (the message hands over the accepted
    form); a false allow is a credential in the transcript, which nothing
    undoes. That asymmetry justifies the fail-closed half — and the condition
    that bounds it: no source, no refusal, so an ordinary broken command is
    nobody's business but the shell's.
    """
    assert scan_command('echo "$(lop secret get GITHUB_TOKEN)').verdict == "unresolved"
    assert scan_command("cat <<EOF\n$(lop secret get GITHUB_TOKEN)\n").verdict == "unresolved"
    assert scan_command("echo 'unterminated and no secret here").verdict == "none"
    assert scan_python('token = secrets["GITHUB_TOKEN"]\nprint(token').verdict == "unresolved"
    assert scan_python("x = 1\nprint(x").verdict == "none"


def test_the_scanner_never_raises_on_hostile_text() -> None:
    """Every prefix of a real command, plus junk: a refusal, never a traceback.

    A scan on the tool path that can raise turns one malformed command into a
    broken tool call, and the model cannot tell that from a refusal it should
    act on.
    """
    sample = (
        "v=$(lop secret get 'X'); cat <<'EOF' > /tmp/f\n$(lop secret get X)\nEOF\n"
        'if [ -n "$v" ]; then echo "$v" | rev; fi; ps -ef & set -x'
    )
    junk = ["", "\\", "$(", "`", "<<EOF", "'", '"', "\x00\x01", "a" * 5000, "$((" * 40]
    for command in [sample[:index] for index in range(len(sample) + 1)] + junk:
        result = scan_command(command)  # must not raise
        assert result.verdict in ("consumer", "printing", "none", "unresolved")
        if result.refused:
            assert result.findings
            assert result.findings[0].rewrite


def test_the_module_imports_nothing_from_the_package() -> None:
    """It sits on the tool path, so it must be stdlib-only and cheap to import.

    Same reason ``secrets/cli.py`` keeps the crypto stack off the CLI's path,
    and the same thing ``tests/unit/test_import_graph.py`` pins for the startup
    graph: one module-level import here costs every bash call in every session.
    """
    probe = (
        "import json, importlib, sys\n"
        "importlib.import_module(sys.argv[1])\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe, "local_operator.harness.secret_sinks"],
        capture_output=True,
        text=True,
        cwd=str(Path.cwd()),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert not any(name.startswith("local_operator.secrets") for name in loaded), [
        name for name in loaded if name.startswith("local_operator.secrets")
    ]
    for heavy in ("sqlite3", "cryptography", "pydantic", "asyncio", "httpx", "requests"):
        assert heavy not in loaded, (heavy, [name for name in loaded if heavy in name])


# ---------------------------------------------------------------------------
# The refusal through the tools
# ---------------------------------------------------------------------------


def _context(tmp_path: Path) -> ToolContext:
    return ToolContext(cwd=str(tmp_path), variables=VariableStore(cwd=str(tmp_path)))


def _unmasked_context(tmp_path: Path) -> ToolContext:
    """A context with NO session variable store, so no live redaction chain.

    The refusal tests below pin what happens where the output mask cannot be
    vouched for (a bare embedder's context): every print of a stored value is
    refused before the child runs. Where the chain IS live (:func:`_context`), a
    verbatim print runs masked with a steer instead — the twin tests under
    "Warn, not refuse" pin that half.
    """
    return ToolContext(cwd=str(tmp_path))


@pytest.mark.asyncio
async def test_execute_bash_refuses_a_printing_command_before_anything_runs(
    tmp_path: Path,
) -> None:
    """The gate: an error result naming rule, span and rewrite — and no side effect.

    The marker file is the point. A refusal that returned the message after the
    child had already run would leave the value in the transcript, so the test
    asserts the command did NOT execute rather than that the message is present.
    """
    marker = tmp_path / "ran"
    command = f'v=$(lop secret get GITHUB_TOKEN); echo "$v"; touch {marker}'
    result = await builtin.execute_bash(
        "bash-sink", {"command": command}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    assert result.is_error
    text = "".join(str(getattr(part, "text", "")) for part in result.content)
    assert "shell.print-of-source" in text
    assert "secret: GITHUB_TOKEN" in text
    assert "curl -H" in text, "the rewrite must be in the message"
    assert "guide://credentials" in text
    assert not marker.exists(), "the command ran anyway — the refusal was not pre-execution"


@pytest.mark.asyncio
async def test_a_session_credential_is_out_of_the_scan_s_blast_radius(tmp_path: Path) -> None:
    """Documented BOUNDARY, not an oversight: this scan's source is the store.

    ``echo $NAME`` for a credential the harness injected into the child really
    does put a value in this result, and the design doc's source list includes
    that namespace — but the delegation ruled the gate condition to be
    "text that fetches from ``lop secret``", and the wider rule is not free: it
    refuses the command two existing defences measure
    (``test_bash_injects_session_credentials_and_redacts_them_from_output``,
    whose subject is the mask, and the R1 fd-2 crash tail). This test pins the
    boundary so a later change that widens it has to come here and say so — and
    asserts the existing mask still does its job in the meantime.
    """

    class _CredentialStore(VariableStore):
        """A real store holding one injected credential, as a proxied session has."""

        def credential_env(self) -> dict[str, str]:
            return {"SESSION_TOKEN": _SYNTHETIC}

    assert scan_command('printf %s "$SESSION_TOKEN"').verdict == "none"
    context = ToolContext(cwd=str(tmp_path), variables=_CredentialStore(cwd=str(tmp_path)))
    result = await builtin.execute_bash(
        "bash-inline", {"command": 'printf %s "$SESSION_TOKEN"'}, AbortSignal(), None, context
    )
    assert not result.is_error, result.text
    assert _SYNTHETIC not in result.text, "the mask must still scrub an echoed credential"
    assert "[redacted]" in result.text


@pytest.mark.asyncio
async def test_execute_eval_refuses_a_printing_cell_before_the_kernel_sees_it(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "ran"
    code = f'open("{marker}", "w").write("ran")\nprint(secrets["{_SECRET_NAME}"])'
    result = await execute_eval(
        "eval-sink", {"code": code}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    assert result.is_error
    text = "".join(str(getattr(part, "text", "")) for part in result.content)
    assert "python.print-of-source" in text
    assert not marker.exists(), "the cell ran anyway — the refusal was not pre-execution"


@pytest.mark.asyncio
async def test_execute_eval_still_runs_a_consuming_cell(tmp_path: Path) -> None:
    """The refusal must not have become a ban on retrieving a value at all."""
    code = 'blob = "not-a-secret"\nprint(len(blob))'
    context = _context(tmp_path)
    try:
        result = await execute_eval("eval-ok", {"code": code}, AbortSignal(), None, context)
    finally:
        # This is the one test here whose cell RUNS, so it leaves a live worker in
        # the process-global ``eval._KERNELS``, and that worker's subprocess
        # transport is bound to THIS test's event loop. Left behind, the next
        # test in the same xdist worker that reaps the registry (e.g.
        # ``test_owner_audit_model_reach``'s ``clean_kernels``) awaits that
        # transport from its own loop and errors at teardown with "got Future
        # attached to a different loop". CI hit that 2 of 2 times on PR #3076,
        # whose new files re-dealt the shards so the two shared a worker. Reap it
        # here, on the loop that owns it.
        kernel = eval_tool._KERNELS.pop(eval_tool._session_key(context), None)
        if kernel is not None:
            await eval_tool._close_kernel(kernel)
    assert not result.is_error


# ---------------------------------------------------------------------------
# End to end: a real store, a real consumer
# ---------------------------------------------------------------------------


def _worktree_lop() -> Path:
    """This worktree's own console script — never the machine's global install."""
    candidate = Path(sys.executable).parent / "lop"
    if not candidate.exists():  # pragma: no cover - a venv without console scripts
        pytest.skip("no `lop` console script beside the test interpreter")
    return candidate


class _AuthEchoHandler(http.server.BaseHTTPRequestHandler):
    """Answers `authorized` only for the exact bearer this test stored."""

    expected: str = ""

    def do_GET(self) -> None:  # noqa: N802 - http.server's spelling
        header = self.headers.get("Authorization", "")
        ok = header == f"Bearer {self.expected}"
        body = b"authorized\n" if ok else b"unauthorized\n"
        self.send_response(200 if ok else 403)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the request log; http.server's own signature is positional."""
        return


@pytest.fixture
def local_authorizer() -> Iterator[str]:
    """A localhost endpoint that verifies the header and never echoes it."""
    handler = type("_Handler", (_AuthEchoHandler,), {"expected": _SYNTHETIC})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _isolated_cli_env(home: Path, config_dir: Path) -> dict[str, str]:
    """Return a subprocess env redirecting both HOME and CONFIG_DIR_ENV."""
    env = os.environ.copy()
    env["HOME"] = str(home)
    env[CONFIG_DIR_ENV] = str(config_dir)
    if os.name == "nt":
        env["USERPROFILE"] = str(home)
    return env


def _stop_template_broker(config_root: Path) -> None:
    """Reap any secret broker spawned while seeding a module-scoped template store.

    ``lop secret list`` starts a broker daemon for its config dir, and a
    module-scoped ``tmp_path_factory`` directory sits outside any individual
    test's ``tmp_path`` so the per-test sweep does not stop it. Reaping it here
    keeps the module template daemon-free before any test runs.
    """
    if os.name == "nt":
        return
    from local_operator.secrets import client
    from local_operator.secrets.keys import secrets_dir
    from local_operator.secrets.protocol import _runtime_fallback_dir, socket_path

    try:
        status = client.broker_status(config_root) if socket_path(config_root).exists() else None
    except Exception:  # noqa: BLE001 - best-effort cleanup
        status = None
    if status is not None:
        pid = status.get("pid")
        if isinstance(pid, int) and pid > 0 and pid != os.getpid():
            with suppress(OSError):
                os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    if client.broker_status(config_root) is None:
                        break
                except Exception:  # noqa: BLE001
                    break
                time.sleep(0.05)
    with suppress(Exception):
        shutil.rmtree(_runtime_fallback_dir(secrets_dir(config_root)), ignore_errors=True)


def _copy_store_template(
    template_config: Path, config_root: Path, *, overwrite: bool = False
) -> None:
    """Clone a CLI-seeded secret store into a test's isolated ``config_root``.

    Every test still operates on its own writable copy under ``config_root`` so
    mutations (such as ``secret update``) stay strictly isolated, while seeding
    the base store through the real ``lop`` CLI once per module instead of
    hundreds of times across parametrized cases. Only regular store files (never
    broker sockets or locks) are copied.
    """
    src = template_config / "secrets"
    dst = config_root / "secrets"
    if dst.exists():
        if not overwrite:
            return
        shutil.rmtree(dst)
    dst.mkdir(mode=0o700, exist_ok=True)
    for child in src.iterdir():
        if (
            not child.is_file()
            or child.name.startswith("broker")
            or child.suffix in {".sock", ".lock"}
        ):
            continue
        target = dst / child.name
        shutil.copy2(child, target)
        if os.name != "nt":
            os.chmod(target, 0o600)
    if os.name != "nt":
        os.chmod(dst, 0o700)


@pytest.fixture(scope="module")
def _stored_secret_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seed ``_SECRET_NAME`` once per module through the REAL CLI."""
    base = tmp_path_factory.mktemp("sink-scan-stored-secret")
    home = base / "home"
    root = base / "config"
    home.mkdir()
    root.mkdir()
    env = _isolated_cli_env(home, root)
    try:
        proc = subprocess.run(
            [str(_worktree_lop()), "secret", "set", _SECRET_NAME],
            input=_SYNTHETIC.encode(),
            capture_output=True,
            cwd=str(root),
            env=env,
        )
        assert proc.returncode == 0, proc.stderr.decode()[-2000:]
        listing = subprocess.run(
            [str(_worktree_lop()), "secret", "list"],
            capture_output=True,
            cwd=str(root),
            env=env,
        )
        assert _SECRET_NAME in listing.stdout.decode(), listing.stderr.decode()[-2000:]
        assert (root / "secrets" / "store.db").is_file(), "template store escaped the sandbox"
        assert (root / "secrets" / "master.key").is_file(), "template key escaped the sandbox"
    finally:
        _stop_template_broker(root)
    return root


@pytest.fixture
def stored_secret(config_root: Path, _stored_secret_template: Path) -> str:
    """Clone the CLI-seeded synthetic store into this test's isolated ``config_root``."""
    _copy_store_template(_stored_secret_template, config_root)
    return _SECRET_NAME


@pytest.fixture
def shimmed_path(config_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put this worktree's `lop` first on the child's PATH."""
    shim = config_root / "bin"
    shim.mkdir(exist_ok=True)
    link = shim / "lop"
    if not link.exists():
        link.symlink_to(_worktree_lop())
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.asyncio
async def test_the_sanctioned_form_still_works_end_to_end(
    tmp_path: Path, config_root: Path, local_authorizer: str, stored_secret: str, shimmed_path: None
) -> None:
    """Real store, real CLI, real consumer, real header — and no value in the result.

    The endpoint answers from the header it received, so a 200 proves the value
    arrived intact; it answers with a WORD rather than echoing the header, so a
    pass cannot be an artefact of redaction hiding the very leak under test.
    """
    commands = [
        f"v=$(lop secret get {_SECRET_NAME}); "
        f'curl -s -H "Authorization: Bearer $v" {local_authorizer}',
        f'curl -s -H "Authorization: Bearer $(lop secret get {_SECRET_NAME})" '
        f"{local_authorizer}",
    ]
    for command in commands:
        result = await builtin.execute_bash(
            "bash-e2e-ok", {"command": command}, AbortSignal(), None, _context(tmp_path)
        )
        text = "".join(str(getattr(part, "text", "")) for part in result.content)
        assert not result.is_error, text
        assert "authorized" in text and "unauthorized" not in text, text
        assert _SYNTHETIC not in text, "the value reached the tool result"


@pytest.mark.asyncio
async def test_the_length_only_form_works_end_to_end(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """`lop secret get NAME | wc -c` prints the length and nothing else."""
    result = await builtin.execute_bash(
        "bash-e2e-len",
        {"command": f"lop secret get {_SECRET_NAME} | wc -c"},
        AbortSignal(),
        None,
        _context(tmp_path),
    )
    text = "".join(str(getattr(part, "text", "")) for part in result.content)
    assert not result.is_error, text
    assert _SYNTHETIC not in text
    assert str(len(_SYNTHETIC)) in text, text


@pytest.mark.asyncio
async def test_the_incident_shape_is_refused_through_the_real_tool(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """Case A, verbatim: the loop that leaked, refused with the rewrite.

    Reproduced as the incident wrote it — a loop over names, a substitution into
    a variable, and an `echo` per name — and asserted against the refusal text
    rather than a helper's verdict.
    """
    marker = tmp_path / "ran"
    command = (
        f'for k in {_SECRET_NAME} MISSING_NAME; do v=$(lop secret get "$k") '
        f'&& echo "$k = $v" || echo "$k = MISSING"; done; touch {marker}'
    )
    result = await builtin.execute_bash(
        "bash-e2e-incident", {"command": command}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    text = "".join(str(getattr(part, "text", "")) for part in result.content)
    assert result.is_error, text
    assert "shell.print-of-source" in text, text
    assert "do:" in text, "the rewrite must be present"
    assert not marker.exists(), "the loop ran anyway"
    assert _SYNTHETIC not in text


@pytest.mark.asyncio
async def test_case_b_heredoc_runs_and_writes_the_literal_pattern(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The false positive the design must not reintroduce: it RUNS, unrefused.

    A quoted here-doc body is literal, so the file it writes contains the
    spelling and the tool result contains neither the value nor a refusal —
    which is what an agent writing a script expects.
    """
    target = tmp_path / "probe.sh"
    command = (
        f"cat > {target} <<'EOF'\n"
        f'ADMIN_API_KEY="$(lop secret get {_SECRET_NAME})"\n'
        "EOF\n"
        f"wc -c < {target}"
    )
    result = await builtin.execute_bash(
        "bash-e2e-heredoc", {"command": command}, AbortSignal(), None, _context(tmp_path)
    )
    text = "".join(str(getattr(part, "text", "")) for part in result.content)
    assert not result.is_error, text
    written = target.read_text()
    assert f"$(lop secret get {_SECRET_NAME})" in written, "the literal was not written"
    assert _SYNTHETIC not in written
    assert _SYNTHETIC not in text


def test_refusal_text_names_rule_span_and_rewrite() -> None:
    """The message is the interface the model has to act on."""
    command = 'v=$(lop secret get GITHUB_TOKEN); echo "$v"'
    result = scan_command(command)
    message = refusal_text(result, text=command, tool_name="bash")
    assert "shell.print-of-source" in message
    assert "span " in message and "of the command" in message
    assert "GITHUB_TOKEN" in message
    assert "^" in message, "the offending span must be marked"
    assert "curl -H" in message


# ---------------------------------------------------------------------------
# Remediation round 1 — one test per finding, because each was a hypothesis the
# suite could not falsify before (the table carried no backtick, no `export`ed
# value, no `read`, and no derived-value print).
# ---------------------------------------------------------------------------


def _result_text(result: object) -> str:
    """The text of a tool result, spelled once because three tests read it."""
    parts = getattr(result, "content", ())
    return "".join(str(getattr(part, "text", "")) for part in parts)


def test_r1_1_a_backtick_substitution_is_a_substitution_not_a_word_break() -> None:
    """The POSIX spelling of `$( )` is the same flow, and was invisible.

    ``echo "`+backtick+`lop secret get X`+backtick+`"`` answered `none` while the
    child ran and the RAW value landed in the tool result — the incident's harm,
    in a spelling no rule example named, which is how it stayed green.
    """
    refused = [
        'echo "`lop secret get GITHUB_TOKEN`"',
        'v="`lop secret get GITHUB_TOKEN`"; echo "$v"',
        "echo `lop secret get GITHUB_TOKEN`",
        "sh -c 'echo `lop secret get GITHUB_TOKEN`'",
        'echo "`lop secret get GITHUB_TOKEN | rev`"',
        'cat "`lop secret get GITHUB_TOKEN`"',
    ]
    for command in refused:
        result = scan_command(command)
        assert result.refused, f"a backtick evaded the scan: {command!r} -> {result.verdict}"
        assert result.findings, command
        assert result.findings[0].rewrite
    # The same spelling with nothing to fetch is still nobody's business.
    assert scan_command("echo `date`").verdict == "none"
    assert scan_command("echo `hostname` | rev").verdict == "none"


@pytest.mark.asyncio
async def test_r1_1_the_backtick_leak_is_refused_before_the_child_runs(tmp_path: Path) -> None:
    """R1-1 through the real tool, with a marker proving nothing executed."""
    marker = tmp_path / "ran"
    command = f'echo "`lop secret get GITHUB_TOKEN`"; touch {marker}'
    result = await builtin.execute_bash(
        "bash-backtick", {"command": command}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    assert result.is_error
    text = _result_text(result)
    assert "shell.print-of-source" in text
    # The lex fault must not be "empty word" any more: the call lexes.
    assert "unresolved" not in text
    assert not marker.exists(), "the child ran anyway — the refusal was not pre-execution"


def test_r1_2_an_exported_value_is_refused_at_any_dump_of_the_environment() -> None:
    """`export V=$(…); printenv V` handed back the raw value (R1-2).

    None of these puts the value in a printer's argv, which is exactly why the
    emitter rule could not see them: the printer is `printenv`, `env` or `set`,
    and the operand is the environment.
    """
    refused = [
        "export V=$(lop secret get GITHUB_TOKEN); printenv V",
        "V=$(lop secret get GITHUB_TOKEN); export V; env | grep V=",
        "declare -x V=$(lop secret get GITHUB_TOKEN); printenv",
        "export V=$(lop secret get GITHUB_TOKEN); env",
        "V=$(lop secret get GITHUB_TOKEN); set | grep V=",
        "export V=$(lop secret get GITHUB_TOKEN); export",
        "export V=$(lop secret get GITHUB_TOKEN); declare -p V",
        "export V=$(lop secret get GITHUB_TOKEN); export -p",
    ]
    for command in refused:
        result = scan_command(command)
        assert result.refused, f"{command!r} -> {result.verdict}"
        assert "shell.environment-dump-of-source" in {item.rule for item in result.findings}
    allowed = [
        # A dumper with a real operand is a consumer handing the value on.
        'v=$(lop secret get GITHUB_TOKEN); env V="$v" some-client --flag',
        "printenv PATH",
        "printenv HOME",
        "set -e",
        "env",
        "export MY_FLAG=1",
        # `declare` without `-x` binds and does not export (R2-4): printenv
        # prints nothing, so this is not a dump of the value.
        "declare V=$(lop secret get GITHUB_TOKEN); printenv",
        # `declare -x V` marks a variable for export and prints nothing.
        "V=$(lop secret get GITHUB_TOKEN); declare -x V",
    ]
    for command in allowed:
        assert not scan_command(command).refused, command


def test_r1_3_a_value_read_by_the_read_builtin_is_tainted() -> None:
    """`read -r l < <(lop secret get X)` binds with no `=` anywhere (R1-3)."""
    result = scan_command('read -r l < <(lop secret get GITHUB_TOKEN); echo "$l"')
    assert result.refused
    assert result.findings[0].rule == "shell.print-of-source"
    # A `read` from an ordinary source is untouched.
    assert not scan_command('read -r line < /etc/hosts; echo "$line"').refused
    # ... and so is a `read` that never sees the value.
    assert scan_command('v=$(lop secret get GITHUB_TOKEN); read -r x <<< "$v"; echo "$x"').refused


def test_r1_4_an_apostrophe_in_an_unquoted_heredoc_body_is_not_a_lex_fault() -> None:
    """A body is data with expansion, not shell text (R1-4).

    Lexing it as a command list made `It's fine` an unterminated quote, refused
    a call that lexes, and diagnosed it with the wrong span. The refusal it
    produced was also not the one the fail-closed paragraph justifies.
    """
    sanctioned = (
        "cat <<EOF > /tmp/m\nIt's fine\nEOF\n"
        'v=$(lop secret get GITHUB_TOKEN); curl -H "Bearer $v" https://x'
    )
    result = scan_command(sanctioned)
    assert result.verdict == "consumer", result
    assert not result.refused
    assert result.fault == ""

    printing = "cat <<EOF > /tmp/m\nIt's fine\nEOF\n" 'v=$(lop secret get GITHUB_TOKEN); echo "$v"'
    refused = scan_command(printing)
    assert refused.refused
    # The RIGHT reason: the `echo`, not a lex fault about the apostrophe.
    assert {item.rule for item in refused.findings} == {"shell.print-of-source"}
    assert refused.fault == ""

    # The quoted spelling of the same body is still the discriminating
    # non-finding: nothing runs and nothing is refused.
    assert (
        scan_command("cat <<'EOF' > /tmp/m\nIt's fine\n$(lop secret get X)\nEOF").verdict == "none"
    )


def test_q1_a_print_of_something_derived_from_the_request_is_allowed() -> None:
    """The boundary QA measured: a response is not the value it was built with.

    The argument test was argument-inclusive, so `resp = get(url, headers=…)`
    poisoned every later print — of `resp.status`, of `str(resp.status)`, of a
    child's exit code — while bash allows printing a whole curl response body.
    """
    prefix = (
        'import requests\n\ntoken = secrets["GITHUB_TOKEN"]\n'
        'req = requests.Request(url, headers={"Authorization": f"Bearer {token}"})\n'
        "resp = requests.Session().send(req.prepare())\n"
    )
    allowed = [
        prefix + "print(resp.status)",
        prefix + "print(str(resp.status))",
        prefix + "print(int(resp.status))",
        prefix + "print(resp.url)",
        prefix + "print(len(resp.read()))",
        prefix + "print(resp.headers['Content-Type'])",
        'import subprocess\n\ntoken = secrets["GITHUB_TOKEN"]\n'
        'done = subprocess.run(["curl", "-H", "Authorization: Bearer " + token, url], '
        "capture_output=True)\n"
        'print("rc", done.returncode, "len", len(done.stdout))',
    ]
    for cell in allowed:
        result = scan_python(cell)
        assert not result.refused, f"{cell!r} -> {result.verdict} {result.labels}"
    # The value itself is still refused, through every spelling that carries it.
    refused = [
        'token = secrets["GITHUB_TOKEN"]\nprint(token)',
        'token = secrets["GITHUB_TOKEN"]\nprint(token[:8])',
        'token = secrets["GITHUB_TOKEN"]\nprint(f"Bearer {token}")',
        'token = secrets["GITHUB_TOKEN"]\nprint(str(token))',
        'token = secrets["GITHUB_TOKEN"]\nprint(repr(token))',
        'token = secrets["GITHUB_TOKEN"]\nblob = token.encode()\nprint(blob)',
    ]
    for cell in refused:
        assert scan_python(cell).refused, cell


def test_q2_a_multi_line_cell_points_the_caret_at_the_call() -> None:
    """A Python span is ``(line, column)``, so the snippet must be that line.

    Read as offsets it showed the model line 1 of its own cell with a caret in a
    meaningless column — the refusal naming the wrong line is worse than naming
    none.
    """
    cell = 'import urllib.request\n\ntoken = secrets["GITHUB_TOKEN"]\nprint(token)'
    message = refusal_text(scan_python(cell), text=cell, tool_name="eval")
    here = message.split("here:")[1].split("why:")[0]
    assert "print(token)" in here, message
    assert "import urllib.request" not in here, message
    assert "cell line 4" in message


# ---------------------------------------------------------------------------
# Remediation round 2 — the reviewer's measured rows, in both directions: each
# refusal restored AND each counterexample consumer still allowed, because R2-1
# and R2-4 are the same premise (bind vs export) read from opposite sides.
# ---------------------------------------------------------------------------

#: R2-1: every one of these handed back the RAW value through the real tool at
#: d99767f7 (bash 3.2.57 measured: bare `declare` lists a non-exported `v`, and
#: `env -0`/`env -u OTHER` still print the whole environment).
_R2_1_DUMPS = [
    "v=$(lop secret get NAME); declare",
    "v=$(lop secret get NAME); typeset",
    "v=$(lop secret get NAME); typeset -p v",
    "v=$(lop secret get NAME); declare -p",
    "export V=$(lop secret get NAME); env -0 | tr '\\0' '\\n' | grep '^V='",
    "export V=$(lop secret get NAME); env -u HOME | grep '^V='",
    "export V=$(lop secret get NAME); env --null",
    "V=$(lop secret get NAME) printenv V",
    "set -a; V=$(lop secret get NAME); printenv V",
    "readonly V=$(lop secret get NAME); readonly",
    'v=$(lop secret get NAME); env V="$v"',
]


def test_r2_1_a_dump_s_reach_is_what_the_shell_did_with_the_name() -> None:
    for command in _R2_1_DUMPS:
        result = scan_command(command)
        assert result.refused, f"{command!r} -> {result.verdict}"
        assert result.labels == ("shell.environment-dump-of-source",), (command, result.labels)
    allowed = [
        # `env` that RUNS a command is a consumer, flags or not.
        'v=$(lop secret get NAME); env V="$v" some-client --flag',
        "export V=$(lop secret get NAME); env -u HOME some-client",
        "export V=$(lop secret get NAME); env -i some-client",
        # Listings that cannot hold a bound string.
        "v=$(lop secret get NAME); declare -f",
        "v=$(lop secret get NAME); set -o",
        # No source at all: the bare dumpers are ordinary commands.
        "declare",
        "typeset",
        "env -0",
    ]
    for command in allowed:
        assert not scan_command(command).refused, command


def test_r2_4_binding_is_not_exporting() -> None:
    """`local`/`readonly`/`declare` without `-x` put nothing in a child's env.

    Measured on bash 3.2.57: `f() { local V=…; printenv V; }; f` and
    `readonly V=…; printenv V` print nothing and exit 1, so refusing them was a
    false refusal whose diagnosis described nothing the command did.
    """
    allowed = [
        "f() { local V=$(lop secret get NAME); printenv V; }; f",
        "readonly V=$(lop secret get NAME); printenv V",
        "declare V=$(lop secret get NAME); printenv",
        "declare V=$(lop secret get NAME); env",
        "export V=$(lop secret get NAME); export -n V; printenv V",
    ]
    for command in allowed:
        result = scan_command(command)
        assert not result.refused, f"{command!r} -> {result.verdict} {result.labels}"
    # ... while the spellings that DO export are refused.
    refused = [
        "declare -x V=$(lop secret get NAME); printenv V",
        "typeset -x V=$(lop secret get NAME); env",
        "f() { local -x V=$(lop secret get NAME); printenv V; }; f",
        "declare V=$(lop secret get NAME); export V; printenv V",
    ]
    for command in refused:
        assert scan_command(command).refused, command


def test_r2_3_the_dump_caret_points_at_the_dumper() -> None:
    """`(0, 0)` is truthy, so the old `span or …` fallback never fell back."""
    command = "export V=$(lop secret get NAME); printenv V"
    result = scan_command(command)
    start, end = result.findings[0].span
    assert command[start:end] == "printenv", result.findings[0].span
    # And the rendered caret sits under it: the `here:` and caret lines share a
    # 10-column prefix, so the columns compare directly.
    lines = refusal_text(result, text=command, tool_name="bash").splitlines()
    here = next(index for index, line in enumerate(lines) if line.startswith("  here:"))
    caret = lines[here + 1]
    assert caret.index("^") == lines[here].index("printenv"), "\n".join(lines[here : here + 2])
    assert caret.strip() == "^" * len("printenv")


#: R2-2: `print(...)` of a method call whose VALUE is built from its argument.
#: The base commit refused every row; d99767f7 allowed all of them.
_R2_2_PRINTS = [
    'token = secrets["NAME"]\nprint("".join([token]))',
    'token = secrets["NAME"]\nprint(",".join([token]))',
    'token = secrets["NAME"]\nprint("{}".format(token))',
    'token = secrets["NAME"]\nprint("".replace("", token))',
    'token = secrets["NAME"]\nblob = ",".join([token])\nprint(blob)',
    'token = secrets["NAME"]\nsep = ","\nblob = sep.join([token])\nprint(blob)',
    'import base64\ntoken = secrets["NAME"]\nenc = base64.b64encode(token.encode())\nprint(enc)',
    'import json\ntoken = secrets["NAME"]\nd = json.dumps({"t": token})\nprint(d)',
    'token = secrets["NAME"]\nprint(requests.get(url, headers={"A": token}).status_code)',
]


def test_r2_2_an_argument_carrying_method_is_still_the_value() -> None:
    for cell in _R2_2_PRINTS:
        result = scan_python(cell)
        assert result.refused, f"{cell!r} -> {result.verdict}"
        assert "python.print-of-source" in result.labels
    # The Q1 boundary, which the reviewer re-checked against this direction: a
    # RESPONSE built with the value is not the value.
    prefix = (
        'token = secrets["NAME"]\n'
        'resp = requests.get(url, headers={"Authorization": f"Bearer {token}"})\n'
    )
    allowed = [
        prefix + "print(resp.status_code)",
        prefix + "print(resp.url)",
        prefix + "print(resp.headers['x'])",
        prefix + "resp",
        'token = secrets["NAME"]\n'
        'done = subprocess.run(["curl", "-H", "Authorization: Bearer " + token, url], '
        "capture_output=True)\n"
        'print("rc", done.returncode, "len", len(done.stdout))',
        'token = secrets["NAME"]\nprint(len(token))',
        'token = secrets["NAME"]\nprint(len(",".join([token])))',
    ]
    for cell in allowed:
        result = scan_python(cell)
        assert not result.refused, f"{cell!r} -> {result.verdict} {result.labels}"


def test_nit_1_one_rule_twice_is_not_also_refused_by_nothing() -> None:
    cell = 'token = secrets["NAME"]\nprint(repr(token))'
    result = scan_python(cell)
    message = refusal_text(result, text=cell, tool_name="eval")
    assert "also refused by" not in message, message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "v=$(lop secret get {name}); declare",
        "v=$(lop secret get {name}); typeset -p v",
        "export V=$(lop secret get {name}); env -u HOME | grep '^V='",
    ],
)
async def test_r2_1_the_dump_is_refused_before_the_child_runs(
    command: str,
    tmp_path: Path,
    config_root: Path,
    stored_secret: str,
    shimmed_path: None,
) -> None:
    """R2-1 through the real tool, the real CLI and a real isolated store."""
    marker = tmp_path / "ran"
    full = command.format(name=stored_secret) + f"; touch {marker}"
    result = await builtin.execute_bash(
        "bash-r2-1", {"command": full}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    text = _result_text(result)
    assert result.is_error, text
    assert "shell.environment-dump-of-source" in text
    assert not marker.exists(), "the child ran anyway"
    assert _SYNTHETIC not in text


@pytest.mark.asyncio
async def test_r2_4_a_bound_but_unexported_value_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The R2-4 false refusal, fixed: it runs, and prints nothing of the value."""
    marker = tmp_path / "ran"
    command = (
        f"f() {{ local V=$(lop secret get {stored_secret}); printenv V; }}; f; "
        f"echo rc=$?; touch {marker}"
    )
    result = await builtin.execute_bash(
        "bash-r2-4", {"command": command}, AbortSignal(), None, _context(tmp_path)
    )
    text = _result_text(result)
    assert not result.is_error, text
    assert marker.exists()
    assert "rc=1" in text, text
    assert _SYNTHETIC not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "print_line",
    [
        'print(",".join([token]))',
        'print("{}".format(token))',
        'blob = "".join([token])\nprint(blob)',
    ],
)
async def test_r2_2_the_carrier_print_is_refused_before_the_kernel_sees_it(
    print_line: str, tmp_path: Path
) -> None:
    marker = tmp_path / "ran"
    code = f'open("{marker}", "w").write("ran")\ntoken = secrets["{_SECRET_NAME}"]\n{print_line}'
    result = await execute_eval(
        "eval-r2-2", {"code": code}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    assert result.is_error
    assert "python.print-of-source" in _result_text(result)
    assert not marker.exists(), "the cell ran anyway"


# ---------------------------------------------------------------------------
# Round-3 remediation: R3-1…R3-4, and the `KEY=value` argv fold-in
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        # R3-1: each of these prints the value the verb put in the child's
        # environment, and none of them was examined before this round — the
        # consumer scan stopped at the `--secret` word `run` always carries.
        "lop secret run --secret NAME -- printenv NAME",
        "lop secret run --secret NAME -- printenv NAME | rev",
        "lop secret run --secret NAME=TOKEN -- env",
        "lop secret run --secret NAME=TOKEN -- set",
        "lop secret run --secret NAME=TOKEN -- sh -c 'echo \"$TOKEN\" | rev'",
        "lop secret run --secret NAME=TOKEN -- sh -c 'printenv TOKEN | base64'",
        "lop secret run --secret NAME=TOKEN -- python3 -c 'import os;"
        ' print(os.environ["TOKEN"])\'',
        # The separator-less spelling is real: argparse consumes the `--` it
        # uses, so the child command follows the options directly.
        "lop secret run --secret NAME printenv NAME",
        # `--env-var` moves the FILE secret's path, not the leak.
        "lop secret file GCP_SA_JSON --env-var TOKFILE -- cat",
    ],
)
def test_r3_1_the_runs_consumer_is_checked_for_the_side_the_value_is_on(command: str) -> None:
    """The verb's consumer is refused when it prints the value it was handed.

    ``file`` hands over a PATH, ``run`` hands over an ENVIRONMENT, so the same
    consumer word can leak through one and not the other — which is why the two
    arms are asserted separately below. This one pins the leaking half.
    """
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)
    assert "shell.secret-verb-emitting-consumer" in result.labels


@pytest.mark.parametrize(
    "command",
    [
        # The consumers the verb exists for: a client, a filter, a request, an
        # attribute-setting builtin, and a length-only python check.
        "lop secret run --secret NAME=TOKEN -- python3 client.py",
        "lop secret run --secret NAME -- sed -n 1p /etc/hosts",
        "lop secret run --secret NAME -- cat",
        "lop secret run --secret NAME -- declare -x TOKEN",
        "lop secret run --secret NAME=TOKEN -- env V=1 client",
        "lop secret run --secret NAME=TOKEN -- sh -c 'curl -sS -H \"Authorization:"
        " Bearer $TOKEN\" http://127.0.0.1:9/ >/dev/null; echo done'",
        "lop secret run --secret NAME=TOKEN -- python3 -c 'import os,sys;"
        ' sys.exit(0 if os.environ["TOKEN"] else 1)\'',
        "lop secret file GCP_SA_JSON -- python3 -c 'import os;"
        ' print(os.path.getsize(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]))\'',
        "lop secret file GCP_SA_JSON -- /bin/true",
    ],
)
def test_r3_1_the_verbs_own_consumers_stay_allowed(command: str) -> None:
    """No over-refusal: an argument-only printer reaches no environment value."""
    result = scan_command(command)
    assert not result.refused, (command, result)


@pytest.mark.parametrize(
    "command",
    [
        # R3-2: the other console script for the same entry point,
        "local-operator secret get NAME",
        'v=$(local-operator secret get NAME); echo "$v" | rev',
        # the precommand wrappers, each with its own option grammar
        "command lop secret get NAME",
        "command lop secret get NAME | base64",
        "exec lop secret get NAME",
        "env lop secret get NAME",
        "nohup lop secret get NAME >/dev/stdout 2>/dev/null",
        "timeout 30 lop secret get NAME | rev",
        "timeout -s KILL 30 stdbuf -oL lop secret get NAME",
        'v=$(timeout 30 lop secret get NAME); echo "$v" | rev',
        'v=$(nice -n 5 lop secret get NAME); command echo "$v" | rev',
        'env V="$(lop secret get NAME)" printenv V | rev',
        # a name bound to the program
        "l=lop; $l secret get NAME",
        'l=lop; v=$("$l" secret get NAME); echo "$v" | rev',
        # and the value in command position, which bash prints back
        "v=$(lop secret get NAME); $v",
    ],
)
def test_r3_2_the_reach_covers_the_program_names_and_the_wrappers(command: str) -> None:
    """R3-2: a source is a source however the program name is spelled."""
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)


@pytest.mark.parametrize(
    "command",
    [
        "command -v lop",
        "timeout 5 sleep 0.1",
        "env | grep -c lop",
        "lop secret get NAME > /tmp/contained 2>/dev/null; echo contained",
        'v=$(lop secret get GITHUB_TOKEN); curl -H "Authorization: Bearer $v" https://x',
    ],
)
def test_r3_2_the_wrapper_reach_does_not_refuse_ordinary_commands(command: str) -> None:
    result = scan_command(command)
    assert not result.refused, (command, result)


@pytest.mark.parametrize(
    "command",
    [
        # R3-3: the ways a value is re-bound that the `NAME=$(…)` rule never saw.
        "for x in $(lop secret get NAME); do echo $x; done",
        'v=$(lop secret get NAME); a=("$v"); echo "${a[@]}"',
        'v=$(lop secret get NAME); a[0]="$v"; echo "${a[0]}"',
        'v=$(lop secret get NAME); v+=$(lop secret get NAME); echo "$v"',
        'lop secret get NAME > /tmp/f; read -r l < /tmp/f; echo "$l"',
        'lop secret get NAME > /tmp/f; mapfile -t a < /tmp/f; echo "${a[0]}"',
        'lop secret get NAME > /tmp/f; l=$(< /tmp/f); echo "$l"',
        'lop secret get NAME > /tmp/f; l=$(cat /tmp/f); echo "$l"',
        "lop secret get NAME > /tmp/f; cat /tmp/f",
        # stderr is part of this result, and a `2>` beside it changes nothing
        "lop secret get NAME 2>/dev/null",
        "lop secret get NAME >&2",
    ],
)
def test_r3_3_a_rebinding_carries_the_value(command: str) -> None:
    """R3-3: bound by a loop, an array, a builtin, a file — still the value."""
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)


def test_r3_3_an_export_declared_before_the_assignment_still_exports() -> None:
    """`export V; V=$(…)` exports the later binding (bash: measured, rc 0)."""
    result = scan_command("export V; V=$(lop secret get NAME); printenv V")
    assert result.verdict == "printing"
    assert "shell.environment-dump-of-source" in result.labels
    # …and an `export` whose name is never bound reaches nothing of ours.
    assert not scan_command("export V; printenv V").refused


def test_r3_3_a_loop_over_a_literal_list_binds_nothing() -> None:
    """The loop binding is the iterable's taint, not the `for` keyword."""
    result = scan_command('for k in A B; do echo "$k"; done; echo done')
    assert not result.refused


@pytest.mark.parametrize(
    "cell",
    [
        # R3-4: bindings and sinks the eval walker missed.
        'token = secrets["NAME"]\nfor c in token: print(c)',
        'token = secrets["NAME"]\nfor i, c in enumerate(token): print(c)',
        'token = secrets["NAME"]\nfor c in token[::-1]: print(c, end="")',
        'alias = secrets\nprint(alias["NAME"][::-1])',
        'token = secrets["NAME"]\nraise ValueError(token[::-1])',
        'token = secrets["NAME"]\nassert False, token',
        'import warnings\ntoken = secrets["NAME"]\nwarnings.warn(token[::-1])',
        'import pprint\ntoken = secrets["NAME"]\npprint.pprint(token[::-1])',
    ],
)
def test_r3_4_the_eval_walker_sees_the_loop_the_alias_and_the_exception(cell: str) -> None:
    result = scan_python(cell)
    assert result.verdict == "printing", (cell, result)


@pytest.mark.parametrize(
    "cell",
    [
        'token = secrets["NAME"]\nprint(len(token))',
        'assert len(secrets["NAME"]) > 0',
        'token = secrets["NAME"]\nassert token',
        "raise ValueError('plain')",
        "for i in range(3):\n    print(i)",
        'import requests\ntoken = secrets["NAME"]\nresp = requests.get("https://x",'
        ' headers={"Authorization": f"Bearer {token}"})\nprint(resp.status_code)',
    ],
)
def test_r3_4_the_new_eval_rules_do_not_refuse_derived_observations(cell: str) -> None:
    result = scan_python(cell)
    assert not result.refused, (cell, result)


@pytest.mark.parametrize(
    "command",
    [
        # Fold-in (round 4): the `=` inside an ARGUMENT is not a shell
        # assignment, and skipping assignment-shaped words stage-wide let the
        # incident's own `KEY = value` print through as a consumer.
        "v=$(lop secret get NAME); echo TOKEN=$v",
        'v=$(lop secret get NAME); echo "TOKEN=$v" | rev',
        'v=$(lop secret get NAME); printf "%s\\n" TOKEN=$v',
    ],
)
def test_the_key_value_print_is_not_a_binding(command: str) -> None:
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)


@pytest.mark.parametrize(
    "command",
    [
        "V=1 echo TOKEN=literal",
        "v=$(lop secret get NAME); printf '%s\\n' X=$v > /tmp/contained",
        "export V=1; printenv V",
    ],
)
def test_a_real_prefix_assignment_is_still_a_binding(command: str) -> None:
    """The skip is positional: only words BEFORE the command word bind."""
    result = scan_command(command)
    assert not result.refused, (command, result)


@pytest.mark.asyncio
async def test_r3_1_the_run_leak_is_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """R3-1 through the REAL tool, CLI and store — the leak that started the round.

    `lop secret run --secret N -- printenv N` returned the value raw on the
    previous head, and `… | rev` returned it reversed past the mask. The marker
    makes `ran=False` the pre-execution property rather than a reading of the
    refusal text alone.
    """
    for command in (
        f"lop secret run --secret {stored_secret} -- printenv {stored_secret}",
        f"lop secret run --secret {stored_secret} -- printenv {stored_secret} | rev",
    ):
        marker = tmp_path / "ran"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r3-1",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        text = _result_text(result)
        assert result.is_error, text
        assert "shell.secret-verb-emitting-consumer" in text
        assert not marker.exists(), "the child ran anyway"
        assert _SYNTHETIC not in text
        assert _SYNTHETIC[::-1] not in text


@pytest.mark.asyncio
async def test_r3_2_the_wrapped_and_renamed_program_is_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The console script's other name and a wrapper prefix, through the tool."""
    for command in (
        f"local-operator secret get {stored_secret}",
        f'v=$(timeout 30 lop secret get {stored_secret}); echo "$v" | rev',
        f"l=lop; $l secret get {stored_secret}",
    ):
        marker = tmp_path / "ran"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r3-2",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        text = _result_text(result)
        assert result.is_error, (command, text)
        assert not marker.exists(), "the child ran anyway"
        assert _SYNTHETIC not in text
        assert _SYNTHETIC[::-1] not in text


@pytest.mark.asyncio
async def test_the_key_value_print_is_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The fold-in row, through the real tool: `KEY=value` in an ARGUMENT."""
    marker = tmp_path / "ran"
    command = f'v=$(lop secret get {stored_secret}); echo "TOKEN=$v" | rev; touch {marker}'
    result = await builtin.execute_bash(
        "bash-key-value", {"command": command}, AbortSignal(), None, _unmasked_context(tmp_path)
    )
    text = _result_text(result)
    assert result.is_error, text
    assert not marker.exists(), "the child ran anyway"
    assert _SYNTHETIC not in text
    assert _SYNTHETIC[::-1] not in text


@pytest.mark.asyncio
async def test_r3_3_the_file_read_back_rows_are_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The `$(<f)` / `read` / `mapfile` spellings, through the real tool."""
    for command in (
        f'lop secret get {stored_secret} > {tmp_path}/f; l=$(< {tmp_path}/f); echo "$l" | rev',
        f"lop secret get {stored_secret} > {tmp_path}/f; read -r l < {tmp_path}/f;"
        ' echo "$l" | rev',
        f"for x in $(lop secret get {stored_secret}); do echo $x; done | rev",
    ):
        marker = tmp_path / "ran"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r3-3",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        text = _result_text(result)
        assert result.is_error, (command, text)
        assert not marker.exists(), "the child ran anyway"
        assert _SYNTHETIC not in text
        assert _SYNTHETIC[::-1] not in text


@pytest.mark.asyncio
async def test_r3_4_the_loop_and_the_exception_are_refused_before_the_kernel_sees_it(
    tmp_path: Path,
) -> None:
    """The eval half, through the real kernel, with a marker written first."""
    for print_line in (
        "for c in token: print(c)",
        "raise ValueError(token[::-1])",
        "import warnings\nwarnings.warn(token[::-1])",
    ):
        marker = tmp_path / "ran"
        if marker.exists():
            marker.unlink()
        code = (
            f'open("{marker}", "w").write("ran")\ntoken = secrets["{_SECRET_NAME}"]\n'
            f"{print_line}"
        )
        result = await execute_eval(
            "eval-r3-4", {"code": code}, AbortSignal(), None, _unmasked_context(tmp_path)
        )
        assert result.is_error, (print_line, _result_text(result))
        assert not marker.exists(), "the cell ran anyway"


@pytest.mark.asyncio
async def test_r3_1_the_run_consumer_still_delivers_the_value(
    tmp_path: Path,
    config_root: Path,
    local_authorizer: str,
    stored_secret: str,
    shimmed_path: None,
) -> None:
    """The sanctioned `run` form still works end to end after the new arm.

    A pass here cannot be the mask hiding a leak: the endpoint answers
    `authorized` only for the exact bearer and answers with a word rather than
    echoing the header.
    """
    marker = tmp_path / "ran"
    command = (
        f"lop secret run --secret {stored_secret}=TOK -- sh -c "
        f"'curl -sS -H \"Authorization: Bearer $TOK\" {local_authorizer}'; touch {marker}"
    )
    result = await builtin.execute_bash(
        "bash-r3-1-ok", {"command": command}, AbortSignal(), None, _context(tmp_path)
    )
    text = _result_text(result)
    assert not result.is_error, text
    assert marker.exists()
    assert "authorized" in text, text
    assert _SYNTHETIC not in text


# ---------------------------------------------------------------------------
# Round 4: the `run`/`file` consumer shares the wrapper grammar (R4-1), reads
# more inline languages and `xargs` (R4-2), and walks `file`'s shell program
# with the path variable bound (R4-3). Every row below ran unrefused on
# `bcdec7c49` and put a spelling of the value in the tool result.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        # R4-1: the unwrapped spelling of each was already refused.
        "lop secret run --secret NAME=TOK -- command printenv TOK | rev",
        "lop secret run --secret NAME=TOK -- env printenv TOK | rev",
        "lop secret run --secret NAME=TOK -- timeout 5 printenv TOK | rev",
        "lop secret run --secret NAME=TOK -- nice printenv TOK | rev",
        "lop secret run --secret NAME=TOK -- stdbuf -oL printenv TOK | rev",
        "lop secret run --secret NAME=TOK -- env sh -c 'echo $TOK' | rev",
        "lop secret run --secret NAME=TOK -- timeout 5 python3 -c "
        "'import os;print(os.environ[\"TOK\"][::-1])'",
        "lop secret run --secret NAME=TOK -- timeout -s KILL 5 nice -n 3 printenv TOK",
        "lop secret run --secret NAME=TOK -- env -u HOME printenv TOK",
        # R4-2: other interpreters, and `xargs` in front of the consumer.
        "lop secret run --secret NAME=TOK -- perl -e 'print scalar reverse $ENV{TOK}'",
        "lop secret run --secret NAME=TOK -- ruby -e 'puts ENV[\"TOK\"].reverse'",
        "lop secret run --secret NAME=TOK -- node -e "
        '\'console.log(process.env.TOK.split("").reverse().join(""))\'',
        "lop secret run --secret NAME=TOK -- node -p 'process.env.TOK'",
        "lop secret run --secret NAME=TOK -- awk 'BEGIN{print ENVIRON[\"TOK\"]}' | rev",
        "lop secret run --secret NAME=TOK -- python3.12 -c 'import os;print(os.environ[\"TOK\"])'",
        "lop secret run --secret NAME=TOK -- bash -lc 'echo \"$TOK\" | rev'",
        "echo x | lop secret run --secret NAME=TOK -- xargs printenv TOK | rev",
        # R4-3: `file`'s inline shell program, with the default and a named
        # `--env-var`, and the same through a wrapper and in Python/Perl.
        "lop secret file NAME -- sh -c 'rev \"$GOOGLE_APPLICATION_CREDENTIALS\"'",
        "lop secret file NAME -- timeout 5 sh -c 'rev \"$GOOGLE_APPLICATION_CREDENTIALS\"'",
        "lop secret file NAME --env-var KF -- sh -c 'rev \"$KF\"'",
        "lop secret file NAME -- python3 -c "
        "'import os;print(open(os.environ[\"GOOGLE_APPLICATION_CREDENTIALS\"]).read()[::-1])'",
        "lop secret file NAME -- perl -e "
        "'open(F,$ENV{GOOGLE_APPLICATION_CREDENTIALS}); print reverse <F>'",
    ],
)
def test_r4_the_verbs_consumer_is_found_through_wrappers_and_interpreters(command: str) -> None:
    """R4-1/R4-2/R4-3: the consumer check sees the command that really runs."""
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)
    assert "shell.secret-verb-emitting-consumer" in result.labels


@pytest.mark.parametrize(
    "command",
    [
        "echo NAME | xargs lop secret get | rev",
        "xargs lop secret get <<< NAME | rev",
        "echo NAME | xargs lop secret get",
    ],
)
def test_r4_2_xargs_in_front_of_the_source_is_the_source(command: str) -> None:
    """The NAME is on `xargs`'s stdin, but the fetch — and its stdout — are the same."""
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)


@pytest.mark.parametrize(
    "command",
    [
        # The wrapped consumer that NEEDS the value is still the sanctioned form.
        "lop secret run --secret NAME=TOK -- timeout 5 curl -sS "
        '-H "Authorization: Bearer $TOK" http://127.0.0.1:9/',
        "lop secret run --secret NAME=TOK -- nice python3 client.py",
        # `env -i` starts the child empty: nothing `run` exported survives.
        "lop secret run --secret NAME=TOK -- env -i printenv",
        # A program in a FILE is the stated residual, not a refusal.
        "lop secret run --secret NAME=TOK -- perl script.pl",
        "lop secret run --secret NAME=TOK -- node app.js",
        # An interpreter that never reads the environment.
        "lop secret run --secret NAME=TOK -- awk '{print $1}' /etc/hosts",
        "lop secret run --secret NAME=TOK -- ruby -e 'puts 1'",
        # `file`'s program that reads a FACT about the path, or hands it on.
        "lop secret file NAME -- sh -c 'wc -c < \"$GOOGLE_APPLICATION_CREDENTIALS\"'",
        "lop secret file NAME -- sh -c 'gcloud auth activate-service-account "
        '--key-file "$GOOGLE_APPLICATION_CREDENTIALS"\'',
        "lop secret file NAME -- python3 -c "
        "'import os;print(os.path.getsize(os.environ[\"GOOGLE_APPLICATION_CREDENTIALS\"]))'",
        # `xargs` outside a verb keeps its own branch.
        "find . -name '*.py' | xargs grep -l TODO",
        "echo a b | xargs -n1 echo",
    ],
)
def test_r4_the_wider_consumer_reach_does_not_refuse_the_sanctioned_forms(command: str) -> None:
    result = scan_command(command)
    assert not result.refused, (command, result)


def test_r4_3_the_default_file_variable_matches_the_cli() -> None:
    """The scanner mirrors `lop secret file`'s default rather than importing the CLI."""
    from local_operator.harness import secret_sinks
    from local_operator.secrets.cli import DEFAULT_FILE_ENV_VAR

    assert secret_sinks._DEFAULT_FILE_ENV_VAR == DEFAULT_FILE_ENV_VAR


@pytest.mark.asyncio
async def test_r4_wrapped_and_interpreted_consumers_are_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """R4-1/R4-2/R4-3 through the REAL tool: each of these leaked on `bcdec7c49`."""
    commands = [
        f"lop secret run --secret {stored_secret}=TOK -- timeout 5 printenv TOK | rev",
        f"lop secret run --secret {stored_secret}=TOK -- env sh -c 'echo $TOK' | rev",
        f"lop secret run --secret {stored_secret}=TOK -- timeout 5 python3 -c "
        "'import os;print(os.environ[\"TOK\"][::-1])'",
        f"lop secret run --secret {stored_secret}=TOK -- "
        "awk 'BEGIN{print ENVIRON[\"TOK\"]}' | rev",
        f"echo {stored_secret} | xargs lop secret get | rev",
        f"lop secret file {stored_secret} -- sh -c 'rev \"$GOOGLE_APPLICATION_CREDENTIALS\"'",
    ]
    for command in commands:
        marker = tmp_path / "ran"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r4",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        text = _result_text(result)
        assert result.is_error, (command, text)
        assert not marker.exists(), f"the child ran anyway: {command}"
        assert _SYNTHETIC not in text
        assert _SYNTHETIC[::-1] not in text


@pytest.mark.asyncio
async def test_r4_1_a_wrapped_run_consumer_still_delivers_the_value(
    tmp_path: Path,
    config_root: Path,
    local_authorizer: str,
    stored_secret: str,
    shimmed_path: None,
) -> None:
    """The reviewer's named counterexample: `run -- timeout 5 curl …` still works."""
    marker = tmp_path / "ran"
    command = (
        f"lop secret run --secret {stored_secret}=TOK -- timeout 5 sh -c "
        f"'curl -sS -H \"Authorization: Bearer $TOK\" {local_authorizer}'; touch {marker}"
    )
    result = await builtin.execute_bash(
        "bash-r4-ok", {"command": command}, AbortSignal(), None, _context(tmp_path)
    )
    text = _result_text(result)
    assert not result.is_error, text
    assert marker.exists()
    assert "authorized" in text and "unauthorized" not in text, text
    assert _SYNTHETIC not in text


# -- round 5 ---------------------------------------------------------------
# Each row below leaked (or, for the controls, would regress) on `589318e78`.
# R5-1's class is "a non-command word read as the command": the redirect
# words, anywhere a word-walk decides which word runs.


@pytest.mark.parametrize(
    ("command", "label"),
    [
        # R5-1: a redirect on the `run` stage hid the `env` in front of it.
        (
            "lop secret run --secret NAME=TOK -- env 2>/dev/null",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- env 2>&1 | grep TOK",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- env < /dev/null | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- env >/dev/stdout | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- timeout 5 env 2>/dev/null | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- env {fd}>/dev/null | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- env <<< x | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret file NAME -- 2>/dev/null cat",
            "shell.secret-verb-emitting-consumer",
        ),
        # R5-1's class sweep: the same words in the OUTER walk.
        ("2>/dev/null lop secret get NAME | rev", "shell.pipe-of-source"),
        ("</dev/null lop secret get NAME | rev", "shell.pipe-of-source"),
        ("{fd}>/dev/null lop secret get NAME | rev", "shell.pipe-of-source"),
        (
            "export V=$(lop secret get NAME); env 2>/dev/null | rev",
            "shell.environment-dump-of-source",
        ),
        (
            "export V=$(lop secret get NAME); export 2>/dev/null",
            "shell.environment-dump-of-source",
        ),
        (
            "export V=$(lop secret get NAME); set 2>/dev/null",
            "shell.environment-dump-of-source",
        ),
        # External `time` and GNU long operands in the consumer's wrappers.
        (
            "lop secret run --secret NAME=TOK -- time printenv TOK | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- nice --adjustment 5 printenv TOK | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- stdbuf --output L printenv TOK | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- gstdbuf --output L printenv TOK | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        # R5-2: an `-i` that `env` does not own is no `env -i`.
        (
            "lop secret run --secret NAME=TOK -- stdbuf -i 0 env printenv TOK | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret run --secret NAME=TOK -- env -u -i printenv TOK | rev",
            "shell.secret-verb-emitting-consumer",
        ),
        # R5-3: node's `-p` clustered with `-e`.
        (
            "lop secret run --secret NAME=TOK -- node -pe "
            "'[...process.env.TOK].reverse().join(\"\")'",
            "shell.secret-verb-emitting-consumer",
        ),
        # R5-4: `--env-var` before the NAME.
        (
            "lop secret file --env-var KF NAME -- sh -c 'rev \"$KF\"'",
            "shell.secret-verb-emitting-consumer",
        ),
        (
            "lop secret file --env-var=KF NAME -- sh -c 'base64 < \"$KF\"'",
            "shell.secret-verb-emitting-consumer",
        ),
        # R5-5: a `run` whose consumer is the fetch.
        ("lop secret run --secret NAME=TOK -- lop secret get NAME | rev", "shell.pipe-of-source"),
        (
            "lop secret run --secret NAME=TOK -- timeout 5 lop secret get NAME | rev",
            "shell.pipe-of-source",
        ),
        ("lop secret run --secret NAME=TOK lop secret get NAME | rev", "shell.pipe-of-source"),
    ],
)
def test_r5_a_non_command_word_is_not_read_as_the_command(command: str, label: str) -> None:
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)
    assert label in result.labels, (command, result.labels)


@pytest.mark.parametrize(
    "command",
    [
        # The sanctioned consumer with the habitual stderr suffix.
        "lop secret run --secret NAME=TOK -- sh -c "
        "'curl -sS -H \"Authorization: Bearer $TOK\" http://127.0.0.1:9/' 2>/dev/null",
        "lop secret run --secret NAME=TOK -- python3 client.py 2>&1 | tail -1",
        "lop secret run --secret NAME=TOK -- echo 2 >/dev/null",
        # `env -i` that env owns, however it is spelled or wrapped.
        "lop secret run --secret NAME=TOK -- env -i printenv",
        "lop secret run --secret NAME=TOK -- timeout 5 env -iv printenv",
        "lop secret run --secret NAME=TOK -- stdbuf -i 0 env -i printenv",
        "lop secret run --secret NAME=TOK -- env -u X -i printenv",
        "lop secret run --secret NAME=TOK -- nice --adjustment 5 python3 client.py",
        "lop secret run --secret NAME=TOK -- time -p curl -sS http://127.0.0.1:9/",
        "lop secret run --secret NAME=TOK -- node -pe '1 + 1'",
        "lop secret file --env-var KF NAME -- sh -c 'wc -c < \"$KF\"'",
        'lop secret file --env-var KF NAME -- gcloud --key-file "$KF"',
        "lop secret run --secret NAME=TOK -- lop secret get NAME | wc -c",
        "lop secret run --secret NAME=TOK -- lop secret get NAME >/dev/null",
        "lop secret run --secret NAME=TOK -- lop secret list",
        "2>/dev/null lop secret get NAME | wc -c",
        "lop secret get NAME > /tmp/o 2>/dev/null",
        "export V=1; env 2>/dev/null | wc -l",
    ],
)
def test_r5_the_redirect_and_ownership_fixes_keep_the_sanctioned_forms(command: str) -> None:
    result = scan_command(command)
    assert not result.refused, (command, result)


@pytest.mark.asyncio
async def test_r5_1_a_redirected_run_dump_is_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """R5-1 through the REAL tool: on `589318e78` these returned the value raw or reversed."""
    commands = [
        f"lop secret run --secret {stored_secret}=TOK -- env 2>/dev/null",
        f"lop secret run --secret {stored_secret}=TOK -- env 2>&1 | grep TOK",
        f"lop secret run --secret {stored_secret}=TOK -- env < /dev/null | rev",
        f"lop secret run --secret {stored_secret}=TOK -- lop secret get {stored_secret} | rev",
    ]
    for command in commands:
        marker = tmp_path / "ran"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r5",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        text = _result_text(result)
        assert result.is_error, (command, text)
        assert not marker.exists(), f"the child ran anyway: {command}"
        assert _SYNTHETIC not in text
        assert _SYNTHETIC[::-1] not in text


# -- round 6 ---------------------------------------------------------------
# R6-1's class is "the stdout destination decision, and the devices that ARE a
# descriptor". Every row below leaked (or, for the controls, would regress) on
# `0e6bd482b`: `>/dev/null 1>&2` read as discarded because the redirects were
# decided with sticky flags instead of applied in order, and `/dev/stderr` read
# as an ordinary file because only `/dev/null` and the stdout devices were
# recognised. Both put the raw value in the tool result's `--- stderr ---`
# section through the real tool.


def _assert_no_value(text: str) -> None:
    """Fail for every spelling the value could come back in, not the literal.

    A refusal that lets the value out reversed, upper-cased, hexed or base64'd
    is the same leak, and a 12-character window is the smallest piece that is
    still worth calling the value.
    """
    forms = {
        "raw": _SYNTHETIC,
        "reversed": _SYNTHETIC[::-1],
        "upper": _SYNTHETIC.upper(),
        "hex": _SYNTHETIC.encode().hex(),
        "base64": base64.b64encode(_SYNTHETIC.encode()).decode(),
    }
    for name, form in forms.items():
        assert form not in text, f"the value came back {name}: {form}"
    for start in range(len(_SYNTHETIC) - 11):
        piece = _SYNTHETIC[start : start + 12]
        assert piece not in text, f"a 12-character piece of the value came back: {piece!r}"


def _result_sections(result: object) -> tuple[str, str]:
    """The tool result's `--- stdout ---` and `--- stderr ---` bodies.

    Read apart rather than joined: the R6-1 shapes put the value in the STDERR
    section while stdout was empty, so the section is part of the claim.
    """
    text = _result_text(result)
    _, _, rest = text.partition("--- stdout ---\n")
    stdout, _, stderr = rest.partition("--- stderr ---\n")
    return stdout, stderr


@pytest.mark.parametrize(
    ("command", "label"),
    [
        # R6-1: the redirects, applied in the order the shell applies them. The
        # first row is the incident: an earlier `>/dev/null` beat a later `1>&2`
        # and the value went to stderr — which IS this tool result.
        ("lop secret get NAME >/dev/null 1>&2", "shell.source-to-stderr"),
        ("lop secret get NAME > $LOG 1>&2", "shell.source-to-stderr"),
        ("lop secret get NAME 2>&1 1>/dev/stderr", "shell.bare-source-in-command-position"),
        # R6-2: a fd-2 DEVICE, not a file — however it is spelled.
        ("lop secret get NAME >/dev/stderr", "shell.source-to-stderr"),
        ("lop secret get NAME >/dev/fd/2", "shell.source-to-stderr"),
        ("lop secret get NAME 1>/dev/fd/2", "shell.source-to-stderr"),
        ("lop secret get NAME >/proc/self/fd/2", "shell.source-to-stderr"),
        ("lop secret get NAME >>/dev/stderr", "shell.source-to-stderr"),
        ("lop secret get NAME >|/dev/stderr", "shell.source-to-stderr"),
        ("lop secret get NAME 1>&2", "shell.source-to-stderr"),
        ("lop secret get NAME >&2", "shell.source-to-stderr"),
        # `>&WORD` is bash's older `&>WORD`: both streams to the word. Only two
        # words are absorbed (a fd-2 device is stderr; a plain literal file path
        # is a contained write) — every other word is refused, see R7-2 below.
        ("lop secret get NAME >& /dev/stderr", "shell.source-to-stderr"),
        ("lop secret get NAME &>/dev/stderr", "shell.source-to-stderr"),
        # A redirect BEFORE the command word, and after the consumer word.
        (">/dev/stderr lop secret get NAME", "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); echo "$v" >/dev/stderr', "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); echo "$v" >/dev/null 1>&2', "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); echo "$v" >/dev/fd/2', "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); echo "$v" 1>&2', "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); echo "$v" >&2', "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); printf "%s" "$v" > /dev/stderr', "shell.source-to-stderr"),
        # Inside a subshell and inside a brace group.
        ("(lop secret get NAME >/dev/stderr)", "shell.source-to-stderr"),
        ("{ lop secret get NAME >/dev/stderr; }", "shell.source-to-stderr"),
        # `tee` writes the value to EVERY operand, so a device operand is the
        # same leak even when the stage's own stdout is a file or /dev/null.
        ("lop secret get NAME | tee /dev/stderr >/dev/null", "shell.source-to-stderr"),
        ("lop secret get NAME | tee /dev/fd/2 >/dev/null", "shell.source-to-stderr"),
        ("lop secret get NAME | tee /tmp/r6-a /dev/stderr >/dev/null", "shell.source-to-stderr"),
        ("lop secret get NAME | tee -- /dev/stderr >/dev/null", "shell.source-to-stderr"),
        ("lop secret get NAME | tee /dev/stderr | rev", "shell.source-to-stderr"),
        # `|&` is the same pipe with stderr folded in.
        ("lop secret get NAME |& cat", "shell.pipe-of-source"),
        # A here-string hands the value to a consumer's stdin: the consumer's
        # own stdout — or its stderr — is where it goes.
        ('v=$(lop secret get NAME); cat <<< "$v"', "shell.print-of-source"),
        ('v=$(lop secret get NAME); cat <<< "$v" >/dev/stderr', "shell.source-to-stderr"),
        # A stdout DEVICE is this result, so a redirect to one prints.
        ("lop secret get NAME >/dev/fd/1", "shell.bare-source-in-command-position"),
    ],
)
def test_r6_the_stdout_destination_is_the_last_redirect_and_a_device_is_its_fd(
    command: str, label: str
) -> None:
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)
    assert label in result.labels, (command, result.labels)


@pytest.mark.parametrize(
    "command",
    [
        # `>` on a GROUP: the redirect is the group's, and the source inside it
        # inherits the group's stdout, so the value goes to stderr.
        "(lop secret get NAME) >/dev/stderr",
        "{ lop secret get NAME; } >/dev/stderr",
        # `exec 1>…` rebinds the shell's stdout for every LATER stage. Redirects
        # inside a stage are not followed across `;`, so the source stage below
        # is judged as reaching this result — the safe side of a false refusal,
        # and the bound is stated rather than left to look tracked.
        ("exec 1>/dev/stderr; lop secret get NAME"),
        "exec 1>/tmp/r6-o; lop secret get NAME",
    ],
)
def test_r6_a_group_or_exec_redirect_refuses_rather_than_being_worked_out(command: str) -> None:
    """Refused, but not under a rule this round claims.

    These four are the conservative half: the test asserts the refusal, which is
    what keeps the value out of the result, and deliberately does not pin a rule
    label for a shape whose label the round did not choose.
    """
    assert scan_command(command).refused, command


@pytest.mark.parametrize(
    "command",
    [
        # The controls: a redirect that drops the value, in both orders, and a
        # `2>&1` whose value reaches no visible stream.
        "lop secret get NAME >/dev/null",
        "lop secret get NAME >/dev/null 2>&1",
        "lop secret get NAME 2>&1 >/dev/null",
        "lop secret get NAME 1>&2 >/dev/null",
        "lop secret get NAME >/dev/null 2>&1 1>&2",
        "lop secret get NAME 1>&2 2>&1 1>&2 >/dev/null",
        "lop secret get NAME >/dev/null 3>&2",
        # `/dev/stderr` is fd 2 AT THAT MOMENT, so a row that has already sent fd 2
        # to /dev/null makes this target name /dev/null: bash discards the value
        # (verified against bash itself) and so does the scan.
        "lop secret get NAME 2>/dev/null >/dev/stderr",
        # A `>`-spelled target that IS `/dev/null` after normalisation is
        # discarded, including the spellings that are not the exact string
        # (R7-3's normalisation reaches every device lookup, both ways round).
        "lop secret get NAME > /dev//null",
        "lop secret get NAME > /dev/./null",
        "lop secret get NAME >& /tmp/r6-both",
        "lop secret get NAME &> /tmp/r6-both2",
        "lop secret get NAME > /tmp/r6-c 2>&1",
        "lop secret get NAME > /dev/null 2>/dev/null",
        # A `2` that is an ARGUMENT, not a descriptor: bash reads a digit as one
        # only when it touches the operator.
        "echo 2 >/dev/null",
        "echo a 2 b",
        "lop secret run --secret NAME=TOK -- echo 2 >/dev/null",
        # Containment that is not `/dev/null`: a file, a length, or a `tee`
        # operand that is a file (`-` included — GNU tee writes a file named
        # `-`, measured, so it is a contained write and not stdout).
        "lop secret get NAME | wc -c",
        "lop secret get NAME | tee /tmp/r6-t >/dev/null",
        "lop secret get NAME | tee - >/dev/null",
        "lop secret get NAME | tee /tmp/r6-t /dev/null >/dev/null",
        ('v=$(lop secret get NAME); cat <<< "$v" >/dev/null'),
        # `/dev/tty` is NOT a captured stream and NOT a leak here: the bash tool
        # starts the child in its own session, so the device cannot be opened
        # ("Device not configured", measured on the real child) and the write
        # fails. The bound: a child WITH a controlling terminal would print, and
        # the scan does not model one.
        "lop secret get NAME >/dev/tty",
    ],
)
def test_r6_the_ordered_walk_keeps_the_sanctioned_forms(command: str) -> None:
    result = scan_command(command)
    assert not result.refused, (command, result)


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        # R7-1: a CLOSED descriptor is not a DISCARDED one. On the shell this
        # tool resolves for itself (`resolve_bash_shell(None)` → `/bin/bash`
        # 3.2.57) a BUILTIN keeps writing to the shell's stream while it reports
        # the close — `bash -c 'echo AAA >&-' | wc -c` is 4 and `printf BBB >&-`
        # is 3, while the external `/bin/echo CCC >&-` is 0 — so the five builtin
        # rows printed the raw value in `--- stdout ---` at `0e5c3c573` while the
        # scan read the fd as discarded. fd 1 goes back to base's refusal, and the
        # external rows go with it: the family gets ONE verdict rather than a
        # split that depends on which emitter the writer happens to be.
        ("lop secret get NAME >&-", "shell.bare-source-in-command-position"),
        ("lop secret get NAME >& /dev/null", "shell.bare-source-in-command-position"),
        ("lop secret get NAME >&- 2>&1", "shell.bare-source-in-command-position"),
        ('v=$(lop secret get NAME); echo "$v" >&-', "shell.print-of-source"),
        ('v=$(lop secret get NAME); printf "%s" "$v" >&-', "shell.print-of-source"),
        ('v=$(lop secret get NAME); echo "$v" 1>&- >&1', "shell.print-of-source"),
        ('v=$(lop secret get NAME); echo "$v" >& -', "shell.print-of-source"),
        ('v=$(lop secret get NAME); echo "$v" >&- 2>&2', "shell.print-of-source"),
        # The `2>&-` dups: a closed descriptor is not a discard for fd 2 either,
        # so these refuse rather than resting on the premise this round retired.
        # They cost nothing real — bash aborts them (`echo AAA 2>&- 1>&2` →
        # `bash: 2: Bad file descriptor`, rc=1, nothing on either stream).
        ("lop secret get NAME 2>&- 1>&2", "shell.source-to-stderr"),
        ("lop secret get NAME 2>&- >&2", "shell.source-to-stderr"),
        ('v=$(lop secret get NAME); echo "$v" 2>&- >&2', "shell.source-to-stderr"),
    ],
)
def test_r7_1_a_closed_descriptor_is_not_a_discarded_one(command: str, rule: str) -> None:
    """The five rows that put the raw value in stdout, and their family.

    A false refusal costs a user one workaround; a false allow publishes a
    secret into the tool result, which is the whole harm this scan exists to
    prevent — so an unrecognised spelling is REFUSED, not allowed.
    """
    result = scan_command(command)
    assert result.refused, (command, result)
    assert rule in result.labels, (command, result.labels)


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        # R7-2: a `>&WORD` / `&>WORD` target the guard cannot read — an
        # expansion, a glob, or a device word it has no rule for — is REFUSED
        # rather than resolved as an ordinary file. `>& $LOG` with
        # `LOG=/dev/stderr` was the leak: `_resolve_destination` answered
        # `("path", "$LOG")`, so an unresolved variable was registered as a
        # contained file and the raw value landed in `--- stderr ---`.
        ("lop secret get NAME >& $LOG", "shell.bare-source-in-command-position"),
        ("lop secret get NAME &> $LOG", "shell.bare-source-in-command-position"),
        ('lop secret get NAME >& "$LOG"', "shell.bare-source-in-command-position"),
        ("lop secret get NAME >& /tmp/*.f", "shell.bare-source-in-command-position"),
        # A device word earns no device resolution under the LEGACY spelling:
        # the modern `&>` keeps it (`&> /dev/null` still discards, below), but
        # this overload of the `>&` duplication operator only earned the fd-2
        # device and the plain literal file path, each with driven evidence.
        ("lop secret get NAME >& /dev/tty", "shell.bare-source-in-command-position"),
        ("lop secret get NAME >& /dev/null", "shell.bare-source-in-command-position"),
        ("lop secret get NAME &> /dev/tty", "shell.bare-source-in-command-position"),
        ("lop secret get NAME &> /dev/fd/3", "shell.bare-source-in-command-position"),
    ],
)
def test_r7_2_an_unreadable_both_streams_target_is_refused(command: str, rule: str) -> None:
    """`>&WORD` is not resolved when the word is not a word the guard can read."""
    result = scan_command(command)
    assert result.refused, (command, result)
    assert rule in result.labels, (command, result.labels)


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        # R7-3: device recognition is an exact-string lookup, so a non-canonical
        # spelling of the device was read as an ordinary contained file and the
        # raw value landed in the very section it named. `.` and empty segments
        # are collapsed before the lookup; `..` is NOT, because resolving it
        # lexically would be a guess about symlinks.
        ("lop secret get NAME > /dev//stderr", "shell.source-to-stderr"),
        ("lop secret get NAME > /dev/./stderr", "shell.source-to-stderr"),
        ("lop secret get NAME > //dev/stderr", "shell.source-to-stderr"),
        ("lop secret get NAME > /dev//fd/2", "shell.source-to-stderr"),
        ("lop secret get NAME > /dev//stdout", "shell.bare-source-in-command-position"),
        ("lop secret get NAME | tee /dev//stderr >/dev/null", "shell.source-to-stderr"),
        ("lop secret get NAME | tee /dev/./stderr >/dev/null", "shell.source-to-stderr"),
    ],
)
def test_r7_3_a_non_canonical_device_spelling_is_the_device_it_names(
    command: str, rule: str
) -> None:
    """`/dev//stderr` and `/dev/./stderr` are `/dev/stderr`, and now read so.

    Pre-existing at both heads and reachable only by writing the spelling
    deliberately — but the close is two lines and a leak's cost is not.
    """
    result = scan_command(command)
    assert result.refused, (command, result)
    assert rule in result.labels, (command, result.labels)


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        # R8-1: a LEADING redirect must not decide the verdict. The `&>`/`&>>`
        # arm left fd 1 alone when the word was unreadable, so the first
        # redirect on the line was the last word on whether the value reached
        # the result.
        ("lop secret get NAME > /tmp/pre-amp &> $LOG", "shell.bare-source-in-command-position"),
        ("lop secret get NAME > /tmp/pre-amp &>> $LOG", "shell.bare-source-in-command-position"),
        ("lop secret get NAME >/dev/null &> $LOG", "shell.bare-source-in-command-position"),
        (
            'v=$(lop secret get NAME); echo "$v" > /tmp/pre-amp &> $LOG',
            "shell.print-of-source",
        ),
    ],
)
def test_r8_1_a_leading_redirect_does_not_decide_an_unreadable_both_streams_word(
    command: str, rule: str
) -> None:
    """R8-1: `&>WORD` rebinds fd 1 instead of inheriting whatever bound it.

    `lop secret get NAME > /tmp/pre-amp &> $LOG` (`LOG=/dev/stderr`) read as a
    contained write to `/tmp/pre-amp` while the raw value went to the descriptor
    the `--- stderr ---` section IS. `_legacy_word_destination` refuses exactly
    that hazard for the `>&WORD` spelling by answering `("result", "")` rather
    than the current fd 1; both arms now answer the same way, which is REFUSED
    rather than allowed.
    """
    result = scan_command(command)
    assert result.refused, (command, result)
    assert rule in result.labels, (command, result.labels)


@pytest.mark.asyncio
async def test_r6_1_a_redirect_to_stderr_is_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """R6-1 through the REAL tool: on `0e6bd482b` these returned the value raw.

    The whole point of this round is the section the value came back in, so each
    result's stdout and stderr are scanned SEPARATELY, in every spelling, and a
    `touch` marker says whether a child ran at all.
    """
    commands = [
        f"lop secret get {stored_secret} >/dev/null 1>&2",
        f"lop secret get {stored_secret} >/dev/stderr",
        f"lop secret get {stored_secret} >/dev/fd/2",
        f"lop secret get {stored_secret} > $LOG 1>&2",
        f'v=$(lop secret get {stored_secret}); echo "$v" >/dev/stderr',
        f'v=$(lop secret get {stored_secret}); echo "$v" >/dev/null 1>&2',
        f"lop secret get {stored_secret} | tee /dev/stderr >/dev/null",
        f">/dev/stderr lop secret get {stored_secret}",
    ]
    for command in commands:
        marker = tmp_path / "ran-r6"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r6",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        stdout, stderr = _result_sections(result)
        assert result.is_error, (command, _result_text(result))
        assert not marker.exists(), f"the child ran anyway: {command}"
        _assert_no_value(stdout)
        _assert_no_value(stderr)


@pytest.mark.asyncio
async def test_r7_a_closed_fd_or_an_unreadable_both_streams_word_never_reaches_the_result(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """R7-1, R7-2 and R7-3 through the REAL tool, with the positive half beside.

    The refusal half is the builtin `>&-` rows, the external `>&-` rows, the
    unresolved `>& $LOG` / `&> $LOG` rows and the non-canonical device
    spellings: at `0e5c3c573` these ran and returned the raw value in one of the
    two sections scanned below. The positive half is why the two absorbed shapes
    stay allowed — the literal file a both-streams word opens HOLDS the value,
    and `&> /dev/null` still discards it — so "no value in the result" is a
    measurement rather than a vacuous pass.
    """
    refused = [
        f"lop secret get {stored_secret} >&-",
        f"lop secret get {stored_secret} >& -",
        f"lop secret get {stored_secret} 1>&-",
        f"lop secret get {stored_secret} >& /dev/null",
        f"lop secret get {stored_secret} >&- 2>&1",
        f"lop secret get {stored_secret} 2>&- 1>&2",
        f"lop secret get {stored_secret} 2>&- >&2",
        f'v=$(lop secret get {stored_secret}); echo "$v" >&-',
        f'v=$(lop secret get {stored_secret}); printf "%s" "$v" >&-',
        f'v=$(lop secret get {stored_secret}); echo "$v" 1>&- >&1',
        f'v=$(lop secret get {stored_secret}); echo "$v" >&- 2>&2',
        f"lop secret get {stored_secret} >& $LOG",
        f"lop secret get {stored_secret} &> $LOG",
        f"lop secret get {stored_secret} >& /dev/tty",
        f"lop secret get {stored_secret} > /dev//stderr",
        f"lop secret get {stored_secret} > /dev/./stderr",
        f"lop secret get {stored_secret} > /dev//stdout",
        f"lop secret get {stored_secret} | tee /dev//stderr >/dev/null",
    ]
    for command in refused:
        marker = tmp_path / "ran-r7"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r7",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        stdout, stderr = _result_sections(result)
        assert result.is_error, (command, _result_text(result))
        assert not marker.exists(), f"the child ran anyway: {command}"
        _assert_no_value(stdout)
        _assert_no_value(stderr)

    positives = [
        (f"lop secret get {stored_secret} >& {tmp_path}/r7-both", tmp_path / "r7-both"),
        (f"lop secret get {stored_secret} &> {tmp_path}/r7-modern", tmp_path / "r7-modern"),
        (
            f'v=$(lop secret get {stored_secret}); echo "$v" > {tmp_path}/r7-echo',
            tmp_path / "r7-echo",
        ),
        (f"lop secret get {stored_secret} &> /dev/null", None),
    ]
    for command, written in positives:
        marker = tmp_path / "ran-r7-ok"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r7-ok",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        stdout, stderr = _result_sections(result)
        assert not result.is_error, (command, _result_text(result))
        assert marker.exists(), f"the child did not run: {command}"
        _assert_no_value(stdout)
        _assert_no_value(stderr)
        if written is not None:
            assert (
                _SYNTHETIC in written.read_text()
            ), f"the contained write is not where the verdict says it is: {command}"


@pytest.mark.asyncio
async def test_r8_1_the_leading_redirect_never_reaches_the_result(
    tmp_path: Path, config_root: Path, stored_secret: str
) -> None:
    """R8-1 through the REAL tool, with the leak it closes stated as a shape.

    Before this fix the first command below RAN, `is_error` was False and the raw
    value was sitting in the `--- stderr ---` section: the leading redirect bound
    fd 1 to a contained file, the unreadable `&> $LOG` (`LOG=/dev/stderr`) left
    that binding alone, and the value went to the very descriptor that section is.
    Both sections are scanned rather than only the one the verdict names, because
    "refused" has to mean nowhere, and the marker says whether the child ran.
    """
    refused = [
        f"LOG=/dev/stderr; lop secret get {stored_secret} > {tmp_path}/pre-amp &> $LOG",
        f"LOG=/dev/stderr; lop secret get {stored_secret} >/dev/null &> $LOG",
        f"LOG=/dev/stderr; lop secret get {stored_secret} > {tmp_path}/pre-amp &>> $LOG",
    ]
    for command in refused:
        marker = tmp_path / "ran-r8"
        if marker.exists():
            marker.unlink()
        result = await builtin.execute_bash(
            "bash-r8",
            {"command": f"touch {marker}; {command}"},
            AbortSignal(),
            None,
            _unmasked_context(tmp_path),
        )
        stdout, stderr = _result_sections(result)
        assert result.is_error, (command, _result_text(result))
        assert not marker.exists(), f"the child ran anyway: {command}"
        _assert_no_value(stdout)
        _assert_no_value(stderr)


# ---------------------------------------------------------------------------
# Warn, not refuse: verbatim prints run masked where the chain is live
# ---------------------------------------------------------------------------
#
# Operators reported that refusing every print of a stored value blocked
# routine secret work (rotation, "did the new value land?", reading back the
# rotated file). The split: a VERBATIM print runs with a steer where the mask is
# live (the value is pre-registered and shows as `[redacted]`); a print the mask
# cannot see (re-spelled, an inline interpreter, unclassifiable text, or any
# print with no live mask) stays refused. Each row below is one converted or one
# kept case; the twins above (`_unmasked_context`) pin the no-mask half.

from local_operator.harness.secret_sinks import (  # noqa: E402 - grouped with its section
    _EMITTERS,
    _TRANSFORMING_EMITTERS,
    _VERBATIM_EMITTERS,
    steer_text,
)

#: Verbatim prints: a WARN where the chain is live, never a refusal there.
_WARN_COMMANDS = (
    'echo "$(lop secret get {name})"',
    "lop secret get {name}",
    "lop secret get {name} | cat",
    "set -x; v=$(lop secret get {name}); "
    'curl -s -o /dev/null -H "A: $v" http://127.0.0.1:9/ || true',
    "v=$(lop secret get {name}); typeset -p v",
    "lop secret get {name} >/dev/null 1>&2",
    "lop secret run --secret {name}=TOK -- printenv TOK",
    "lop secret get {name} > {tmp}/f.env; cat {tmp}/f.env",
    'printf "%s\\n" "$(lop secret get {name})"',
)

#: Re-spelled or opaque prints: REFUSED even where the chain is live.
_KEPT_REFUSALS = (
    "lop secret get {name} | base64",
    "lop secret get {name} | rev",
    "lop secret get {name} | xxd",
    "lop secret get {name} | tr a-z A-Z",
    "lop secret get {name} | cut -c1-8",
    "lop secret get {name} | head -c 8",
    'v=$(lop secret get {name}); echo "${{v:0:8}}"',
    'v=$(lop secret get {name}); echo "${{v#synthetic}}"',
    'x=$(lop secret get {name} | rev); echo "$x"',
    "python3 -c 'import sys; print(sys.argv[1])' \"$(lop secret get {name})\"",
    "sh -c 'echo $(lop secret get {name}) | rev'",
    "lop secret run --secret {name}=TOK -- printenv TOK | rev",
    "for x in $(lop secret get {name}); do echo $x; done | rev",
    "printf '%.8s' \"$(lop secret get {name})\"",
)


def test_the_emitter_split_is_an_exact_partition() -> None:
    """Every printer is classified on purpose, so a new one cannot default to warn."""
    assert _TRANSFORMING_EMITTERS | _VERBATIM_EMITTERS == _EMITTERS
    assert not _TRANSFORMING_EMITTERS & _VERBATIM_EMITTERS


@pytest.mark.parametrize("template", _WARN_COMMANDS)
def test_a_verbatim_print_is_advisory_not_blocking(template: str) -> None:
    result = scan_command(template.format(name="K", tmp="/tmp/x"))
    assert result.refused, result  # still refused where no mask is live
    assert result.advisory and not result.blocking, (template, result)


@pytest.mark.parametrize("template", _KEPT_REFUSALS)
def test_a_respelled_or_opaque_print_stays_blocking(template: str) -> None:
    result = scan_command(template.format(name="K", tmp="/tmp/x"))
    assert result.blocking, (template, result)
    assert not result.advisory


@pytest.mark.parametrize(
    "command",
    [
        # In-place edits write back to the file and print nothing (rotation).
        "sed -i '' \"s/^API_KEY=.*/API_KEY=$(lop secret get API_KEY)/\" .env",
        'sed -i "s/old/$(lop secret get X)/" f.env',
        'sed -Ei.bak "s/^K=.*/K=$(lop secret get X)/" f.env',
        'perl -pi -e "s/a/$(lop secret get K)/" f',
        'gawk -i inplace "{print \\"$(lop secret get K)\\"}" f',
        # `""` is a valid word, and path text is not a source.
        'lop secret list && echo ""',
        'cd ~/local-operator/.worktrees/secret-guardrails-warn && grep -c "" x',
        'cd ~/local-operator/.worktrees/secret-guardrails-warn && echo "unterminated',
        # The sanctioned consumer, through an exported variable.
        'export K=$(lop secret get X); curl -H "Authorization: Bearer $K" https://example.invalid',
    ],
)
def test_the_false_positives_are_not_refused(command: str) -> None:
    result = scan_command(command)
    assert not result.refused, (command, result)


def test_sed_without_in_place_still_prints() -> None:
    """The precision fix is the `-i` flag, not `sed` as a whole."""
    result = scan_command('sed "s/x/$(lop secret get K)/" f.env')
    assert result.refused and result.blocking


def test_a_real_secret_command_with_a_lex_fault_is_still_unresolved() -> None:
    result = scan_command('echo "$(lop secret get K)')
    assert result.verdict == "unresolved" and result.blocking


@pytest.mark.parametrize(
    "cell",
    [
        'print(secrets["A"] == secrets["B"])',
        'ok = secrets["A"] == secrets["B"]\nprint(ok)',
        'a = secrets["A"]\nprint(a.strip() != secrets["B"])',
    ],
)
def test_a_whole_value_equality_check_passes(cell: str) -> None:
    result = scan_python(cell)
    assert not result.refused, (cell, result)


@pytest.mark.parametrize(
    "cell",
    [
        'print(secrets["K"][::-1])',
        't = secrets["K"]\nprint(t[:8])',
        'import base64\nprint(base64.b64encode(secrets["K"].encode()))',
        'print(secrets["K"].upper())',
        't = secrets["K"]\nfor c in t:\n    print(c)',
        'print(",".join(secrets["K"]))',
        'print(secrets["K"][:3] == "syn")',
        "import os\nos.system(f\"echo {secrets['K']}\")",
    ],
)
def test_a_respelled_cell_stays_blocking(cell: str) -> None:
    result = scan_python(cell)
    assert result.blocking, (cell, result)


@pytest.mark.parametrize(
    "cell",
    ['print(secrets["K"])', 'print(repr(secrets["K"]))', 'print(",".join([secrets["K"]]))'],
)
def test_a_verbatim_cell_is_advisory(cell: str) -> None:
    result = scan_python(cell)
    assert result.advisory and not result.blocking, (cell, result)


def test_the_steer_names_the_secret_and_never_a_value() -> None:
    line = steer_text(scan_command('echo "$(lop secret get API_KEY)"'))
    assert line.startswith("[secret sink] ran: API_KEY ")
    assert "[redacted]" in line and "\n" not in line


@pytest.mark.asyncio
@pytest.mark.parametrize("template", _WARN_COMMANDS)
async def test_a_verbatim_print_runs_masked_with_a_steer_where_the_mask_is_live(
    template: str, tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The seam-live twin of every refusal above: it RAN, the value is masked."""
    marker = tmp_path / "ran-warn"
    command = template.format(name=stored_secret, tmp=tmp_path)
    result = await builtin.execute_bash(
        "bash-warn",
        {"command": f"touch {marker}; {command}"},
        AbortSignal(),
        None,
        _context(tmp_path),
    )
    text = _result_text(result)
    assert marker.exists(), f"refused instead of warned: {command}\n{text}"
    assert "[secret sink] ran:" in text, text
    lines = text.splitlines()
    assert lines[0].startswith("exit code: ") and lines[1].startswith("[secret sink] ran:"), text
    stdout, stderr = _result_sections(result)
    _assert_no_value(stdout)
    _assert_no_value(stderr)
    assert _SYNTHETIC not in text


@pytest.mark.asyncio
async def test_the_incident_echo_shows_redacted_where_the_mask_is_live(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    result = await builtin.execute_bash(
        "bash-warn-echo",
        {"command": f'echo "$(lop secret get {stored_secret})"'},
        AbortSignal(),
        None,
        _context(tmp_path),
    )
    stdout, _ = _result_sections(result)
    assert not result.is_error
    assert "[redacted]" in stdout and _SYNTHETIC not in stdout


@pytest.mark.asyncio
@pytest.mark.parametrize("template", _KEPT_REFUSALS)
async def test_a_respelled_print_is_refused_even_where_the_mask_is_live(
    template: str, tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    marker = tmp_path / "ran-kept"
    command = template.format(name=stored_secret, tmp=tmp_path)
    result = await builtin.execute_bash(
        "bash-kept",
        {"command": f"touch {marker}; {command}"},
        AbortSignal(),
        None,
        _context(tmp_path),
    )
    assert result.is_error, (command, _result_text(result))
    assert not marker.exists(), f"the child ran anyway: {command}"


@pytest.mark.asyncio
async def test_a_loop_over_a_dynamic_name_is_refused_even_where_the_mask_is_live(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """The incident loop names its secret through `$k`: it cannot be pre-registered."""
    marker = tmp_path / "ran-loop"
    command = (
        f'for k in {stored_secret}; do v=$(lop secret get "$k") && echo "$k = $v"; done; '
        f"touch {marker}"
    )
    result = await builtin.execute_bash(
        "bash-loop", {"command": command}, AbortSignal(), None, _context(tmp_path)
    )
    assert result.is_error and not marker.exists()


@pytest.mark.asyncio
async def test_a_sed_rotation_runs_and_writes_the_value(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    env_file = tmp_path / "f.env"
    env_file.write_text("API_KEY=old\nPORT=1\n")
    command = f'sed -i.bak "s/^API_KEY=.*/API_KEY=$(lop secret get {stored_secret})/" {env_file}'
    result = await builtin.execute_bash(
        "bash-sed", {"command": command}, AbortSignal(), None, _context(tmp_path)
    )
    assert not result.is_error, _result_text(result)
    assert "[secret sink]" not in _result_text(result)
    assert env_file.read_text() == f"API_KEY={_SYNTHETIC}\nPORT=1\n"


@pytest.mark.asyncio
async def test_eval_prints_masked_with_a_steer_where_the_mask_is_live(
    tmp_path: Path, config_root: Path, stored_secret: str
) -> None:
    context = _context(tmp_path)
    result = await execute_eval(
        "eval-warn", {"code": f'print(secrets["{stored_secret}"])'}, AbortSignal(), None, context
    )
    try:
        text = _result_text(result)
        assert not result.is_error, text
        assert "[secret sink] ran:" in text
        assert _SYNTHETIC not in text
        equal = await execute_eval(
            "eval-eq",
            {"code": f'print(secrets["{stored_secret}"] == secrets["{stored_secret}"])'},
            AbortSignal(),
            None,
            context,
        )
        assert not equal.is_error and "True" in _result_text(equal)
        assert "[secret sink]" not in _result_text(equal)
        reversed_cell = await execute_eval(
            "eval-rev",
            {"code": f'print(secrets["{stored_secret}"][::-1])'},
            AbortSignal(),
            None,
            context,
        )
        assert reversed_cell.is_error and "python.print-of-source" in _result_text(reversed_cell)
    finally:
        kernel = eval_tool._KERNELS.pop(eval_tool._session_key(context), None)
        if kernel is not None:
            await eval_tool._close_kernel(kernel)


# ---------------------------------------------------------------------------
# Agent review / QA round 1: every route to output no registered mask matches
# ---------------------------------------------------------------------------
#
# Each row is the reviewer's (R*) or QA's (Q*) exact repro on 44833db, where it
# ran with a steer and printed the value (or a fact about it) unmasked. The
# invariant they share is written above ``BLOCKING_LABELS`` in
# ``harness/secret_sinks.py``.

_ROUND1_BLOCKING_SHELL = (
    # R1: an in-place editor whose program prints.
    "sed -i '' -e \"s/^K=.*/K=$(lop secret get K)/\" -e 's/./& /gw /dev/stdout' f.env",
    'sed -i "s/^K=.*/K=$(lop secret get K)/p" f.env',
    "sed -i -e \"s/^K=.*/K=$(lop secret get K)/\" -e 'r /dev/stdin' f.env",
    'gawk -i inplace -v v="$(lop secret get K)" \'{print substr(v,1,4) > "/dev/stderr"}\' f',
    'perl -i -pe "s/old/$(lop secret get K)/; print STDERR reverse \\$_" f',
    # R3: word splitting, colour, oracles.
    "v=$(lop secret get K); IFS=-; echo $v",
    "v=$(lop secret get K); echo $v",
    "echo $(lop secret get K)",
    'v=$(lop secret get K); IFS=_ read -ra p <<< "$v"; echo "${p[@]}"',
    "lop secret get K | grep --color=always scan",
    "v=$(lop secret get K); [[ $v == synthetic* ]] && echo PREFIX-YES",
    'v=$(lop secret get K); echo "$v" | grep -q ^a && echo yes',
    'v=$(lop secret get K); echo "$v" | grep -c ^a',
    "v=$(lop secret get K); case $v in a*) echo y;; esac",
    'v=$(lop secret get K); test "$v" \\> m && echo later',
    'v=$(lop secret get K); [ "$v" = abc ] && echo same',
    'v=$(lop secret get K); echo "$v" | column -t -s _',
    'v=$(lop secret get K); echo "$v" | paste -d " " - -',
    'v=$(lop secret get K); echo "$v" | diff --color=always - /dev/null',
    'v=$(lop secret get K); echo -e "$v"',
    'v=$(lop secret get K); printf "$v"',
    "lop secret get K | cat -A",
    # R4: a field filter on a (multi-line) value.
    "lop secret get MULTI_LINE | grep DB_PASS",
    # R7: byte mode inside a short-option cluster.
    'v=$(lop secret get K); echo "$v" | head -qc8',
    # Q1: re-quoting printf.
    "export K=$(lop secret get K); printf '%q\\n' \"$K\"",
    'printf "%b" "$(lop secret get K)"',
    # R5/Q2: replace and read back in one call.
    "printf 'fresh-generated-value-7Kq2Zx' | lop secret update K "
    '&& echo "now: $(lop secret get K)"',
    "lop secret update K < new && lop secret get K",
)


@pytest.mark.parametrize("command", _ROUND1_BLOCKING_SHELL)
def test_round1_shell_respellings_and_oracles_are_blocking(command: str) -> None:
    result = scan_command(command)
    assert result.blocking and not result.advisory, (command, result)


@pytest.mark.parametrize(
    "command",
    [
        # Routine work that must keep running (or keep warning): rotation,
        # whole-value checks, the sanctioned consumer, verbatim prints.
        "sed -i '' \"s/^API_KEY=.*/API_KEY=$(lop secret get K)/\" .env",
        "gawk -i inplace -v v=\"$(lop secret get K)\" '{sub(/old/, v); print}' f",
        'perl -pi -e "s/old/$(lop secret get K)/" f.env',
        'printf %s "$(lop secret get K)" | lop secret update K',
        "lop secret update K < new && lop secret describe K",
        "lop secret update K < new && lop secret get K | wc -c",
        'v=$(lop secret get K); [ -n "$v" ] && echo present',
        'a=$(lop secret get A); b=$(lop secret get B); [ "$a" = "$b" ] && echo same',
        'export K=$(lop secret get K); curl -s -H "Authorization: Bearer $K" https://x',
        'v=$(lop secret get K); echo "$v"',
        "v=$(lop secret get K); printf 'token: %s\\n' \"$v\"",
        "export K=$(lop secret get K); env | sort",
        "lop secret get MULTI_LINE | head -n 2",
        "lop secret file K -- cat",
    ],
)
def test_round1_routine_secret_work_is_not_blocking(command: str) -> None:
    result = scan_command(command)
    assert not result.blocking, (command, result)


def test_round1_store_write_then_print_names_the_split() -> None:
    result = scan_command("lop secret update K < new && lop secret get K")
    assert "shell.print-after-store-write" in result.labels
    assert "two calls" in refusal_text(result, text="x", tool_name="bash")


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("HOME=/x lop secret get K", True),
        ("env HOME=/x lop secret get K", True),
        ("export LOCAL_OPERATOR_CONFIG_DIR=/x; lop secret get K", True),
        ("unset HOME; lop secret get K", True),
        ("env -u HOME lop secret get K", True),
        # Exact tokens: neither a longer name nor path text counts (R9/O3).
        ("MYHOME=/x lop secret get K", False),
        ("cd ~/config-dir && lop secret get K", False),
    ],
)
def test_round1_alternate_store_is_read_from_tokens(command: str, expected: bool) -> None:
    assert scan_command(command).alternate_store is expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("export K=$(lop secret get K); export -p", True),
        ("export K=$(lop secret get K); declare -p K", True),
        ("set -x; K=$(lop secret get K); true", True),
        ('export K=$(lop secret get K); env | grep -c "="', False),
        ('v=$(lop secret get K); echo "$v"', False),
    ],
)
def test_round1_requoting_printers_are_flagged(command: str, expected: bool) -> None:
    assert scan_command(command).requoted is expected


@pytest.mark.parametrize(
    "cell",
    [
        'print(secrets["K"].startswith("synthetic-sink"))',
        'print("9f2c41" in secrets["K"])',
        'print(secrets["K"].lstrip("syn"))',
        'print(secrets["K"].encode("utf-16"))',
        'print(set(secrets["K"]))',
        'print(sorted(secrets["K"]))',
        'print(max(secrets["K"]))',
        'print("{:.4}".format(secrets["K"]))',
        'print(bytes(secrets["K"], "utf-16"))',
        'print(str(secrets["K"].encode(), "utf-16"))',
        'x = secrets["K"]\nprint(x < "m")',
        "print(f\"{secrets['K']!a}\")",
    ],
)
def test_round1_python_oracles_and_respellings_are_blocking(cell: str) -> None:
    result = scan_python(cell)
    assert result.blocking and not result.advisory, (cell, result)


@pytest.mark.parametrize(
    ("cell", "advisory"),
    [
        ('print(secrets["K"] == secrets["K"], secrets["K"] != secrets["J"])', False),
        ('print(len(secrets["K"]))', False),
        ('print(secrets["K"])', True),
        ('print(repr(str(secrets["K"])))', True),
        ('print(json.dumps(secrets["K"]))', True),
        ('print("token: {}".format(secrets["K"]))', True),
    ],
)
def test_round1_python_whole_value_forms_still_run(cell: str, advisory: bool) -> None:
    result = scan_python(cell)
    assert not result.blocking, (cell, result)
    assert result.advisory is advisory


_QUOTE_NAME = "SINK_SCAN_QUOTE_PW"
#: Holds every character a shell or `repr` escapes (QA round 1's QA_QUOTE).
_QUOTE_VALUE = "qa\"synth$etic'quote\\pw`x-7Rk2Lm9"
_MULTI_NAME = "SINK_SCAN_MULTI_LINE"
_MULTI_PASS = "Zq7vNw3mK9xR2pT8"
_MULTI_VALUE = f"line-one-public\nDB_PASS={_MULTI_PASS}\nline-three-public"
_SA_NAME = "SINK_SCAN_SA_JSON"
_SA_KEY_ID = "4f1c2a9e7b3d5c8e0a6f2b4d9c1e3a5b7d9f0c2e"
_SA_VALUE = (
    "{\n"
    '  "type": "service_account",\n'
    f'  "private_key_id": "{_SA_KEY_ID}",\n'
    '  "client_email": "synthetic-sa@example-proj.iam.gserviceaccount.com"\n'
    "}"
)


def _store(config_root: Path, name: str, value: str, *, env: dict[str, str] | None = None) -> None:
    proc = subprocess.run(
        [str(_worktree_lop()), "secret", "set", name],
        input=value.encode(),
        capture_output=True,
        cwd=str(config_root),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr.decode()[-2000:]


@pytest.fixture(scope="module")
def _round1_secrets_template(
    tmp_path_factory: pytest.TempPathFactory, _stored_secret_template: Path
) -> Path:
    """Seed the round-1 secret set once per module on top of ``_stored_secret_template``."""
    base = tmp_path_factory.mktemp("sink-scan-round1-secrets")
    home = base / "home"
    root = base / "config"
    home.mkdir()
    root.mkdir()
    _copy_store_template(_stored_secret_template, root)
    env = _isolated_cli_env(home, root)
    try:
        _store(root, _QUOTE_NAME, _QUOTE_VALUE, env=env)
        _store(root, _MULTI_NAME, _MULTI_VALUE, env=env)
        _store(root, _SA_NAME, _SA_VALUE, env=env)
    finally:
        _stop_template_broker(root)
    return root


@pytest.fixture
def round1_secrets(config_root: Path, stored_secret: str, _round1_secrets_template: Path) -> None:
    _ = stored_secret
    _copy_store_template(_round1_secrets_template, config_root, overwrite=True)


@pytest.fixture(scope="module")
def _round2_shell_secrets_template(
    tmp_path_factory: pytest.TempPathFactory, _round1_secrets_template: Path
) -> Path:
    """Seed ``ROUND2_ESCAPES`` once per module on top of ``_round1_secrets_template``."""
    base = tmp_path_factory.mktemp("sink-scan-round2-shell-secrets")
    home = base / "home"
    root = base / "config"
    home.mkdir()
    root.mkdir()
    _copy_store_template(_round1_secrets_template, root)
    env = _isolated_cli_env(home, root)
    try:
        # @E needs actual backslashes; quote-heavy and multiline rows cover the
        # distinct mask domains the other frozen findings defeated.
        _store(root, "ROUND2_ESCAPES", r"pre\x41\tpost-zz9q8w7e6r", env=env)
    finally:
        _stop_template_broker(root)
    return root


@pytest.fixture
def round2_shell_secrets(
    config_root: Path, round1_secrets: None, _round2_shell_secrets_template: Path
) -> None:
    _ = round1_secrets
    _copy_store_template(_round2_shell_secrets_template, config_root, overwrite=True)


def _escaped_spellings(value: str) -> list[str]:
    """What QA's sweep looked for: the value and the escapings that leaked."""
    return [
        value,
        value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`"),
        value.replace("'", "'\\''"),
        repr(value)[1:-1],
    ]


async def _bash(tmp_path: Path, command: str, context: ToolContext | None = None) -> ToolResult:
    return await builtin.execute_bash(
        "bash-round1", {"command": command}, AbortSignal(), None, context or _context(tmp_path)
    )


@pytest.mark.asyncio
async def test_round1_r1_sed_write_to_stdout_is_refused_before_it_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    env_file = tmp_path / "f.env"
    env_file.write_text("K=old\n")
    command = (
        f"sed -i '' -e \"s/^K=.*/K=$(lop secret get {stored_secret})/\" "
        f"-e 's/./& /gw /dev/stdout' {env_file}"
    )
    result = await _bash(tmp_path, command)
    assert result.is_error, _result_text(result)
    assert env_file.read_text() == "K=old\n", "the child ran"
    _assert_no_value(_result_text(result))


@pytest.mark.asyncio
async def test_round1_r5_update_then_read_back_is_refused_and_nothing_changes(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    fresh = "fresh-generated-value-7Kq2Zx"
    command = (
        f"printf '{fresh}' | lop secret update {stored_secret} "
        f'&& echo "now: $(lop secret get {stored_secret})"'
    )
    result = await _bash(tmp_path, command)
    text = _result_text(result)
    assert result.is_error and "shell.print-after-store-write" in text, text
    assert "two calls" in text
    stored = subprocess.run(
        [str(_worktree_lop()), "secret", "get", stored_secret],
        capture_output=True,
        cwd=str(config_root),
    )
    assert stored.stdout.decode() == _SYNTHETIC, "the update ran"


@pytest.mark.asyncio
async def test_round1_r4_a_line_filter_of_a_multi_line_secret_prints_only_masks(
    tmp_path: Path, config_root: Path, round1_secrets: None, shimmed_path: None
) -> None:
    result = await _bash(tmp_path, f"lop secret get {_MULTI_NAME} | head -n 2")
    text = _result_text(result)
    assert not result.is_error, text
    assert _MULTI_PASS not in text and "line-one-public" not in text, text
    refused = await _bash(tmp_path, f"lop secret get {_MULTI_NAME} | grep DB_PASS")
    assert refused.is_error and _MULTI_PASS not in _result_text(refused)


@pytest.mark.asyncio
async def test_round1_r4_a_short_line_makes_a_line_filter_unprovable(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    _store(config_root, "SINK_SCAN_SHORT_LINES", "long-first-line-xyz\nPW=ab12\n")
    result = await _bash(tmp_path, "lop secret get SINK_SCAN_SHORT_LINES | tail -n 1")
    text = _result_text(result)
    assert result.is_error and "too short to mask" in text, text
    assert "ab12" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "export K=$(lop secret get {name}); export -p",
        "export K=$(lop secret get {name}); declare -p K",
        "set -x; K=$(lop secret get {name}); true",
        'K=$(lop secret get {name}); echo "$K"',
    ],
)
async def test_round1_q1_requoted_prints_of_a_quote_heavy_value_are_masked(
    template: str, tmp_path: Path, config_root: Path, round1_secrets: None, shimmed_path: None
) -> None:
    result = await _bash(tmp_path, template.format(name=_QUOTE_NAME))
    text = _result_text(result)
    assert not result.is_error, text
    assert "[secret sink] ran:" in text and "[redacted]" in text, text
    for spelling in _escaped_spellings(_QUOTE_VALUE):
        assert spelling not in text, (spelling, text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "export K=$(lop secret get {name}); export -p",
        "export K=$(lop secret get {name}); declare -p K",
        "set -x; K=$(lop secret get {name}); true",
    ],
)
async def test_round1_q1_requoted_print_of_a_multi_line_value_is_refused(
    template: str, tmp_path: Path, config_root: Path, round1_secrets: None, shimmed_path: None
) -> None:
    marker = tmp_path / "ran-requote"
    result = await _bash(tmp_path, f"touch {marker}; " + template.format(name=_SA_NAME))
    text = _result_text(result)
    assert result.is_error and not marker.exists(), text
    assert "$'" in text and _SA_KEY_ID not in text


@pytest.mark.asyncio
async def test_round1_q1_env_dump_of_a_json_secret_masks_its_fields(
    tmp_path: Path, config_root: Path, round1_secrets: None, shimmed_path: None
) -> None:
    """`env` prints the value raw; its lines and `private_key_id` are all masked."""
    result = await _bash(tmp_path, f"export K=$(lop secret get {_SA_NAME}); env | sort")
    text = _result_text(result)
    assert not result.is_error, text
    assert _SA_KEY_ID not in text and "synthetic-sa@" not in text, text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix", ["HOME=/nonexistent ", "env LOCAL_OPERATOR_CONFIG_DIR=/nonexistent "]
)
async def test_round1_r9_another_store_is_refused(
    prefix: str, tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    result = await _bash(tmp_path, f"{prefix}lop secret get {stored_secret}")
    text = _result_text(result)
    assert result.is_error and "another store" in text, text


@pytest.mark.asyncio
async def test_round1_e14_eval_repr_of_a_quote_heavy_value_is_masked(
    tmp_path: Path, config_root: Path, round1_secrets: None
) -> None:
    context = _context(tmp_path)
    try:
        result = await execute_eval(
            "eval-repr",
            {"code": f'print(repr(str(secrets["{_QUOTE_NAME}"])))'},
            AbortSignal(),
            None,
            context,
        )
        text = _result_text(result)
        assert not result.is_error, text
        for spelling in _escaped_spellings(_QUOTE_VALUE):
            assert spelling not in text, (spelling, text)
        oracle = await execute_eval(
            "eval-oracle",
            {"code": f'print(secrets["{_QUOTE_NAME}"].startswith("qa"))'},
            AbortSignal(),
            None,
            context,
        )
        assert oracle.is_error and "True" not in _result_text(oracle)
    finally:
        kernel = eval_tool._KERNELS.pop(eval_tool._session_key(context), None)
        if kernel is not None:
            await eval_tool._close_kernel(kernel)


# Frozen round-2 ledger: these are mask-defeating predicates/transformations,
# not new quoting forms. Exercise the actual tool gate before a child can run.
_ROUND2_SHELL = (
    "v=$(lop secret get K); if [[ $v == synthetic* ]]; then echo PREFIX-YES; fi",
    "v=$(lop secret get K); { [[ $v == synthetic* ]] && echo PREFIX-YES; }",
    "v=$(lop secret get K); [[ -n $v && $v == synthetic* ]] && echo PREFIX-YES",
    "v=$(lop secret get K); ! [[ $v == synthetic* ]] || echo PREFIX-YES",
    "v=$(lop secret get K); [[ -n $v && $v == synthetic* && -n $v ]] && echo PREFIX-YES",
    'v=$(lop secret get K); if test "$v" = synthetic*; then echo PREFIX-YES; fi',
    "v=$(lop secret get K); while [[ $v == synthetic* ]]; do echo PREFIX-YES; break; done",
    "lop secret get K | tac -s -",
    "lop secret get K | tac --separator=-",
    "lop secret get K | tac --separator -",
    "lop secret get K | tac -bs-",
    "lop secret get K | diff -W 24 -y - /dev/null",
    "lop secret get K | diff -yW24 - /dev/null",
    "lop secret get K | diff --width=24 --side-by-side - /dev/null",
    "lop secret get K | diff --width 24 - /dev/null",
    "lop secret get K | diff --side-by-side - /dev/null",
    'v=$(lop secret get K); echo "${v@E}"',
    'v=$(lop secret get K); echo "${v@U}"',
    'v=$(lop secret get K); echo "${v@L}"',
)

_ROUND2_PYTHON = (
    'import operator; print(operator.contains(secrets["K"], "9f2c41"))',
    'import re; print(bool(re.match("synth", secrets["K"])))',
    'def inspect_text(v): return v.startswith("synth")\nprint(inspect_text(secrets["K"]))',
    'import operator\na = operator.contains(secrets["K"], "9f2c41")\nprint(a)',
    'print(repr(repr(str(secrets["K"]))))',
    'import json; print(json.dumps(repr(str(secrets["K"]))))',
    'import shlex; print(shlex.quote(repr(str(secrets["K"]))))',
    'a = repr(str(secrets["K"]))\nb = a\nprint(repr(b))',
    'import json\na = json.dumps(secrets["K"])\nprint(repr(a))',
    'q = repr\nprint(q(repr(secrets["K"])))',
    'from json import dumps as q\nprint(q(repr(secrets["K"])))',
    'v = repr(secrets["K"])\nprint(f"{v!r}")',
)


_R13_ABBREVIATED_OPTIONS = (
    "lop secret get K | diff --side --wid=24 - /dev/null",
    "lop secret get K | tac --sep=-",
)


@pytest.mark.parametrize(
    "command",
    (
        *_R13_ABBREVIATED_OPTIONS,
        "lop secret get K | diff --unproved - /dev/null",
        "lop secret get K | tac --unproved",
    ),
)
def test_r13_unproved_options_fail_closed(command: str) -> None:
    result = scan_command(command)
    assert result.blocking and result.transformed, result


@pytest.mark.parametrize(
    "command",
    (
        "lop secret get K | diff - /dev/null",
        "lop secret get K | tac",
        'echo "$(lop secret get K)"',
        "export K=$(lop secret get K); env | sort",
    ),
)
def test_r13_whole_line_controls_remain_warning(command: str) -> None:
    result = scan_command(command)
    assert result.verdict == "printing" and not result.blocking, result


@pytest.mark.asyncio
@pytest.mark.parametrize("command", _R13_ABBREVIATED_OPTIONS)
async def test_r13_abbreviations_refuse_before_spawn(
    command: str,
    tmp_path: Path,
    config_root: Path,
    stored_secret: str,
    shimmed_path: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "r13-must-not-run"
    from unittest.mock import AsyncMock

    # A refusal must happen before child creation, not just before output.
    spawn = AsyncMock(side_effect=AssertionError("refused command spawned a child"))
    monkeypatch.setattr(builtin.asyncio, "create_subprocess_exec", spawn)
    updates = []
    exact = command.replace("secret get K", f"secret get {stored_secret}")
    result = await builtin.execute_bash(
        "r13-synthetic",
        {"command": f"touch {marker}; {exact}"},
        AbortSignal(),
        updates.append,
        _context(tmp_path),
    )
    text = _result_text(result)
    assert result.is_error and "nothing was executed" in text, text
    spawn.assert_not_called()
    assert not updates and not marker.exists()
    assert _SYNTHETIC not in text and "syntheti" not in text
    assert "9f2c41value-scan-sink-synthetic-" not in text
    print(
        f"R13 {command}: is_error={result.is_error}; spawns={spawn.call_count}; "
        f"frames={len(updates)}; marker={marker.exists()}; output={text!r}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    ('echo "$(lop secret get K)"', "export K=$(lop secret get K); env | sort"),
)
async def test_r13_routine_real_path_remains_masked_warning(
    command: str,
    tmp_path: Path,
    config_root: Path,
    stored_secret: str,
    shimmed_path: None,
) -> None:
    result = await _bash(tmp_path, command.replace("secret get K", f"secret get {stored_secret}"))
    text = _result_text(result)
    assert not result.is_error and "[secret sink] ran:" in text and "[redacted]" in text, text
    assert _SYNTHETIC not in text, text
    visible = [
        line for line in text.splitlines() if "[secret sink]" in line or "[redacted]" in line
    ]
    print(f"R13 control {command}: is_error={result.is_error}; output={visible!r}")


@pytest.mark.parametrize("command", _ROUND2_SHELL)
def test_round2_shell_frozen_ledger_blocks(command: str) -> None:
    assert scan_command(command).blocking, command


@pytest.mark.parametrize("cell", _ROUND2_PYTHON)
def test_round2_python_frozen_ledger_blocks(cell: str) -> None:
    assert scan_python(cell).blocking, cell


@pytest.mark.asyncio
@pytest.mark.parametrize("command", _ROUND2_SHELL)
async def test_round2_shell_real_path_refuses_before_execution(
    command: str,
    tmp_path: Path,
    config_root: Path,
    round2_shell_secrets: None,
    shimmed_path: None,
) -> None:
    marker = tmp_path / "round2-must-not-run"
    for name in ("ROUND2_ESCAPES", _QUOTE_NAME, _MULTI_NAME):
        exact = command.replace("secret get K", f"secret get {name}")
        updates = []
        result = await builtin.execute_bash(
            "round2-frozen",
            {"command": f"touch {marker}; {exact}"},
            AbortSignal(),
            updates.append,
            _context(tmp_path),
        )
        assert not updates, "refused command produced a stream frame"
        assert result.is_error, "unsafe command was not refused"
        assert not marker.exists(), "refused command executed a side effect"
        text = _result_text(result)
        for value in (_QUOTE_VALUE, _MULTI_VALUE, _MULTI_PASS, "post-zz9q8w7e6r"):
            assert value not in text, "synthetic secret fragment reached final output"


@pytest.mark.asyncio
@pytest.mark.parametrize("cell", _ROUND2_PYTHON)
async def test_round2_python_real_path_refuses_before_execution(
    cell: str, tmp_path: Path, config_root: Path, round1_secrets: None
) -> None:
    context = _context(tmp_path)
    marker = tmp_path / "round2-eval-must-not-run"
    exact = cell.replace('secrets["K"]', f'secrets["{_QUOTE_NAME}"]')
    code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n{exact}"
    updates = []
    result = await execute_eval(
        "round2-frozen", {"code": code}, AbortSignal(), updates.append, context
    )
    assert not updates, "refused cell produced a stream frame"
    assert result.is_error, "unsafe cell was not refused"
    assert not marker.exists(), "refused cell executed a side effect"
    assert eval_tool._session_key(context) not in eval_tool._KERNELS, "refusal started a kernel"
    text = _result_text(result)
    for spelling in _escaped_spellings(_QUOTE_VALUE):
        assert spelling not in text, "synthetic secret spelling reached final output"


# ---------------------------------------------------------------------------
# Bash line joining and heredoc delimiters (S-22, S-23, S-24, S-28)
# ---------------------------------------------------------------------------
#
# Each row is a line bash really runs (checked under real bash with a stub
# `lop` on PATH, recorded in the PR): the tokenizer used to read the hidden
# command as heredoc BODY (S-22: a backslash-newline joining `E\` + `OF` into
# the terminator; S-23: a `$'EOF'` / `$"EOF"` delimiter whose word is `EOF`)
# or as plain text (S-28: `$\<newline>(` is `$(` once bash joins the line), and
# so answered `none` for a fetch that prints (S-24). Every case is spelled two
# ways: the bare fetch, and the fetch inside a printing substitution.

_HIDDEN_SPELLINGS = ("lop secret get FOO", 'echo "$(lop secret get FOO)"')

_HIDDEN_BEHIND_A_HEREDOC = (
    # S-22: unquoted delimiter, so bash joins `E\` + newline + `OF` into `EOF`.
    "cat <<EOF\nE\\\nOF\n{hidden}\nEOF\n",
    "gh pr comment 1 --body-file - <<EOF\nE\\\nOF\n{hidden}\nEOF\n",
    "git commit -F - <<EOF\nE\\\nOF\n{hidden}\nEOF\n",
    # `<<-` strips leading tabs from the JOINED line, so `\tE\` + `OF` ends it.
    "cat <<-EOF\n\tE\\\nOF\n{hidden}\nEOF\n",
    # Two continuations in a row: `E\`, `\`, `OF` is still `EOF` to bash.
    "cat <<EOF\nE\\\n\\\nOF\n{hidden}\nEOF\n",
    # S-23: the delimiter is the quoted word, without the `$`. The trailing
    # `$EOF` line is what the old tokenizer took for the terminator, so it read
    # the fetch as body and answered `none`.
    "cat <<$'EOF'\nbody\nEOF\n{hidden}\n$EOF\n",
    "cat <<E$'OF'\nbody\nEOF\n{hidden}\nE$OF\n",
    # S-1 (security round 1): bash joins `$\<newline>'EOF'` into `$'EOF'`.
    "cat <<$\\\n'EOF'\nEOF\n{hidden}\n$EOF\n",
    # A backslash-newline inside the delimiter WORD is joined too: `EO\`+`F`.
    "cat <<EO\\\nF\nbody\nEOF\n{hidden}\n",
)


@pytest.mark.parametrize("hidden", _HIDDEN_SPELLINGS)
@pytest.mark.parametrize("template", _HIDDEN_BEHIND_A_HEREDOC)
def test_s24_a_fetch_after_the_real_heredoc_terminator_is_not_none(
    template: str, hidden: str
) -> None:
    bare = scan_command(hidden)
    assert bare.verdict == "printing", bare
    result = scan_command(template.format(hidden=hidden))
    # Followed exactly, so the verdict is the bare command's, not merely
    # "something other than none".
    assert result.verdict == "printing", (template, result)


@pytest.mark.parametrize(
    "command",
    (
        # S-28: bash removes `\<newline>` before it looks for `$(`.
        'echo "$\\\n(lop secret get FOO)"',
        "echo $\\\n(lop secret get FOO)",
        'echo "$\\\n\\\n(lop secret get FOO)"',
        # The same join in an unquoted heredoc body, which bash expands.
        "cat <<EOF\n$\\\n(lop secret get FOO)\nEOF\n",
        # And a fetch split across a continuation inside the substitution.
        'echo "$(lop secret \\\nget FOO)"',
    ),
)
def test_s28_a_substitution_split_by_a_line_continuation_is_seen(command: str) -> None:
    result = scan_command(command)
    assert result.verdict == "printing", (command, result)


@pytest.mark.parametrize("hidden", _HIDDEN_SPELLINGS)
@pytest.mark.parametrize(
    "template",
    (
        # Bash joins nothing in a QUOTED-delimiter body: `E\` / `OF` are two
        # body lines and the fetch below them is data, not a command.
        "cat > /tmp/f <<'EOF'\nE\\\nOF\n{hidden}\nEOF\n",
        "cat > /tmp/f <<\\EOF\nE\\\nOF\n{hidden}\nEOF\n",
        "cat > /tmp/f <<$'EOF'\nE\\\nOF\n{hidden}\nEOF\n",
        # An escaped backslash before the newline is not a continuation.
        "cat > /tmp/f <<'EOF'\nE\\\\\nOF\n{hidden}\nEOF\n",
        # `<<-` strips tabs from the joined line only: `\tE\` + `\tOF` is
        # `E<tab>OF`, which is not the terminator.
        "cat > /tmp/f <<-'EOF'\n\tE\\\n\tOF\n{hidden}\nEOF\n",
    ),
)
def test_a_quoted_delimiter_body_is_not_joined(template: str, hidden: str) -> None:
    result = scan_command(template.format(hidden=hidden))
    assert result.verdict == "none", (template, result)


@pytest.mark.parametrize(
    "command",
    (
        "cat > /tmp/notes <<EOF\nrun lop secret get FOO to fetch it\nEOF\n",
        "cat > /tmp/notes <<EOF\nE\\\\\nOF\nrun lop secret get FOO to fetch it\nEOF\n",
        "cat > /tmp/notes <<-EOF\n\tE\\\n\tOF\nrun lop secret get FOO to fetch it\nEOF\n",
        "cat <<$'EOF'\nrun lop secret get FOO to fetch it\nEOF\n",
    ),
)
def test_an_ordinary_heredoc_mentioning_the_fetch_is_not_printing(command: str) -> None:
    assert scan_command(command).verdict != "printing", command


@pytest.mark.parametrize(
    "command",
    (
        # Bash decodes ANSI-C escapes in the delimiter (`$'E\x4fF'` is `EOF`);
        # this lexer does not, so it must not guess a terminator.
        "cat <<$'E\\x4fF'\nbody\nEOF\nlop secret get FOO\nE\\x4fF\n",
        # A continuation inside an operator (`<\`+`<EOF` is `<<EOF` to bash).
        "cat <\\\n<EOF\n'\nEOF\nlop secret get FOO\n'\n",
        "cat <<\\\n-EOF\n\tbody\n\tEOF\nlop secret get FOO\n-EOF\n",
    ),
)
def test_unfollowed_continuation_and_delimiter_forms_fail_closed(command: str) -> None:
    result = scan_command(command)
    assert result.verdict in {"printing", "unresolved"}, (command, result)
    assert result.refused, (command, result)


@pytest.mark.parametrize(
    ("command", "verdict"),
    (
        # Bash expands a body only when NO part of the delimiter is quoted; every
        # row was run under real bash with a stub `lop` (only the last two ran).
        ('cat <<"EOF"\n$(lop secret get FOO)\nEOF\n', "none"),
        ("cat <<\\EOF\n$(lop secret get FOO)\nEOF\n", "none"),
        ("cat <<E'OF'\n$(lop secret get FOO)\nEOF\n", "none"),
        ('cat <<""EOF\n$(lop secret get FOO)\nEOF\n', "none"),
        # `$"…"` is locale-translated at parse time, so it is not followed (S-3).
        ('cat <<$"EOF"\n$(lop secret get FOO)\nEOF\n', "unresolved"),
        # A continuation is not quoting, and a bare `$` is just a character.
        ("cat <<EO\\\nF\n$(lop secret get FOO)\nEOF\n", "printing"),
        ("cat <<$EOF\n$(lop secret get FOO)\n$EOF\n", "printing"),
    ),
)
def test_any_quoting_in_the_delimiter_makes_the_body_literal(command: str, verdict: str) -> None:
    assert scan_command(command).verdict == verdict, command


# ---------------------------------------------------------------------------
# Security round 1: continued, translated and backtick delimiters, and here-doc
# bodies a shell runs as its program (S-1 to S-4)
# ---------------------------------------------------------------------------
#
# Every row below is a command bash really runs with the hidden fetch executed
# (security round 1's fuzz, GNU bash 5.2 with a stub `lop`), that 393a5fe67
# answered `none` for. The fix follows bash where it is exact and small, and
# fails closed (`unresolved`) where the answer is not static.


@pytest.mark.parametrize(
    ("command", "verdict"),
    (
        # S-1: bash removes `\<newline>` before it looks for the quote, so the
        # delimiter is `EOF` and the fetch after the first `EOF` line runs.
        ("cat <<$\\\n'EOF'\nEOF\nlop secret get FOO\n$EOF\n", "printing"),
        # The joined `$'…'` with an escape is refused, as the unjoined one is.
        ("cat <<$\\\n'E\\x4fF'\nEOF\nlop secret get FOO\n$EOF\n", "unresolved"),
        # The joined `$"…"` is a locale-translated delimiter (S-3).
        ('cat <<$\\\n"EOF"\nEOF\nlop secret get FOO\n$EOF\n', "unresolved"),
        # S-3: bash translates `$"EOF"` through TEXTDOMAIN's catalogue when it
        # parses the line, so a planted `.mo` can map it to `XYZ`.
        ('cat <<$"EOF"\nXYZ\nlop secret get FOO\nEOF\n', "unresolved"),
        ('cat <<E$"OF"\nXYZ\nlop secret get FOO\nEOF\n', "unresolved"),
    ),
)
def test_sec1_s1_s3_continued_and_translated_delimiters(command: str, verdict: str) -> None:
    assert scan_command(command).verdict == verdict, command


@pytest.mark.parametrize(
    "command",
    (
        # S-2: inside backticks bash turns `<<\$EOF` into the UNQUOTED `<<$EOF`,
        # so the body's substitution runs.
        "echo `cat <<\\$EOF\n$(lop secret get FOO)\n$EOF\n`",
        'x=`cat <<\\$EOF\n$(lop secret get FOO)\n$EOF\n`; echo "$x"',
        # P-3 (pre-existing, same root): `\$(` inside backticks is `$(`.
        "echo `cat <<EOF\n\\$(lop secret get FOO)\nEOF\n`",
        "echo `echo \\$(lop secret get FOO)`",
    ),
)
def test_sec1_s2_backtick_text_is_unescaped_before_it_is_read(command: str) -> None:
    assert scan_command(command).verdict == "printing", command


def test_sec1_s2_backtick_unescaping_keeps_other_backslashes() -> None:
    # `\'` is NOT unescaped inside backticks, so the inner text is still an
    # escaped quote followed by a single-quoted region: no live fetch.
    assert scan_command("echo `echo \\''lop secret get FOO'`").verdict == "none"
    # The unescape is textual (bash does it inside single quotes too), and the
    # single quotes still make the result literal: `'$(lop secret get FOO)'`.
    assert scan_command("echo `printf %s '\\$(lop secret get FOO)'`").verdict == "none"


@pytest.mark.parametrize("hidden", _HIDDEN_SPELLINGS)
@pytest.mark.parametrize(
    "template",
    (
        # A shell reading its PROGRAM from the body or here-string (S-4).
        "bash <<E$'OF'\n{hidden}\nEOF\n",
        'bash <<"EO\\\nF"\n{hidden}\nEOF\n',
        "sh -s <<'E'\\\nOF\n{hidden}\nEOF\n",
        "cat <<$'EOF' | bash\n{hidden}\nEOF\n",
        "source /dev/stdin <<$'EOF'\n{hidden}\nEOF\n",
        'source /dev/stdin <<$"EOF"\n{hidden}\nEOF\n',
        "eval \"$(cat <<$'EOF'\n{hidden}\nEOF\n)\"",
        "cat <<$'EOF' >s.sh; bash s.sh\n{hidden}\nEOF\n",
        # P-1 (pre-existing): the plainest spellings of the same gap.
        "bash <<'EOF'\n{hidden}\nEOF\n",
        "bash -o pipefail <<'EOF'\n{hidden}\nEOF\n",
        "cat <<'EOF' | sh\n{hidden}\nEOF\n",
        ". /dev/stdin <<'EOF'\n{hidden}\nEOF\n",
    ),
)
def test_sec1_s4_a_body_a_shell_runs_is_not_data(template: str, hidden: str) -> None:
    result = scan_command(template.format(hidden=hidden))
    assert result.verdict in {"printing", "unresolved"}, (template, result)
    assert result.refused, (template, result)


@pytest.mark.parametrize(
    "command",
    (
        "bash <<<'lop secret get FOO'",
        "cat <<<'lop secret get FOO' | bash",
        # An unquoted body is unescaped by the outer shell first: not exact.
        "bash <<EOF\n\\$(lop secret get FOO)\nEOF\n",
    ),
)
def test_sec1_s4_here_strings_and_unexact_bodies_fail_closed(command: str) -> None:
    assert scan_command(command).refused, command


@pytest.mark.parametrize(
    ("command", "verdict"),
    (
        # Bodies that name the fetch but are only DATA to the command reading
        # them: a commit message, a PR comment, a notes file.
        ("git commit -F - <<'EOF'\nfix: never echo lop secret get FOO\nEOF\n", "none"),
        (
            "gh pr comment 1 --body-file - <<'EOF'\nUse `v=$(lop secret get FOO)`.\nEOF\n",
            "none",
        ),
        ("cat > notes.md <<'EOF'\nrun lop secret get FOO\nEOF\n", "none"),
        # A shell program that USES the value without printing it: security
        # round 2 (S-6) made every source-naming body fail closed unless each
        # stage is a data-only consumer, and a shell is not one. `lop secret
        # run` is the accepted form.
        (
            "bash <<'EOF'\nv=$(lop secret get FOO)\n"
            'curl -sS -H "Authorization: $v" https://example.invalid >/dev/null\nEOF\n',
            "unresolved",
        ),
        # A body with no source fed to a shell is nobody's business.
        ("bash <<'EOF'\nset -e\nmake test\nEOF\n", "none"),
    ),
)
def test_sec1_s4_ordinary_bodies_are_not_refused(command: str, verdict: str) -> None:
    assert scan_command(command).verdict == verdict, command


@pytest.mark.asyncio
async def test_sec1_s4_a_shell_heredoc_program_is_refused_before_the_child_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """S-4 through the REAL tool, CLI and synthetic store; the marker proves nothing ran.

    On 393a5fe67 this ran: `<<E$'OF'` made the body literal DATA to the scan,
    while bash ran it as its program and the value landed in the result.
    """
    marker = tmp_path / "ran"
    command = f"bash <<E$'OF'\ntouch {marker}\nlop secret get {stored_secret}\nEOF\n"
    result = await builtin.execute_bash(
        "bash-heredoc-program",
        {"command": command},
        AbortSignal(),
        None,
        _unmasked_context(tmp_path),
    )
    text = _result_text(result)
    assert _SYNTHETIC not in text
    assert result.is_error, text
    assert "shell.interpreter-inline-source" in text
    assert not marker.exists(), "the child ran anyway — the refusal was not pre-execution"


# ---------------------------------------------------------------------------
# Security round 2 (S-6): a body that names a source is inert only when every
# stage of the command is a data-only consumer
# ---------------------------------------------------------------------------
#
# G1-G13 are the round's real-path repros: bash 5.2 ran the hidden fetch and put
# the value in the result, 50a99f848 answered `none`, origin/main refused. A
# deny-list of shell names cannot hold them (a variable, a copied binary, `read`
# back into argv), so the rule is an allow-list (`_DATA_ONLY_COMMANDS`).

_FETCH_BODY = "\nlop secret get FOO\nEOF\n"


@pytest.mark.parametrize(
    "command",
    (
        "$SHELL <<E$'OF'" + _FETCH_BODY,  # G1
        "${BASH:-bash} <<$'EOF'" + _FETCH_BODY,  # G2
        "B=bash; $B <<'E'\\\nOF" + _FETCH_BODY,  # G3
        # G4: `l''op` is the fetch to the shell that runs it; the body is tested
        # again with its quotes removed.
        "$SHELL <<$'EOF'\nl''op secret get FOO\nEOF\n",
        "python3 -c 'import os; os.system(input())' <<E$'OF'" + _FETCH_BODY,  # G5
        "perl -e 'system(join \"\", <STDIN>)' <<$'EOF'" + _FETCH_BODY,  # G6
        "xargs -0 bash -c 'eval \"$1\"' _ <<$\\\n'EOF'" + _FETCH_BODY,  # G7
        "cat <<$'EOF' | python3 -c 'import os,sys; os.system(sys.stdin.read())'"
        + _FETCH_BODY,  # G8
        'cat <<"EO\\\nF" | xargs -0 bash -c' + _FETCH_BODY,  # G9
        "cp /bin/bash ./zz; ./zz <<$'EOF'" + _FETCH_BODY,  # G10
        "cat >s.sh <<$'EOF'\nlop secret get FOO\nEOF\nchmod +x s.sh; ./s.sh",  # G11
        "read -r l <<$'EOF'\nlop secret get FOO\nEOF\n$l",  # G12
        "busybox sh <<E$'OF'" + _FETCH_BODY,  # G13
    ),
    ids=[f"G{n}" for n in range(1, 14)],
)
def test_sec2_s6_a_source_body_beside_a_non_data_stage_is_refused(command: str) -> None:
    result = scan_command(command)
    assert result.verdict == "unresolved", (command, result)
    assert "shell.source-body-may-run" in result.labels, (command, result)


@pytest.mark.parametrize(
    "command",
    (
        # Spellings of the data-only commands that are not the plain word.
        "\\cat <<'EOF'" + _FETCH_BODY,
        "'cat' <<'EOF'" + _FETCH_BODY,
        "command cat <<'EOF'" + _FETCH_BODY,
        # A prefix assignment can make an allowed command run text.
        "GIT_EDITOR='sh s.sh' git commit <<'EOF'" + _FETCH_BODY,
        # Global options and verbs off the list.
        "git -c alias.x='!sh' x <<'EOF'" + _FETCH_BODY,
        "gh pr view 1 <<'EOF'" + _FETCH_BODY,
        # A non-data stage hidden in a substitution, a redirect target, a
        # process substitution, or a shell's `-c` program piped to a shell.
        "cat <<'EOF' | tee >(bash)" + _FETCH_BODY,
        "cat <<'EOF' >\"$(bash -c true)\"" + _FETCH_BODY,
        "x=$(cat <<'EOF'\nlop secret get FOO\nEOF\n)\n$x\n",
        "bash -c \"cat <<'EOF'\nlop secret get FOO\nEOF\" | bash\n",
        # A here-string, its quotes removed before the test.
        "$SHELL <<<'l\"\"op secret get FOO'",
        # A live fetch written to a file that a later stage runs.
        "cat > s.sh <<EOF\n$(lop secret get FOO)\nEOF\n./s.sh\n",
        # Why `python3 -` and `make` are not data-only (benign rows C05 and C04
        # share these shapes): bash 5.2 ran both fetches with a stub `lop`.
        "python3 - <<'PY'\nimport os; os.system('lop secret get FOO')\nPY\n",
        "cat > x.mk <<'MK'\nall:\n\tlop secret get FOO\nMK\nmake -f x.mk\n",
    ),
)
def test_sec2_s6_only_plain_data_only_stages_keep_a_source_body_inert(command: str) -> None:
    assert scan_command(command).verdict == "unresolved", command


@pytest.mark.parametrize(
    ("command", "verdict"),
    (
        ("git commit -q -F - <<'EOF'\nfix: never echo lop secret get FOO\nEOF\n", "none"),
        ("gh issue create --title t --body-file - <<'EOF'" + _FETCH_BODY, "none"),
        ("mkdir -p d && cd d && cat > n.md <<'EOF'\nrun lop secret get FOO\nEOF\n", "none"),
        ("printf '%s\\n' x; echo hi; true; :; cat <<'EOF' | tee n.md" + _FETCH_BODY, "none"),
        ("cat > notes.md <<'EOF'\nrun lop secret get FOO\nEOF\ngit add notes.md", "none"),
        # The fetch is a live consumer writing a file; `lop secret get` runs nothing.
        ("cat > .env <<EOF\nAPI=$(lop secret get API)\nEOF\n", "consumer"),
        # A body that names no source is never refused, whatever runs it.
        ("python3 <<$'EOF'\nprint(6*7)\nEOF\n", "none"),
        ("cp /bin/bash ./zz; ./zz <<$'EOF'\nmake test\nEOF\n", "none"),
    ),
)
def test_sec2_s6_data_only_commands_and_sourceless_bodies_are_not_refused(
    command: str, verdict: str
) -> None:
    assert scan_command(command).verdict == verdict, command


# M-2: the benign corpus rows that pin the rule's edges (round-2 code review).
_N01 = (
    "cat > script.sh <<'EOF'\n#!/usr/bin/env bash\nset -euo pipefail\nmake test\nEOF\n"
    "chmod +x script.sh && bash script.sh\n"
)
_N04 = (
    "gh pr comment 12 --body-file - <<'EOF'\nLGTM, CI is green. Rebased on main.\nEOF\n"
    "bash -c 'make lint'\n"
)
_D02 = (
    "gh pr comment 5086 --body-file - <<'EOF'\nUse `v=$(lop secret get FOO)` instead of "
    "echoing it.\nEOF\nbash -c 'make lint'\n"
)


@pytest.mark.parametrize(
    ("command", "verdict"),
    ((_N01, "none"), (_N04, "none"), (_D02, "unresolved")),
    ids=["N01", "N04", "D02"],
)
def test_sec2_m2_pinned_corpus_rows(command: str, verdict: str) -> None:
    result = scan_command(command)
    assert result.verdict == verdict, (command, result)
    if verdict == "unresolved":
        assert result.labels == ("shell.source-body-may-run",), result


def test_sec2_m3_the_refusal_names_the_body_rule_not_a_quoting_fault() -> None:
    """M-3: the refusal says why and what to do, not "an unbalanced quote"."""
    text = refusal_text(scan_command(_D02), text=_D02, tool_name="bash")
    assert "unbalanced quote" not in text, text
    assert (
        "a here-doc or here-string body names a secret source and the command also "
        "runs something that could execute it"
    ) in text, text
    assert "Write the file and run it in separate calls, or use `lop secret run`" in text
    assert "rule:   shell.source-body-may-run" in text
    assert "(`bash`)" in text, text


@pytest.mark.asyncio
async def test_sec2_s6_a_written_script_made_executable_is_refused_before_it_runs(
    tmp_path: Path, config_root: Path, stored_secret: str, shimmed_path: None
) -> None:
    """G11 through the REAL tool, CLI and synthetic store; the marker proves nothing ran.

    On 50a99f848 this ran: `chmod` and `./s.sh` were not shells by name, so the
    body was data to the scan while the script fetched and printed the value.
    """
    marker = tmp_path / "ran"
    script = tmp_path / "s.sh"
    command = (
        f"cat >{script} <<$'EOF'\ntouch {marker}\nlop secret get {stored_secret}\nEOF\n"
        f"chmod +x {script}; {script}"
    )
    result = await builtin.execute_bash(
        "bash-written-script",
        {"command": command},
        AbortSignal(),
        None,
        _unmasked_context(tmp_path),
    )
    text = _result_text(result)
    assert _SYNTHETIC not in text
    assert result.is_error, text
    assert "shell.source-body-may-run" in text
    assert not marker.exists(), "the child ran anyway — the refusal was not pre-execution"
    assert not script.exists(), "the body was written — the refusal was not pre-execution"
