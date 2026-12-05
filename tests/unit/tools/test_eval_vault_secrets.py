"""Blind access to session Vault credentials in ``eval`` (Slice 6, S-6).

Runs against the REAL ``eval_worker.py`` subprocess (no fake kernel) to verify
every S-6 defense-in-depth layer:
- ``secrets["RADIENT_VAULT_*"]`` and ``secrets.get(...)`` return
  ``runtime.SecretValue`` usable functionally (e.g. ``hmac.new(tok.encode(), ...)``)
  while masking ``repr(tok)``,
- Desktop Code Memory (``complete_session_variables``) masks BOTH the
  ``SecretValue`` variable AND plain strings derived from it (via kernel-lifetime
  ``runtime._LEDGER`` registration),
- ``stdout``, ``stderr``, trailing expression results, ``display(...)``,
  streaming ``on_update`` frames, and crash fd-2 stderr tails ALL mask the
  canary (worker scrubbing + parent ``context.variables.redact``),
- ``session_credentials`` is popped out of the IPC request before ``_execute``
  and ``_LazySecrets._overlay`` is cleared unconditionally in ``finally:``,
- key enumeration (``keys()``, ``in``, ``len()``) exposes names without values.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
import pytest_asyncio

from local_operator.harness.types import ToolContext
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker
from local_operator.variables import VariableStore

SESSION = "eval-vault-secrets"
CANARY = "vault-eval-canary-8a7b6c5d4e3f"
USER_CANARY = "vault-eval-user-canary-9988"


@pytest_asyncio.fixture(autouse=True)
async def _clean_kernel_registry():
    eval_tool._KERNELS.clear()
    eval_tool._LOST_KERNELS.clear()
    eval_tool._ACTIVE_KERNELS.clear()
    eval_tool._CLOSE_ON_RETURN.clear()
    yield
    for kernel in list(eval_tool._KERNELS.values()):
        await eval_tool._close_kernel(kernel)
    eval_tool._KERNELS.clear()
    for task in list(eval_tool._CLOSING):
        task.cancel()


def _make_context(tmp_path) -> tuple[ToolContext, VariableStore]:
    store = VariableStore()
    store.store_credential("RADIENT_VAULT_DEPLOY", CANARY, "vault", trim=False)
    store.store_credential("RADIENT_VAULT_DEPLOY_USERNAME", USER_CANARY, "vault", trim=False)
    return ToolContext(cwd=str(tmp_path), session_id=SESSION, variables=store), store


@pytest.mark.asyncio
async def test_session_vault_secret_is_usable_in_eval_and_masked_everywhere(tmp_path) -> None:
    ctx, _store = _make_context(tmp_path)
    tool = eval_tool.build_eval_tool()
    streamed: list[str] = []

    def on_update(update: Any) -> None:
        streamed.append(repr(update))

    received: dict[str, str] = {}

    class _Receiver(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            received["auth"] = self.headers.get("Authorization", "")
            received["user"] = self.headers.get("X-Vault-User", "")
            ok = received["auth"] == f"Bearer {CANARY}" and received["user"] == USER_CANARY
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(b"ok" if ok else b"bad")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/check"

        # Cell 1: functional blind use against a real loopback HTTP consumer + key checks.
        code = f"""
import requests
tok = secrets["RADIENT_VAULT_DEPLOY"]
usr = secrets.get("RADIENT_VAULT_DEPLOY_USERNAME")
derived = "Bearer " + str(tok)
resp = requests.get(
    {url!r},
    headers={{"Authorization": f"Bearer {{tok}}", "X-Vault-User": usr}},
    timeout=5,
)
has_key = "RADIENT_VAULT_DEPLOY" in secrets
keys_seen = sorted(k for k in secrets.keys() if k.startswith("RADIENT_VAULT_"))
count_ok = len(secrets) >= 2
print("STATUS:", resp.status_code)
print("LEN:", len(tok))
print("KEYS:", keys_seen, has_key, count_ok)
"""
        result = await tool.execute("call-1", {"code": code}, None, on_update, ctx)
        assert result.is_error is False, result.text
        assert "STATUS: 200" in result.text
        assert f"LEN: {len(CANARY)}" in result.text
        assert "RADIENT_VAULT_DEPLOY" in result.text
        assert "RADIENT_VAULT_DEPLOY_USERNAME" in result.text
        assert received == {"auth": f"Bearer {CANARY}", "user": USER_CANARY}
        assert CANARY not in result.text
        assert USER_CANARY not in result.text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Cell 2: static secret-sink guard steers verbatim print (with scrubbing)
    # AND refuses a sliced print pre-execution so bytes can never be exfiltrated.
    steered = await tool.execute(
        "call-2a",
        {"code": 'print(secrets["RADIENT_VAULT_DEPLOY"])'},
        None,
        on_update,
        ctx,
    )
    assert "secret sink" in steered.text.lower()
    assert CANARY not in steered.text

    refused = await tool.execute(
        "call-2b",
        {"code": 'print(secrets["RADIENT_VAULT_DEPLOY"][:8])'},
        None,
        on_update,
        ctx,
    )
    assert refused.is_error is True
    assert "secret sink" in refused.text.lower()
    assert CANARY[:8] not in refused.text

    # Cell 3: runtime defense-in-depth scrubbing (SecretValue repr, stdout,
    # stderr, display, trailing expression, and streaming frames) via dynamic lookup.
    scrub_code = """
import sys
g = globals()
t = g["tok"]
u = g["usr"]
print("REPR:", repr(t), repr(u))
print("OUT:", t, u)
print("ERR:", t, file=sys.stderr)
display(t)
t
"""
    scrubbed = await tool.execute("call-3", {"code": scrub_code}, None, on_update, ctx)
    assert scrubbed.is_error is False, scrubbed.text
    assert "<secret RADIENT_VAULT_DEPLOY: [redacted]," in scrubbed.text
    assert "<secret RADIENT_VAULT_DEPLOY_USERNAME: [redacted]," in scrubbed.text
    assert CANARY not in scrubbed.text
    assert USER_CANARY not in scrubbed.text
    assert CANARY not in repr(scrubbed.details)
    assert USER_CANARY not in repr(scrubbed.details)
    assert all(CANARY not in chunk and USER_CANARY not in chunk for chunk in streamed)

    # Desktop Code Memory panel masks BOTH the SecretValue binding and the derived plain str!
    panel = await eval_tool.complete_session_variables(SESSION, "list")
    assert panel["ok"] is True
    by_key = {entry["key"]: entry for entry in panel["variables"]}
    assert "[redacted]" in by_key["tok"]["value"].lower()
    assert CANARY not in by_key["tok"]["value"]
    assert CANARY not in by_key["derived"]["value"]
    assert "[redacted]" in by_key["derived"]["value"].lower()
    assert CANARY not in repr(panel)
    assert USER_CANARY not in repr(panel)


@pytest.mark.asyncio
async def test_session_vault_secret_is_scrubbed_on_kernel_crash_stderr_tail(tmp_path) -> None:
    ctx, _store = _make_context(tmp_path)
    tool = eval_tool.build_eval_tool()

    # S-1 regression: place CANARY straddling the exact 2000-char crash stderr
    # tail boundary (never calling secrets[...] beforehand, exercising eager
    # _LEDGER + pre-slice parent redaction) so neither whole NOR half leaks!
    tail_pad = eval_tool._CRASH_STDERR_TAIL_CHARS - (len(CANARY) // 2)
    code = f"""
import os
payload = ("A" * 400) + {CANARY!r} + ("B" * {tail_pad})
os.write(2, payload.encode("utf-8"))
os._exit(1)
"""
    result = await tool.execute("call-crash", {"code": code}, None, None, ctx)
    assert result.is_error is True
    assert CANARY not in result.text
    assert CANARY[len(CANARY) // 2 :] not in result.text
    assert CANARY not in repr(result.details)


def test_handle_pops_session_credentials_hides_overlay_eagerly_registers_and_scrubs_failures() -> (
    None
):
    """S-1 regression: ``_handle`` pops ``session_credentials``, deletes
    ``raw_session_creds`` from its frame before ``_execute``, hides overlay off
    ``secrets._overlay``, eagerly registers values in ``runtime._LEDGER`` (so
    split-write ``_StreamingTextIO`` masks them), scrubs ``_TOOL_FAILURES``,
    and clears the overlay unconditionally in ``finally``."""

    import sys

    import local_operator.secrets.runtime as runtime

    ephemeral_canary = "s1-ephemeral-canary-77665544332211"
    seen_request_keys: list[set[str]] = []
    seen_overlay_inside: list[bool] = []
    seen_frame_locals: list[set[str]] = []
    seen_has_overlay_attr: list[bool] = []
    emitted_frames: list[str] = []
    ns: dict[str, Any] = {"secrets": eval_worker._LazySecrets()}

    orig_execute = eval_worker._execute

    def spy_execute(namespace: dict[str, Any], code: str):
        seen_request_keys.append(set(req.keys()))
        seen_overlay_inside.append("RADIENT_VAULT_X" in namespace["secrets"])
        seen_has_overlay_attr.append(hasattr(namespace["secrets"], "_overlay"))
        # Inspect caller (_handle) frame locals: raw_session_creds must be gone!
        frame = sys._getframe(1)
        seen_frame_locals.append(set(frame.f_locals.keys()))
        # Verify eager _LEDGER registration masks split-write streaming even
        # when user code never calls secrets["RADIENT_VAULT_X"]!
        stream = eval_worker._StreamingTextIO(4096, emitted_frames.append)
        mid = len(ephemeral_canary) // 2
        stream.write(ephemeral_canary[:mid])
        stream.write(ephemeral_canary[mid:])
        stream.release_held()
        # Simulate a failing tool() entry carrying the secret value.
        eval_worker._TOOL_FAILURES.append(
            {"name": "bash", "call_id": "tc-1", "text": f"failed with {ephemeral_canary}"}
        )
        raise RuntimeError(f"boom {ephemeral_canary}")

    eval_worker._execute = spy_execute
    req = {
        "op": "exec",
        "code": "1",
        "session_credentials": {"RADIENT_VAULT_X": ephemeral_canary},
    }
    try:
        response = eval_worker._handle(ns, req)
    finally:
        eval_worker._execute = orig_execute

    assert response["ok"] is False
    assert ephemeral_canary not in str(response.get("error") or "")
    assert "session_credentials" not in seen_request_keys[0]
    assert "raw_session_creds" not in seen_frame_locals[0]
    assert seen_has_overlay_attr == [False]
    assert seen_overlay_inside == [True]
    # Split-write stream masked without ever reading secrets["RADIENT_VAULT_X"].
    joined_stream = "".join(emitted_frames)
    assert ephemeral_canary not in joined_stream
    assert ephemeral_canary[: len(ephemeral_canary) // 2] not in joined_stream
    assert ephemeral_canary[len(ephemeral_canary) // 2 :] not in joined_stream
    assert ephemeral_canary in runtime._LEDGER.values()
    # _TOOL_FAILURES scrubbed before leaving _handle.
    assert response["tool_failures"]
    assert ephemeral_canary not in repr(response["tool_failures"])
    # Overlay was cleared unconditionally in finally:.
    assert "RADIENT_VAULT_X" not in ns["secrets"]
