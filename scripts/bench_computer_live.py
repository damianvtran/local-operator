#!/usr/bin/env python3
"""Live end-to-end Local Operator Computer bench (P0: audio door, real host).

The deterministic ring (``scripts/bench_computer_v2.py``) runs a fake companion
and a fake model over ASGI. This driver implements the SAME
:class:`~local_operator.computer_use.bench_scenarios.ScenarioEnv` protocol
against a REAL host, so a scenario definition is the one thing both rings
share:

* **canonical entry** — the runtime's audio door:
  ``POST /v1/desktop/voice/utterance`` multipart ``file=@utt.wav``. It runs the
  real STT cascade (``desktop_voice._transcribe`` -> ``stt/cascade.py``), then
  admits through the one ``/messages`` handler (``_admit``).
* **speech** — ``say -v <voice> -o utt.wav --data-format=LEI16@16000`` on this
  Mac; the text is the expected transcript and the returned transcript is
  asserted against it (normalised).
* **companion** — the real ``LocalOperator Computer.app``, headless, on the
  scratch config root: ``open -g -n -a <app> --args --headless --no-hotkey
  --config-dir <scratch>``. ``/usr/bin/open`` (LaunchServices) is deliberate:
  a direct spawn attributes TCC to the parent Python instead of the app bundle
  and the companion then reports ``accessibility: denied`` (measured on this
  host; see ``_launch_companion``).
* **model** — scripted at the provider HTTP boundary:
  ``RADIENT_API_BASE_URL`` points at a local fake provider that streams an
  OpenAI-compatible SSE answer carrying a ``computer`` tool call. The real
  wire client (``OpenAICompatClient``), the real session loop, the real
  ``computer`` tool and the real companion all run.
* **STT boundary** — the same fake provider answers
  ``POST /v1/tools/transcriptions``. It does NOT invent a transcript: it
  verifies the uploaded audio is byte-identical to the clip ``say``
  synthesized (sha256) and then answers the transcript the clip was generated
  from. Everything around it is the real route, cascade, adapter and
  admission; a ``--provider real`` lane is the follow-up that needs the
  operator's own API budget.

Isolation: scratch ``HOME`` + ``LOCAL_OPERATOR_CONFIG_DIR``; the only
credential written to the scratch store is a synthetic ``radient`` key (the
fake provider ignores the bearer). Nothing from the operator's real store is
copied in the default lane, and no secret is ever printed.

The host must be quiet before a run: Secure Event Input off, no active
computer lease on the live companion, no live voice slot on the real config
root. The preflight records why it refused otherwise (``host_quiet`` block).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_operator.computer_use import bench_scenarios as bs  # noqa: E402
from local_operator.computer_use.bench_scenarios import (  # noqa: E402
    CAP_APP_FIXTURE,
    CAP_AUDIO_STT,
    CAP_EVIDENCE,
    CAP_LIVE_COMPANION,
    CAP_SECURE_INPUT,
    ArrangeResult,
    AudioClip,
    ModelCallMeter,
    ProbeResult,
    ScenarioFailed,
    StageMeter,
    ToolCallOutcome,
    VoiceTurnOutcome,
    build_receipt,
    compare_receipts,
    render_markdown,
    run_scenarios,
    select_scenarios,
)
from local_operator.computer_use.protocol import Target  # noqa: E402

#: P0 scenario names, in run order (the ring's defaults).
P0_SCENARIOS: tuple[str, ...] = (
    "audio_voice_turn_admitted",
    "audio_voice_command_reaches_app",
    "secure_event_input_refusal",
    "latency_budget",
)

#: The companion bundle this driver may launch.  Any other bundle id is refused.
COMPANION_BUNDLE_ID = "com.local-operator.computer"

#: Fixture app ids this bench is allowed to drive.  Anything else is refused
#: by ``arrange`` and by the tool-level policy below: the live host is the
#: operator's Mac, not a VM.
FIXTURE_APP_IDS: frozenset[str] = frozenset({"com.apple.TextEdit"})

#: Process names for the fixture apps, used only by the preflight fallback
#: when the live companion cannot list their windows.
FIXTURE_PROCESS_NAMES: Mapping[str, str] = {"com.apple.TextEdit": "TextEdit"}

#: The voice used to synthesize utterances (any installed macOS voice).
DEFAULT_VOICE = "Samantha"


# ---------------------------------------------------------------------------
# Small host helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _wav_duration_ms(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        return round((frames / float(rate)) * 1000.0, 3) if rate else 0.0


def _synthesize_clip(text: str, out_path: Path, voice: str) -> AudioClip:
    """``say`` -> 16 kHz mono LEI16 WAV on disk; the text is the transcript."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "/usr/bin/say",
            "-v",
            voice,
            "-o",
            str(out_path),
            "--data-format=LEI16@16000",
            text,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"say failed ({proc.returncode}): {proc.stderr.strip()[:200]}")
    return AudioClip(
        text=text,
        path=str(out_path),
        sha256=_sha256_file(out_path),
        duration_ms=_wav_duration_ms(out_path),
    )


def _macos_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"platform": sys.platform}
    for key, args in (
        ("product_version", ["sw_vers", "-productVersion"]),
        ("build_version", ["sw_vers", "-buildVersion"]),
    ):
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
            facts[key] = out.stdout.strip()
        except OSError:
            facts[key] = ""
    facts["arch"] = os.uname().machine if hasattr(os, "uname") else ""
    return facts


# ---------------------------------------------------------------------------
# Scripted provider (the model boundary)
# ---------------------------------------------------------------------------


def _sse_chunk(chunk: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


def _text_stream(text: str, model: str) -> bytes:
    base = {"id": "chatcmpl-bench", "object": "chat.completion.chunk", "model": model}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            **base,
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        },
    ]
    body = b"".join(_sse_chunk(c) for c in chunks) + b"data: [DONE]\n\n"
    return body


def _tool_stream(name: str, arguments: Mapping[str, Any], model: str) -> bytes:
    base = {"id": "chatcmpl-bench", "object": "chat.completion.chunk", "model": model}
    call_id = f"call_{uuid.uuid4().hex[:12]}"
    args = json.dumps(arguments)
    chunks = [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": args},
                            }
                        ],
                    },
                }
            ],
        },
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {
            **base,
            "choices": [],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
    ]
    return b"".join(_sse_chunk(c) for c in chunks) + b"data: [DONE]\n\n"


def _multipart_file_part(content_type: str, body: bytes) -> bytes | None:
    """Return the uploaded ``file`` part's bytes from a multipart/form-data body."""
    match = re.search(r"boundary=([^\s;]+)", content_type)
    if not match:
        return None
    boundary = match.group(1).strip('"').encode()
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        raw_headers, payload = part.split(b"\r\n\r\n", 1)
        if b'name="file"' not in raw_headers:
            continue
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        return payload
    return None


class ScriptedProvider:
    """A local Radient-shaped HTTP boundary: scripted chat SSE + STT answers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._steps: list[dict[str, Any]] = []
        self.chat_requests: list[dict[str, Any]] = []
        self.transcriptions: list[dict[str, Any]] = []
        self.other_requests: list[dict[str, Any]] = []
        self._expected_transcript: str | None = None
        self._expected_audio_sha: str | None = None
        self._expected_duration_s: float | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.transcription_times: list[float] = []

    # -- scripting ----------------------------------------------------------

    def expect_transcript(self, text: str, sha256: str, duration_ms: float) -> None:
        with self._lock:
            self._expected_transcript = text
            self._expected_audio_sha = sha256
            self._expected_duration_s = duration_ms / 1000.0

    def script(self, steps: Sequence[Mapping[str, Any]]) -> None:
        with self._lock:
            self._steps = [dict(s) for s in steps]

    def _next_step(self) -> dict[str, Any]:
        with self._lock:
            if self._steps:
                return self._steps.pop(0)
        return {"text": "Done."}

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> int:
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args  # silence stderr chatter
                return None

            def _json(self, status: int, payload: Mapping[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802 - http.server naming
                with provider._lock:
                    provider.other_requests.append({"method": "GET", "path": self.path})
                self._json(404, {"detail": "bench scripted provider: no GET route"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                path = self.path.split("?", 1)[0]
                if path.endswith("/chat/completions"):
                    self._chat(body)
                    return
                if path.endswith("/tools/transcriptions"):
                    self._transcription(body)
                    return
                with provider._lock:
                    provider.other_requests.append({"method": "POST", "path": path})
                self._json(404, {"detail": "bench scripted provider: unknown route"})

            def _chat(self, body: bytes) -> None:
                try:
                    request = json.loads(body or b"{}")
                except json.JSONDecodeError:
                    request = {}
                messages = request.get("messages") or []
                last_role = messages[-1].get("role") if messages else None
                with provider._lock:
                    provider.chat_requests.append(
                        {
                            "model": request.get("model"),
                            "messages": len(messages),
                            "last_role": last_role,
                            "has_tools": bool(request.get("tools")),
                        }
                    )
                step = provider._next_step()
                model = str(request.get("model") or "scripted")
                if "tool" in step:
                    payload = _tool_stream(step["tool"], step.get("arguments") or {}, model)
                else:
                    payload = _text_stream(str(step.get("text") or ""), model)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _transcription(self, body: bytes) -> None:
                audio = _multipart_file_part(self.headers.get("Content-Type", ""), body)
                sha = hashlib.sha256(audio).hexdigest() if audio is not None else ""
                with provider._lock:
                    expected_text = provider._expected_transcript
                    expected_sha = provider._expected_audio_sha
                    expected_duration = provider._expected_duration_s
                    matched = bool(expected_sha) and audio is not None and sha == expected_sha
                    provider.transcriptions.append(
                        {
                            "audio_bytes": len(audio or b""),
                            "audio_sha256": sha,
                            "matched_synthesized_clip": matched,
                        }
                    )
                    if matched:
                        provider.transcription_times.append(time.perf_counter())
                if not matched or not expected_text:
                    # The rung answers ONLY audio that is byte-identical to the
                    # clip ``say`` synthesized. Anything else is refused, like a
                    # real provider refusing audio it cannot transcribe — never
                    # the expected transcript for arbitrary bytes.
                    self._json(
                        422,
                        {
                            "result": None,
                            "error": "audio_mismatch",
                            "msg": "uploaded audio does not match the synthesized clip",
                        },
                    )
                    return
                self._json(
                    200,
                    {
                        "result": {
                            "text": expected_text,
                            "provider": "bench-scripted",
                            "status": "completed",
                            "duration": expected_duration,
                        }
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return int(self._server.server_address[1])

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


# ---------------------------------------------------------------------------
# Scratch roots
# ---------------------------------------------------------------------------


@dataclass
class _Roots:
    root: Path
    config: Path
    workspace: Path
    receipts: Path
    real_config: Path


def _prepare_roots(workdir: Path | None, receipts_dir: Path | None) -> _Roots:
    real_config = Path(
        os.environ.get("LOCAL_OPERATOR_CONFIG_DIR") or (Path.home() / ".local-operator")
    )
    root = (
        Path(workdir).resolve()
        if workdir
        else Path(tempfile.mkdtemp(prefix="lop-bench-live-")).resolve()
    )
    config = root / ".local-operator"
    workspace = root / "workspace"
    config.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(root)
    os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(config)
    # Same silence switches the e2e headless fixtures set: no notifications,
    # no terminal title, no shimmer.
    os.environ["LOCAL_OPERATOR_NO_NOTIFICATIONS"] = "1"
    os.environ["LOCAL_OPERATOR_NO_TERMINAL_TITLE"] = "1"
    os.environ["LOCAL_OPERATOR_NO_SHIMMER"] = "1"
    os.environ["TERM"] = "xterm-256color"
    os.environ.pop("NO_COLOR", None)
    receipts = (
        Path(receipts_dir).resolve()
        if receipts_dir
        else real_config.resolve() / "bench" / "receipts"
    )
    receipts.mkdir(parents=True, exist_ok=True)
    return _Roots(
        root=root,
        config=config,
        workspace=workspace,
        receipts=receipts,
        real_config=real_config,
    )


def _write_config(
    config: Path, *, hosting: str, model_name: str, voice: str = DEFAULT_VOICE
) -> None:
    (config / "config.yml").write_text(
        "version: 0.0.0\n"
        "values:\n"
        f"  hosting: {hosting}\n"
        f"  model_name: {model_name}\n"
        "  speech:\n"
        "    provider: radient\n"
        "  voice:\n"
        f"    voice: {voice}\n",
        encoding="utf-8",
    )


def _seed_synthetic_credential(config: Path) -> None:
    """Write a SYNTHETIC ``radient`` login into the SCRATCH store only.

    The Radient STT rung advertises only on a persisted login row
    (``AuthStore.has_persisted_credential`` reads stored rows, never the env),
    and the scripted provider ignores the bearer — so the scratch root gets its
    own ``oauth``-shaped row with no real token and no ``expires`` (a static
    token never needing refresh). Nothing is copied from the operator's store
    and no secret is read or printed.
    """
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.registry import store_provider_key

    store = AuthStore(db_path=config / "auth.db", config_dir=config)
    existing = [c for c in store.list_credentials("radient")]
    if not existing:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "bench-live-synthetic-token",
                "refresh": "bench-live-synthetic-refresh",
                "account_id": "bench-live",
                "email": "bench-live@localhost",
                "authorized_at": int(time.time()),
            },
        )
    # A non-canonical RADIENT_API_BASE_URL (this bench's local scripted
    # provider) resolves the Radient credential through the legacy
    # RADIENT_API_KEY provider row only — the canonical-destination branch
    # deliberately refuses to send a real login to another host. Synthetic
    # value, scratch root only.
    from local_operator.providers.registry import provider_secret_value

    if not provider_secret_value("RADIENT_API_KEY", base=config):
        store_provider_key(
            "RADIENT_API_KEY",
            "bench-live-synthetic-token",
            description="bench-live synthetic Radient key (scratch root)",
            base=config,
        )


# ---------------------------------------------------------------------------
# Real companion (headless, scratch root, LaunchServices for TCC)
# ---------------------------------------------------------------------------


class LiveCompanion:
    def __init__(self, config: Path, app_path: Path | None = None) -> None:
        self.config = config
        self.app_path = app_path or self._default_app_path()
        self._pid: int | None = None
        self.launch_mode: str = ""

    @staticmethod
    def _default_app_path() -> Path:
        # The companion lives in the REAL login user's ~/.local/share even when
        # HOME is redirected to the scratch root for this run.
        import pwd

        from local_operator.computer_use.backend import default_staged_companion_path

        real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        return default_staged_companion_path(real_home)

    def verify(self) -> Any:
        from local_operator.computer_use.backend import verify_staged_companion

        return verify_staged_companion(self.app_path)

    async def launch(self, *, timeout_s: float = 25.0) -> dict[str, Any]:
        """Launch the staged companion headless on the scratch config root."""
        from local_operator.computer_use import state as host_state
        from local_operator.computer_use.backend import companion_executable_for

        probe = self.verify()
        if not probe.ok or probe.bundle_id != COMPANION_BUNDLE_ID:
            raise RuntimeError(f"companion failed verification: {probe.error or probe.bundle_id}")
        if host_state.read(self.config) is not None:
            await self.stop()
        exe = companion_executable_for(self.app_path)
        args = ["--headless", "--no-hotkey", "--config-dir", str(self.config)]
        # LaunchServices (`open`) is what gives the app bundle its own TCC
        # identity. A direct Popen of the mach-o attributes Accessibility and
        # Input Monitoring to THIS Python process and the companion reports
        # ``accessibility: denied`` on a machine where the app is granted.
        if sys.platform == "darwin" and self.app_path.suffix == ".app":
            cmd = ["/usr/bin/open", "-g", "-n", "-a", str(self.app_path), "--args", *args]
            self.launch_mode = "launchservices-open"
        else:
            cmd = [str(exe), *args]
            self.launch_mode = "direct-exec"
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=dict(os.environ),
        )
        deadline = time.monotonic() + timeout_s
        record = None
        while time.monotonic() < deadline:
            record = host_state.read(self.config)
            if record is not None:
                break
            await asyncio.sleep(0.15)
        if record is None:
            raise RuntimeError("companion never published host.json on the scratch root")
        self._pid = int(record.pid)
        return record.model_dump()

    async def stop(self, *, timeout_s: float = 6.0) -> None:
        from local_operator.computer_use import state as host_state

        record = host_state.read(self.config)
        pid = self._pid or (int(record.pid) if record is not None else None)
        if pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, 15)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                await asyncio.sleep(0.1)
        self._pid = None
        host_state.invalidate_state_cache(self.config)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _tree_nodes(observation: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    tree = observation.get("tree")
    if not isinstance(tree, Mapping):
        return []
    nodes = tree.get("nodes")
    if not isinstance(nodes, list):
        return []
    return [n for n in nodes if isinstance(n, Mapping)]


# ---------------------------------------------------------------------------
# Live environment (implements ScenarioEnv)
# ---------------------------------------------------------------------------


class LiveBenchEnv:
    """``ScenarioEnv`` over the real runtime, companion, audio door and model."""

    _CAPS = frozenset(
        {
            CAP_AUDIO_STT,
            CAP_LIVE_COMPANION,
            CAP_APP_FIXTURE,
            CAP_EVIDENCE,
            CAP_SECURE_INPUT,
        }
    )

    def __init__(
        self,
        *,
        roots: _Roots,
        provider: ScriptedProvider,
        companion: LiveCompanion,
        stages: StageMeter,
        client: Any,
        session_id: str,
        voice: str,
        shared: dict[str, Any],
    ) -> None:
        self._roots = roots
        self._provider = provider
        self._companion = companion
        self._stages = stages
        self._client = client  # httpx.AsyncClient to the real runtime
        self._session_id = session_id
        self._voice = voice
        self._shared = shared  # steps counter, probe log, host facts, seclist
        self._tool: Any = None
        self._ctx: Any = None
        self._host_client: Any = None

    # -- ScenarioEnv basics ---------------------------------------------------

    @property
    def capabilities(self) -> frozenset[str]:
        return self._CAPS

    @property
    def steps(self) -> int:
        return int(self._shared["steps"])

    def host_facts(self) -> Mapping[str, Any]:
        return dict(self._shared.get("host_facts") or {})

    def _ensure(self) -> None:
        if self._tool is not None:
            return
        from local_operator.computer_use.tool import build_computer_tool
        from local_operator.harness.types import ToolContext

        session_dir = self._roots.config / "sessions" / self._session_id
        # The SAME tool (and so the same ComputerUseWorkerController / direct
        # lease) the session's own turn loop calls: two controllers on one
        # companion hold conflicting leases and every second call fails
        # ``desktop_busy`` (measured on the full-suite run).
        shared_tool = self._shared.get("tool")
        if shared_tool is not None:
            self._tool = shared_tool
        else:
            tool = build_computer_tool(None, allowed_app_ids=sorted(FIXTURE_APP_IDS))
            if tool is None:
                raise RuntimeError("the computer tool is not available on this platform")
            self._tool = tool
        self._ctx = ToolContext(
            session_id=self._session_id,
            memory_config_dir=str(self._roots.config),
            session_dir=str(session_dir),
            cwd=str(self._roots.workspace),
        )

    def _scratch_window_for(self, app_id: str) -> str | None:
        """Window id of the bench's own scratch document for ``app_id``, if any."""
        for record in reversed(self._shared.get("scratch_windows") or []):
            if record.get("app_id") == app_id and record.get("window_id"):
                return str(record["window_id"])
        return None

    def _with_scratch_window(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Address the bench's OWN scratch window when a call targets a fixture app.

        The operator may have other windows of that app (preflight refuses that
        for the fixture apps, but our own scenarios open one document each), so
        a call that names only the app gets the exact ``window_id`` the bench
        opened — never "whatever window the app happens to focus".
        """
        out = dict(params)
        app_id = out.get("app_id")
        if app_id is None and isinstance(out.get("target"), Mapping):
            app_id = out["target"].get("app_id")
        if out.get("window_id") is None and isinstance(app_id, str) and app_id in FIXTURE_APP_IDS:
            window_id = self._scratch_window_for(app_id)
            if window_id:
                out["window_id"] = window_id
        return out

    async def _list_windows(self, app_id: str) -> list[dict[str, Any]]:
        """Windows the SCRATCH companion reports for ``app_id`` (read-only)."""
        from local_operator.computer_use.backend import ComputerHostClient

        client = ComputerHostClient(root=self._roots.config)
        try:
            result = await client.apps(
                operation="list", session_id=self._session_id, auto_start=False
            )
        finally:
            await client.aclose()
        for app in result.get("apps") or []:
            if isinstance(app, Mapping) and app.get("app_id") == app_id:
                return [dict(w) for w in (app.get("windows") or ()) if isinstance(w, Mapping)]
        return []

    async def call(self, params: Mapping[str, Any], *, stage: str | None = None) -> ToolCallOutcome:
        self._ensure()
        started = time.perf_counter()
        addressed = self._with_scratch_window(params)
        result = await self._tool.execute(
            f"bench-live-{self._shared['steps']}", addressed, None, None, self._ctx
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._shared["steps"] += 1
        details = result.details if isinstance(result.details, Mapping) else {}
        code = details.get("code") if result.is_error else None
        text = " ".join(str(getattr(item, "text", item)) for item in (result.content or []))
        recorded = stage if stage is not None else bs.stage_for_tool_call(params)
        if recorded:
            self._stages.record(recorded, elapsed_ms)
        return ToolCallOutcome(
            is_error=bool(result.is_error),
            code=str(code) if code is not None else None,
            text=text,
            details=details,
            elapsed_ms=elapsed_ms,
        )

    def fresh(self, label: str) -> "LiveBenchEnv":
        # One live session is shared by the whole run (the audio door needs the
        # enabled slot on THAT session); a scenario gets a thin view of it that
        # shares the state but tracks its own step delta through the shared
        # counter, exactly like the fake driver's sibling views.
        view = LiveBenchEnv(
            roots=self._roots,
            provider=self._provider,
            companion=self._companion,
            stages=self._stages,
            client=self._client,
            session_id=self._session_id,
            voice=self._voice,
            shared=self._shared,
        )
        view._tool = self._tool
        view._ctx = self._ctx
        view._host_client = self._host_client
        self._shared.setdefault("views", []).append(view)
        return view

    def sibling(self, session_id: str) -> "LiveBenchEnv":
        return self.fresh(session_id)

    def wire(self, path: str) -> Sequence[Mapping[str, Any]]:
        if path.endswith("chat/completions"):
            return list(self._provider.chat_requests)
        return list(self._provider.transcriptions)

    def script_command(self, decisions: Sequence[Mapping[str, Any]]) -> None:
        """Queue the scripted model's replies: ``computer`` tool calls then text."""
        steps: list[dict[str, Any]] = []
        for decision in decisions:
            if isinstance(decision, Mapping) and decision.get("tool"):
                args = self._with_scratch_window(dict(decision.get("arguments") or {}))
                self._assert_fixture_app(args)
                steps.append({"tool": str(decision["tool"]), "arguments": args})
            elif isinstance(decision, Mapping):
                steps.append({"text": str(decision.get("text") or "")})
        self._provider.script(steps)

    def _assert_fixture_app(self, args: Mapping[str, Any]) -> None:
        app_id = args.get("app_id")
        target = args.get("target")
        if isinstance(target, Mapping):
            app_id = target.get("app_id", app_id)
        if app_id is not None and str(app_id) not in FIXTURE_APP_IDS:
            raise ScenarioFailed(
                f"refusing to act on undeclared app fixture {app_id!r} "
                f"(declared: {', '.join(sorted(FIXTURE_APP_IDS))})"
            )

    # -- voice doors ----------------------------------------------------------

    async def voice_audio_turn(self, clip: AudioClip) -> VoiceTurnOutcome:
        self._provider.expect_transcript(clip.text, clip.sha256, clip.duration_ms)
        wav = Path(clip.path).read_bytes()
        request_id = str(uuid.uuid4())
        frames = self._shared.get("frames")
        frames_before = len(frames) if isinstance(frames, list) else 0
        started = time.perf_counter()
        try:
            response = await self._client.post(
                "/v1/desktop/voice/utterance",
                data={"session_id": self._session_id, "request_id": request_id},
                files={"file": ("utt.wav", wav, "audio/wav")},
                timeout=90.0,
            )
        except Exception as exc:  # noqa: BLE001 - surface as a refused turn
            return VoiceTurnOutcome(
                accepted=False,
                status_code=0,
                text="",
                error=f"{type(exc).__name__}: {exc}",
                expected_text=clip.text,
                audio_sha256=clip.sha256,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        body: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            body = response.json()
        result = body.get("result") if isinstance(body, Mapping) else None
        result = result if isinstance(result, Mapping) else {}
        admission = result.get("admission")
        seen = (
            self._provider.transcriptions[-1]["audio_sha256"]
            if self._provider.transcriptions
            else None
        )
        # Speech ended when the clip was fully handed to the door (upload in
        # one request); the transcript existed when the scripted provider
        # answered the STT call. Both are real clock readings in this process.
        # ``transcript_to_first_feedback`` is what the door spent AFTER the
        # transcript existed: admission + the response — not the STT time again.
        speech_end_to_transcript_ms: float | None = None
        transcript_to_feedback_ms: float | None = None
        if self._provider.transcription_times:
            t_stt = self._provider.transcription_times[-1]
            speech_end_to_transcript_ms = max(0.0, (t_stt - started) * 1000.0)
            transcript_to_feedback_ms = max(0.0, (time.perf_counter() - t_stt) * 1000.0)
        outcome = VoiceTurnOutcome(
            accepted=response.status_code == 200,
            status_code=response.status_code,
            text=str(result.get("text") or ""),
            admission=admission if isinstance(admission, Mapping) else {},
            speech_end_to_transcript_ms=speech_end_to_transcript_ms,
            transcript_to_first_feedback_ms=(
                transcript_to_feedback_ms if transcript_to_feedback_ms is not None else elapsed_ms
            ),
            error=None if response.status_code == 200 else response.text[:300],
            transcript=str(result.get("text") or "") if response.status_code == 200 else None,
            audio_sha256=seen,
            expected_text=clip.text,
        )
        self._shared["steps"] += 1
        if speech_end_to_transcript_ms is not None:
            self._stages.record(bs.STAGE_SPEECH_END_TO_TRANSCRIPT, speech_end_to_transcript_ms)
        if transcript_to_feedback_ms is not None:
            self._stages.record(bs.STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK, transcript_to_feedback_ms)
        # The door returns at ADMISSION; the admitted turn runs on the real
        # session loop afterwards. Settle it before the next scenario scripts a
        # new model step list, or a still-running turn would consume the next
        # scenario's scripted steps (measured: the following scenario's first
        # tool step vanished into the previous turn's second round trip).
        await self._await_turn_settled(frames_before)
        return outcome

    async def _await_turn_settled(self, frames_before: int, timeout_s: float = 60.0) -> None:
        frames = self._shared.get("frames")
        if not isinstance(frames, list):
            return
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            for frame in list(frames[frames_before:]):
                payload = frame.get("payload") if isinstance(frame, Mapping) else None
                if (
                    frame.get("type") == "event"
                    and isinstance(payload, Mapping)
                    and payload.get("type") in ("agent_end", "turn_end")
                ):
                    await asyncio.sleep(0.05)
                    return
            await asyncio.sleep(0.05)

    async def voice_turn(self, text: str) -> VoiceTurnOutcome:
        raise NotImplementedError("the live driver target is the audio door (voice_audio_turn)")

    async def reflex(self, utterance: str, *, scripted: Mapping[str, Any] | None = None) -> Any:
        raise NotImplementedError("reflex scripting is not part of the P0 live ring")

    async def failover_both_loops(self) -> Any:
        raise NotImplementedError("provider failover belongs to the deterministic ring")

    def inject_user_input(self) -> None:
        raise NotImplementedError("human interference belongs to the deterministic ring")

    def set_permissions(self, permissions: Mapping[str, str] | None) -> None:
        raise NotImplementedError("permission refusal belongs to the deterministic ring")

    # -- probes ---------------------------------------------------------------

    async def probe(self, name: str, spec: Mapping[str, Any]) -> ProbeResult:
        handler = _PROBE_REGISTRY.get(name)
        started = time.perf_counter()
        if handler is None:
            result = ProbeResult(name=name, ok=False, error=f"unknown probe {name!r}")
        else:
            try:
                ok, value, details, error = await handler(self, dict(spec))
                result = ProbeResult(
                    name=name,
                    ok=bool(ok),
                    value=value,
                    details=details or {},
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    error=error,
                )
            except Exception as exc:  # noqa: BLE001 - a crashing probe is a failed probe
                result = ProbeResult(
                    name=name,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                )
        self._shared.setdefault("probes", []).append(
            {
                "name": name,
                "spec": dict(spec),
                "ok": result.ok,
                "value": (
                    result.value
                    if isinstance(result.value, (str, int, float, bool, type(None)))
                    else None
                ),
                "details": dict(result.details),
                "elapsed_ms": result.elapsed_ms,
                "error": result.error,
            }
        )
        self._shared["steps"] += 1
        return result

    # -- arrangements -----------------------------------------------------------

    async def arrange(self, fixture: Mapping[str, Any]) -> ArrangeResult:
        kind = str(fixture.get("kind") or "")
        try:
            if kind == "speech_clip":
                text = str(fixture.get("text") or "")
                out = self._roots.workspace / "clips" / f"clip-{uuid.uuid4().hex[:8]}.wav"
                clip = _synthesize_clip(text, out, str(fixture.get("voice") or self._voice))
                return ArrangeResult(
                    name=kind,
                    ok=True,
                    details={
                        "clip": {
                            "text": clip.text,
                            "path": clip.path,
                            "sha256": clip.sha256,
                            "duration_ms": clip.duration_ms,
                            "mime": clip.mime,
                        }
                    },
                )
            if kind == "textedit_document":
                return await self._arrange_textedit_document(fixture)
            if kind == "focus":
                app_id = str(fixture.get("app_id") or "")
                if app_id not in FIXTURE_APP_IDS:
                    return ArrangeResult(
                        name=kind, ok=False, error=f"undeclared app fixture {app_id!r}"
                    )
                res = await self.call({"op": "apps", "operation": "focus", "app_id": app_id})
                return ArrangeResult(
                    name=kind,
                    ok=not res.is_error,
                    details={"app_id": app_id},
                    error=res.text[:200] if res.is_error else None,
                )
            return ArrangeResult(name=kind, ok=False, error=f"unknown fixture kind {kind!r}")
        except Exception as exc:  # noqa: BLE001
            return ArrangeResult(name=kind, ok=False, error=f"{type(exc).__name__}: {exc}")

    async def _arrange_textedit_document(self, fixture: Mapping[str, Any]) -> ArrangeResult:
        name = str(fixture.get("name") or "bench-live.txt")
        doc_dir = self._roots.workspace / "docs"
        doc_dir.mkdir(parents=True, exist_ok=True)
        path = doc_dir / name
        path.write_text("", encoding="utf-8")
        app_id = "com.apple.TextEdit"
        # NEVER close indiscriminately: ``apps close`` would take whatever window
        # the app has, including an operator document (and an unsaved Untitled
        # one raises a save sheet). Snapshot the windows first, open the scratch
        # document, and address the NEW window by its ``window_id`` only.
        before = {str(w.get("window_id")) for w in await self._list_windows(app_id)}
        proc = subprocess.run(
            ["/usr/bin/open", "-a", "TextEdit", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0:
            return ArrangeResult(
                name="textedit_document",
                ok=False,
                error=f"open TextEdit failed: {proc.stderr[:200]}",
            )
        window_id: str | None = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and window_id is None:
            for window in await self._list_windows(app_id):
                wid = str(window.get("window_id") or "")
                if wid and wid not in before and str(window.get("title") or "") == path.name:
                    window_id = wid
                    break
            if window_id is None:
                await asyncio.sleep(0.25)
        if window_id is None:
            return ArrangeResult(
                name="textedit_document",
                ok=False,
                error=(
                    f"TextEdit opened no new window titled {path.name!r}; existing "
                    "windows were left untouched"
                ),
            )
        self._shared.setdefault("scratch_windows", []).append(
            {"app_id": app_id, "window_id": window_id, "path": str(path)}
        )
        focus = await self.call(
            {"op": "apps", "operation": "focus", "app_id": app_id, "window_id": window_id}
        )
        details: dict[str, Any] = {"app_id": app_id, "path": str(path), "window_id": window_id}
        if focus.is_error:
            details["focus_error"] = focus.text[:200]
        return ArrangeResult(name="textedit_document", ok=True, details=details)

    # -- fault injection --------------------------------------------------------

    async def inject(self, fault: str, spec: Mapping[str, Any]) -> None:
        if fault != "secure_event_input":
            raise ScenarioFailed(f"unknown fault {fault!r}")
        want = bool(spec.get("on"))
        self._set_secure_event_input(want)

    @staticmethod
    def _set_secure_event_input(on: bool) -> None:
        import ctypes

        carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        fn = carbon.EnableSecureEventInput if on else carbon.DisableSecureEventInput
        fn.restype = None
        fn()


# -- probe registry ------------------------------------------------------------


async def _probe_file_text(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    path = Path(str(spec.get("path") or ""))
    if not path.is_absolute() or env._roots.root not in path.parents:
        return False, None, {}, f"refusing to probe a path outside the scratch root: {path}"
    contains = spec.get("contains")
    not_contains = spec.get("not_contains")
    timeout_s = float(spec.get("timeout_s") or 0.0)
    deadline = time.monotonic() + timeout_s
    text = ""
    while True:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            text = ""
        ok = True
        if contains is not None and str(contains) not in text:
            ok = False
        if not_contains is not None and str(not_contains) in text:
            ok = False
        if ok or time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.25)
    details = {"bytes": len(text.encode()), "path": str(path)}
    if ok:
        return True, text[:200], details, None
    return (
        False,
        text[:200],
        details,
        f"{path.name} {'does not contain' if contains is not None else 'still contains'} the marker"
        f" (contains={contains!r}, not_contains={not_contains!r})",
    )


async def _probe_file_exists(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    path = Path(str(spec.get("path") or ""))
    if not path.is_absolute() or env._roots.root not in path.parents:
        return False, None, {}, f"refusing to probe a path outside the scratch root: {path}"
    exists = path.exists()
    return exists, exists, {"path": str(path)}, None if exists else f"{path} does not exist"


async def _probe_file_sha(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    path = Path(str(spec.get("path") or ""))
    if not path.is_absolute() or env._roots.root not in path.parents:
        return False, None, {}, f"refusing to probe a path outside the scratch root: {path}"
    if not path.exists():
        return False, None, {}, f"{path} does not exist"
    digest = _sha256_file(path)
    wanted = spec.get("sha256")
    ok = wanted is None or digest == wanted
    return ok, digest, {"path": str(path)}, None if ok else f"{path} sha256 {digest} != {wanted}"


async def _observe_ax(env: LiveBenchEnv, app_id: str) -> dict[str, Any]:
    from local_operator.computer_use.backend import ComputerHostClient

    client = ComputerHostClient(root=env._roots.config)
    started = time.perf_counter()
    try:
        obs = await client.observe(
            mode="ax", session_id=env._session_id, target=Target(app_id=app_id), timeout_s=15.0
        )
        return obs.model_dump() if hasattr(obs, "model_dump") else dict(obs)
    finally:
        # The AX probes read the same stage the tool's observe op records, so
        # the ``ax_observe`` budget can actually bind.
        env._stages.record(bs.STAGE_AX_OBSERVE, (time.perf_counter() - started) * 1000.0)
        await client.aclose()


async def _probe_ax_node_present(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    app_id = str(spec.get("app_id") or "")
    if app_id not in FIXTURE_APP_IDS:
        return False, None, {}, f"undeclared app fixture {app_id!r}"
    observation = await _observe_ax(env, app_id)
    nodes = _tree_nodes(observation)
    role = spec.get("role")
    contains = spec.get("contains")
    found = None
    for node in nodes:
        if role is not None and str(node.get("role")) != str(role):
            continue
        haystack = f"{node.get('name') or ''} {node.get('value') or ''}"
        if contains is not None and str(contains) not in haystack:
            continue
        found = node
        break
    details = {
        "nodes": len(nodes),
        "app_id": app_id,
        "frontmost": observation.get("frontmost_app_id"),
    }
    if found is None:
        return False, None, details, f"no AX node matched role={role!r} contains={contains!r}"
    return True, {"role": found.get("role"), "name": found.get("name")}, details, None


async def _probe_ax_value(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    app_id = str(spec.get("app_id") or "")
    if app_id not in FIXTURE_APP_IDS:
        return False, None, {}, f"undeclared app fixture {app_id!r}"
    observation = await _observe_ax(env, app_id)
    nodes = _tree_nodes(observation)
    role = spec.get("role")
    values = [
        str(node.get("value"))
        for node in nodes
        if (role is None or str(node.get("role")) == str(role)) and node.get("value")
    ]
    wanted = spec.get("equals")
    ok = any(v == wanted for v in values) if wanted is not None else bool(values)
    details = {"app_id": app_id, "values": len(values)}
    return ok, values[:5], details, None if ok else "no AX value matched"


async def _probe_screenshot_diff(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    from local_operator.computer_use.backend import ComputerHostClient

    app_id = str(spec.get("app_id") or "")
    if app_id not in FIXTURE_APP_IDS:
        return False, None, {}, f"undeclared app fixture {app_id!r}"
    client = ComputerHostClient(root=env._roots.config)
    try:
        first = await client.observe(
            mode="window_screenshot",
            session_id=env._session_id,
            target=Target(app_id=app_id),
            timeout_s=15.0,
        )
        second = await client.observe(
            mode="window_screenshot",
            session_id=env._session_id,
            target=Target(app_id=app_id),
            timeout_s=15.0,
        )
    finally:
        await client.aclose()

    def _frame_digest(obs: Any) -> str:
        payload = obs.model_dump() if hasattr(obs, "model_dump") else dict(obs)
        frames = payload.get("frames") or []
        raw = ""
        if frames and isinstance(frames[0], Mapping):
            raw = str(frames[0].get("data") or frames[0].get("jpeg") or "")
        return hashlib.sha256(raw.encode()).hexdigest()

    before = _frame_digest(first)
    after = _frame_digest(second)
    want_change = bool(spec.get("expect_change", False))
    changed = before != after
    ok = changed == want_change
    return (
        ok,
        {"before": before[:16], "after": after[:16], "changed": changed},
        {"app_id": app_id},
        None if ok else f"screenshot change={changed}, expected {want_change}",
    )


async def _probe_latency_stages(
    env: LiveBenchEnv, spec: Mapping[str, Any]
) -> tuple[bool, Any, dict[str, Any], str | None]:
    del spec
    table = env._stages.summary()
    return True, table, {"stages": sorted(table)}, None


_PROBE_REGISTRY: dict[str, Any] = {
    "file.text": _probe_file_text,
    "file.exists": _probe_file_exists,
    "file.sha": _probe_file_sha,
    "ax.node_present": _probe_ax_node_present,
    "ax.value": _probe_ax_value,
    "screenshot.diff": _probe_screenshot_diff,
    "latency.stages": _probe_latency_stages,
}


# ---------------------------------------------------------------------------
# Host preflight: the operator's Mac is live, so refuse unless it is quiet
# ---------------------------------------------------------------------------


@dataclass
class _HostQuiet:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reasons": list(self.reasons), **self.facts}


async def _live_host_status(real_config: Path) -> dict[str, Any] | None:
    """Read the LIVE companion's ``/status`` (strictly read-only)."""
    from local_operator.computer_use.backend import ComputerHostClient

    client = ComputerHostClient(root=real_config)
    try:
        st = await client.status(session_id="bench-live-preflight", timeout_s=4.0)
        return st.model_dump() if hasattr(st, "model_dump") else dict(st)
    except Exception:  # noqa: BLE001 - unreachable host is simply "unknown"
        return None
    finally:
        with contextlib.suppress(Exception):
            await client.aclose()


async def _host_preflight(roots: _Roots) -> _HostQuiet:
    reasons: list[str] = []
    facts: dict[str, Any] = {"macos": _macos_facts()}
    live = await _live_host_status(roots.real_config)
    facts["live_companion_reachable"] = live is not None
    if live is not None:
        facts["live_secure_input"] = bool(live.get("secure_input"))
        facts["live_active_lease"] = live.get("active_lease")
        if live.get("secure_input"):
            reasons.append("Secure Event Input is ON on the live host")
        if live.get("active_lease"):
            reasons.append("the live companion holds an active lease")
    else:
        facts["live_secure_input"] = None

    from local_operator.voice import slot as voice_slot

    real_slot = voice_slot.read_slot(roots.real_config)
    facts["real_voice_slot"] = real_slot.session_id if real_slot is not None else None
    if real_slot is not None:
        reasons.append(f"the live config has voice enabled on session {real_slot.session_id}")

    # The fixture apps belong to the operator: a single open window means we
    # must NOT touch the app at all (closing it would take their document, and
    # an unsaved Untitled doc raises a save sheet). The bench opens its own
    # scratch document and addresses it by window_id instead.
    fixture_windows = await _fixture_app_windows(roots.real_config)
    facts["fixture_windows"] = fixture_windows
    if fixture_windows is None:
        facts["fixture_windows_listed"] = False
        for app_id, process_name in FIXTURE_PROCESS_NAMES.items():
            if await asyncio.to_thread(_process_running, process_name):
                reasons.append(
                    f"{process_name} is running and the live companion cannot list its "
                    "windows; refusing to touch a fixture app with unknown windows"
                )
    else:
        facts["fixture_windows_listed"] = True
        for app_id, windows in fixture_windows.items():
            if windows:
                titles = ", ".join(
                    f"{w.get('window_id')}:{str(w.get('title') or '')!r}" for w in windows[:5]
                )
                reasons.append(
                    f"fixture app {app_id} already has {len(windows)} open window(s): {titles}"
                )

    scratch_state = roots.config / "run" / "computer-use" / "host.json"
    facts["scratch_state_preexisting"] = scratch_state.exists()
    if scratch_state.exists():
        reasons.append("the scratch config root already holds a companion record")
    return _HostQuiet(ok=not reasons, reasons=reasons, facts=facts)


def _process_running(name: str) -> bool:
    """True when a process whose executable name is exactly ``name`` is alive."""
    try:
        proc = subprocess.run(
            ["/bin/pgrep", "-x", name], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return True  # cannot tell: fail closed
    return proc.returncode == 0


async def _fixture_app_windows(real_config: Path) -> dict[str, list[dict[str, Any]]] | None:
    """Windows the LIVE companion reports for the fixture apps (``None`` = unknown).

    Strictly read-only: ``auto_start=False`` so a probe can never start the
    operator's companion, and nothing is focused or closed.
    """
    from local_operator.computer_use.backend import ComputerHostClient

    client = ComputerHostClient(root=real_config)
    try:
        result = await client.apps(
            operation="list", session_id="bench-live-preflight", auto_start=False
        )
    except Exception:  # noqa: BLE001 - unreachable/unreadable host is "unknown"
        return None
    finally:
        with contextlib.suppress(Exception):
            await client.aclose()
    out: dict[str, list[dict[str, Any]]] = {}
    for app in result.get("apps") or []:
        if not isinstance(app, Mapping) or app.get("app_id") not in FIXTURE_APP_IDS:
            continue
        out[str(app["app_id"])] = [
            dict(window) for window in (app.get("windows") or []) if isinstance(window, Mapping)
        ]
    return out


async def _close_scratch_windows(roots: _Roots, shared: dict[str, Any]) -> None:
    """Close ONLY the TextEdit windows this bench opened, by ``window_id``.

    An operator document is never touched: every close names the exact window
    id recorded when ``_arrange_textedit_document`` found its own scratch doc.
    The close goes through the computer TOOL (not the bare host client): the
    companion refuses ``apps close`` without an active desktop ``lease_id``
    ("An active desktop lease_id is required for this operation" — measured),
    and the tool is the component that holds the bench's lease.
    """
    records = list(shared.get("scratch_windows") or [])
    tool = shared.get("tool")
    if not records or tool is None:
        return
    from local_operator.harness.types import ToolContext

    # The lease the tool borrows was acquired under the RUN's session id; a
    # cleanup call under another id is refused by the companion's lease check.
    session_id = str(shared.get("session_id") or "bench-live-cleanup")
    ctx = ToolContext(
        session_id=session_id,
        memory_config_dir=str(roots.config),
        session_dir=str(roots.config / "sessions" / session_id),
        cwd=str(roots.workspace),
    )
    errors: list[str] = []
    for rec in records:
        app_id = str(rec.get("app_id") or "")
        window_id = str(rec.get("window_id") or "")
        if app_id not in FIXTURE_APP_IDS or not window_id:
            continue
        try:
            result = await tool.execute(
                "bench-live-cleanup",
                {"op": "apps", "operation": "close", "app_id": app_id, "window_id": window_id},
                None,
                None,
                ctx,
            )
            if getattr(result, "is_error", False):
                text = " ".join(str(getattr(item, "text", item)) for item in (result.content or []))
                errors.append(f"close {app_id}:{window_id}: {text[:200]}")
        except Exception as exc:  # noqa: BLE001 - recorded in the receipt, never hidden
            errors.append(f"close {app_id}:{window_id}: {type(exc).__name__}: {exc}")
    if errors:
        shared.setdefault("cleanup_errors", []).extend(errors)
    else:
        shared["scratch_windows"] = []
        shared["closed_windows"] = [
            f"{rec.get('app_id')}:{rec.get('window_id')}" for rec in records
        ]


# ---------------------------------------------------------------------------
# The real runtime: FastAPI app on an ephemeral port, one real session
# ---------------------------------------------------------------------------


class _TimedTool:
    """Wrap a real ``AgentTool`` so each call records its stage timing."""

    @staticmethod
    def wrap(tool: Any, stages: StageMeter, shared: dict[str, Any]) -> Any:
        original = tool.execute

        async def execute(*args: Any, **kwargs: Any) -> Any:
            params = args[1] if len(args) > 1 else kwargs.get("params")
            t0 = time.perf_counter()
            try:
                return await original(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stage = bs.stage_for_tool_call(params if isinstance(params, Mapping) else {})
                if stage:
                    stages.record(stage, elapsed_ms)
                shared["tool_calls"] = int(shared.get("tool_calls", 0)) + 1

        return tool.model_copy(update={"execute": execute})


@dataclass
class _Runtime:
    client: Any
    client_cm: Any
    server: Any
    server_task: asyncio.Task[Any]
    listener: socket.socket
    session_id: str
    session_dir: Path
    session: Any
    runtime: Any
    events_task: asyncio.Task[Any] | None
    frames: list[dict[str, Any]]
    model_name: str


def _free_listener() -> socket.socket:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    return listener


async def _pump_events(client: Any, url: str, sink: list[dict[str, Any]]) -> None:
    async with client.stream("GET", url, timeout=None) as response:
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                with contextlib.suppress(json.JSONDecodeError):
                    sink.append(json.loads(line[6:]))


async def _boot_runtime(
    roots: _Roots,
    provider: ScriptedProvider,
    stages: StageMeter,
    shared: dict[str, Any],
    *,
    model_name: str,
    token: str,
    workspace: Path | None = None,
) -> _Runtime:
    ws = workspace or roots.workspace
    created = await _create_runtime_session(roots, token)
    runtime = await _attach_session(roots, provider, stages, shared, created, model_name, token, ws)
    return runtime


async def _create_runtime_session(
    roots: _Roots, token: str
) -> tuple[Any, Any, Any, Any, socket.socket]:
    """Serve the real app on an ephemeral port and create one desktop session."""
    import httpx
    import uvicorn

    os.environ["LOCAL_OPERATOR_DESKTOP_TOKEN"] = token
    listener = _free_listener()
    from local_operator.server.app import app

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    server_task = asyncio.create_task(server.serve(sockets=[listener]))
    deadline = time.monotonic() + 60.0
    while not server.started and time.monotonic() < deadline:
        if server_task.done():
            await server_task
            raise RuntimeError("the real runtime exited before it started")
        await asyncio.sleep(0.05)
    if not server.started:
        raise RuntimeError("the real runtime did not start within 60s")
    port = listener.getsockname()[1]
    client_cm = httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}",
        timeout=httpx.Timeout(60.0, connect=10.0),
        headers={"Authorization": f"Bearer {token}"},
    )
    client = await client_cm.__aenter__()
    return client, client_cm, server, server_task, listener


async def _attach_session(
    roots: _Roots,
    provider: ScriptedProvider,
    stages: StageMeter,
    shared: dict[str, Any],
    created: tuple[Any, Any, Any, Any, socket.socket],
    model_name: str,
    token: str,
    ws: Path,
) -> _Runtime:
    from local_operator.config import read_config_values
    from local_operator.env import get_env_config
    from local_operator.model.configure import configure_model, create_stream_fn
    from local_operator.providers.auth_store import AuthStore
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from local_operator.variables import VariableStore

    client, client_cm, server, server_task, listener = created
    created_resp = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": str(uuid.uuid4()), "cwd": str(ws)},
    )
    if created_resp.status_code != 200:
        raise RuntimeError(
            f"session create failed {created_resp.status_code}: {created_resp.text[:300]}"
        )
    sid = str(created_resp.json()["result"]["session_id"])
    session_dir = roots.config / "sessions" / sid

    from local_operator.computer_use.tool import build_computer_tool
    from local_operator.computer_use.worker import ComputerUseWorkerController

    controller = ComputerUseWorkerController(
        session_id=sid, config_dir=roots.config, session_dir=session_dir
    )
    tool = build_computer_tool(
        None, controller_override=controller, allowed_app_ids=sorted(FIXTURE_APP_IDS)
    )
    if tool is None:
        raise RuntimeError("the computer tool is unavailable on this platform")
    timed = _TimedTool.wrap(tool, stages, shared)
    shared["tool"] = timed
    shared["controller"] = controller

    store = AuthStore(db_path=roots.config / "auth.db", config_dir=roots.config)
    settings = read_config_values(roots.config) or {}
    stream_fn = create_stream_fn(store, settings, session_id=sid)
    configured = configure_model(
        "radient", model_name, config_dir=roots.config, env_config=get_env_config()
    )
    spec = configured.spec
    session = Session(
        model=spec,
        stream_fn=stream_fn,
        tools=[timed],
        transcript=Transcript(session_dir),
        system_blocks_provider=lambda *_a: [],
        yolo=True,
        cwd=str(ws),
        variables=VariableStore(cwd=str(ws)),
    )
    session.set_conversation_name("Bench live", user_set=True)
    handle = ServingSessionHandle(
        session, asyncio.get_running_loop(), cwd=str(ws), config_dir=roots.config
    )
    runtime_server = RuntimeServer(handle, kind="daemon")
    await runtime_server.start_in_process()
    (session_dir / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")

    frames: list[dict[str, Any]] = []
    events_task = asyncio.create_task(
        _pump_events(client, f"/v1/desktop/sessions/{sid}/events", frames)
    )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and not any(f.get("type") == "snapshot" for f in frames):
        await asyncio.sleep(0.05)
    if not any(f.get("type") == "snapshot" for f in frames):
        raise RuntimeError(f"the session events stream never sent a snapshot: {frames[-3:]!r}")

    enabled = await client.post("/v1/desktop/voice", json={"op": "enable", "session_id": sid})
    if enabled.status_code != 200:
        raise RuntimeError(f"voice enable failed {enabled.status_code}: {enabled.text[:300]}")
    return _Runtime(
        client=client,
        client_cm=client_cm,
        server=server,
        server_task=server_task,
        listener=listener,
        session_id=sid,
        session_dir=session_dir,
        session=session,
        runtime=runtime_server,
        events_task=events_task,
        frames=frames,
        model_name=model_name,
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class LiveBenchRun:
    receipt: dict[str, Any]
    markdown: str
    receipts_dir: Path
    json_path: Path
    markdown_path: Path
    comparison: dict[str, Any] | None = None
    exit_code: int = 0


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


async def run_live_bench(
    *,
    scenarios: Sequence[str] | None = None,
    receipts_dir: Path | None = None,
    workdir: Path | None = None,
    baseline: Path | None = None,
    compare: bool = False,
    keep_root: bool = False,
    voice: str = DEFAULT_VOICE,
    model_name: str = "auto",
) -> LiveBenchRun:
    """Run the live P0 scenarios against this Mac and write the receipt."""
    names = list(scenarios) if scenarios else list(P0_SCENARIOS)
    selected = select_scenarios(smoke=False, names=names)
    missing = [name for name in names if name not in bs.SCENARIOS_BY_NAME]
    if missing:
        raise KeyError(f"unknown scenario(s): {', '.join(missing)}")

    roots = _prepare_roots(workdir, receipts_dir)
    started = time.perf_counter()
    stages = StageMeter()
    meter = ModelCallMeter(cost_basis="scripted_local_zero_cost")
    quiet = await _host_preflight(roots)
    if not quiet.ok:
        # A refused preflight is evidence too: write the refusal receipt with
        # the reasons and facts, remove the scratch root this call created, and
        # stop — no runtime, companion or model boundary was started.
        refused = build_receipt(
            tier="live-p0-refused",
            driver={
                "name": "bench_computer_live",
                "companion": "not-launched",
                "model": "not-launched",
                "voice": "not-launched",
                "python": sys.version.split()[0],
            },
            receipts=[],
            stages=stages,
            meter=meter,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
        refused["host"] = {"host_quiet": quiet.as_dict(), "macos": _macos_facts()}
        refused["refused"] = True
        refused["refusal_reasons"] = list(quiet.reasons)
        refused["probes"] = []
        refused["tool_calls"] = 0
        _write_receipt(roots, refused, _render_markdown_with_host(refused))
        if not keep_root and workdir is None and not _is_within(roots.receipts, roots.root):
            shutil.rmtree(roots.root, ignore_errors=True)
        raise RuntimeError("host is not quiet: " + "; ".join(quiet.reasons))

    provider = ScriptedProvider()
    port = provider.start()
    provider_url = f"http://127.0.0.1:{port}/v1"
    os.environ["RADIENT_API_BASE_URL"] = provider_url
    token = uuid.uuid4().hex + uuid.uuid4().hex
    shared: dict[str, Any] = {"steps": 0, "probes": [], "tool_calls": 0}
    companion = LiveCompanion(roots.config)
    runtime: _Runtime | None = None
    try:
        _write_config(roots.config, hosting="radient", model_name=model_name, voice=voice)
        _seed_synthetic_credential(roots.config)
        record = await companion.launch()
        from local_operator.computer_use.backend import ComputerHostClient

        host_client = ComputerHostClient(root=roots.config)
        status = await host_client.status(session_id="bench-live-setup", timeout_s=10.0)
        status_dict = status.model_dump() if hasattr(status, "model_dump") else dict(status)
        await host_client.aclose()
        probe = companion.verify()
        shared["host_facts"] = {
            "macos": _macos_facts(),
            "companion": {
                "app_path": str(companion.app_path),
                "launch_mode": companion.launch_mode,
                "version": getattr(probe, "version", ""),
                "cdhash": getattr(probe, "cdhash", None),
                "bundle_id": getattr(probe, "bundle_id", ""),
                "binary_sha256": (
                    _sha256_file(
                        companion.app_path / "Contents" / "MacOS" / "LocalOperatorComputer"
                    )
                    if (
                        companion.app_path / "Contents" / "MacOS" / "LocalOperatorComputer"
                    ).is_file()
                    else ""
                ),
                "pid": record.get("pid"),
            },
            "tcc": status_dict.get("permissions"),
            "secure_event_input": status_dict.get("secure_input"),
            "host_quiet": quiet.as_dict(),
            "provider_base_url": provider_url,
        }
        runtime = await _boot_runtime(
            roots, provider, stages, shared, model_name=model_name, token=token
        )
        shared["frames"] = runtime.frames
        shared["session_id"] = runtime.session_id
        base_env = LiveBenchEnv(
            roots=roots,
            provider=provider,
            companion=companion,
            stages=stages,
            client=runtime.client,
            session_id=runtime.session_id,
            voice=voice,
            shared=shared,
        )
        receipts = await run_scenarios(base_env, selected)
        # Close the bench's own fixture windows NOW: the tool closes through the
        # shared controller, whose lease dies with the session runtime, so the
        # finally block below is too late (measured: windows outlived the run).
        with contextlib.suppress(Exception):
            await _close_scratch_windows(roots, shared)
    finally:
        with contextlib.suppress(Exception):
            if runtime is not None:
                await runtime.client.post(
                    "/v1/desktop/voice", json={"op": "disable", "session_id": runtime.session_id}
                )
        if runtime is not None:
            if runtime.events_task is not None:
                runtime.events_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await runtime.events_task
            with contextlib.suppress(Exception):
                await runtime.runtime.aclose()
            runtime.server.should_exit = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(runtime.server_task, timeout=15.0)
            with contextlib.suppress(Exception):
                await runtime.client_cm.__aexit__(None, None, None)
            with contextlib.suppress(Exception):
                runtime.listener.close()
        with contextlib.suppress(Exception):
            # Leave no fixture window behind on the operator's desktop — and
            # never touch a window that is not the bench's own.
            await _close_scratch_windows(roots, shared)
        await companion.stop()
        controller = shared.get("controller")
        dispose = getattr(controller, "dispose", None) if controller is not None else None
        if callable(dispose):
            with contextlib.suppress(Exception):
                disposed = dispose()
                if asyncio.iscoroutine(disposed):
                    await disposed
        provider.stop()
        if not keep_root and workdir is None and not _is_within(roots.receipts, roots.root):
            shutil.rmtree(roots.root, ignore_errors=True)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    receipt = build_receipt(
        tier="live-p0",
        driver={
            "name": "bench_computer_live",
            "companion": "real-headless",
            "model": "scripted-provider",
            "voice": "real-audio-door",
            "stt": "real-cascade-scripted-provider-answer",
            "python": sys.version.split()[0],
        },
        receipts=receipts,
        stages=stages,
        meter=meter,
        elapsed_ms=elapsed_ms,
    )
    receipt["host"] = shared.get("host_facts", {})
    receipt["probes"] = shared.get("probes", [])
    receipt["tool_calls"] = shared.get("tool_calls", 0)
    receipt["cleanup"] = {
        "closed_windows": list(shared.get("closed_windows") or []),
        "errors": list(shared.get("cleanup_errors") or []),
    }
    receipt["provider"] = {
        "base_url": provider_url,
        "chat_requests": len(provider.chat_requests),
        "transcriptions": len(provider.transcriptions),
        "transcription_checks": [dict(t) for t in provider.transcriptions][:20],
        "other_requests": list(provider.other_requests)[:20],
        "chat_ids": [r.get("model") for r in provider.chat_requests][:20],
    }
    markdown = _render_markdown_with_host(receipt)
    json_path, markdown_path = _write_receipt(roots, receipt, markdown)

    comparison: dict[str, Any] | None = None
    exit_code = 0
    if any(r.status == "failed" for r in receipts):
        exit_code = 1
    if compare:
        if baseline is None:
            raise SystemExit("--compare requires --baseline FILE")
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
        comparison = compare_receipts(base, receipt)
        if not comparison["ok"]:
            exit_code = 2
    return LiveBenchRun(
        receipt=receipt,
        markdown=markdown,
        receipts_dir=roots.receipts,
        json_path=json_path,
        markdown_path=markdown_path,
        comparison=comparison,
        exit_code=exit_code,
    )


def _write_receipt(roots: _Roots, receipt: Mapping[str, Any], markdown: str) -> tuple[Path, Path]:
    """Write the stamped receipt pair plus ``live-latest.*``; return the stamped paths."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    json_path = roots.receipts / f"live-receipt-{stamp}.json"
    markdown_path = roots.receipts / f"live-receipt-{stamp}.md"
    payload = json.dumps(receipt, indent=2)
    json_path.write_text(payload, encoding="utf-8")
    markdown_path.write_text(markdown, encoding="utf-8")
    (roots.receipts / "live-latest.json").write_text(payload, encoding="utf-8")
    (roots.receipts / "live-latest.md").write_text(markdown, encoding="utf-8")
    return json_path, markdown_path


def _render_markdown_with_host(receipt: Mapping[str, Any]) -> str:
    body = render_markdown(receipt)
    host = receipt.get("host") or {}
    companion = host.get("companion") or {}
    macos = host.get("macos") or {}
    lines = [
        "",
        "## Host",
        "",
        f"- macOS: {macos.get('product_version')} ({macos.get('build_version')}) "
        f"{macos.get('arch')}",
        f"- companion: {companion.get('version')} via {companion.get('launch_mode')} "
        f"cdhash={str(companion.get('cdhash'))[:16]}",
        f"- TCC: {json.dumps(host.get('tcc') or {}, sort_keys=True)}",
        f"- Secure Event Input: {host.get('secure_event_input')}",
        f"- host quiet: {json.dumps(host.get('host_quiet') or {}, sort_keys=True)}",
        f"- tool calls: {receipt.get('tool_calls', 0)}",
        "",
    ]
    return body.rstrip("\n") + "\n" + "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Operator Computer live end-to-end bench (real host, audio door)"
    )
    parser.add_argument("--scenario", action="append", default=None, metavar="NAME")
    parser.add_argument("--receipts-dir", type=Path, default=None)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--keep-root", action="store_true")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--model", default="auto")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.compare and args.baseline is None:
        raise SystemExit("--compare requires --baseline FILE")
    run = asyncio.run(
        run_live_bench(
            scenarios=args.scenario,
            receipts_dir=args.receipts_dir,
            workdir=args.workdir,
            baseline=args.baseline,
            compare=args.compare,
            keep_root=args.keep_root,
            voice=args.voice,
            model_name=args.model,
        )
    )
    print(run.markdown)
    print(f"receipt: {run.json_path}")
    print(f"markdown: {run.markdown_path}")
    if run.comparison is not None:
        print("comparison:")
        print(json.dumps(run.comparison, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(run.receipt, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.write_text(run.markdown, encoding="utf-8")
    return run.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
