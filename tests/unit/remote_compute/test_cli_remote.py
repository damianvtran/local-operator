"""``lop exec --remote`` driven through the real argparse entry point.

WHAT THESE TESTS ARE. Every case parses an actual command line through
``cli.main`` with an isolated config root, an isolated credential store and a
fake origin behind ``httpx.MockTransport``, so what is asserted is the surface
an operator uses: exit codes, the sentence on stderr, and the requests that did
or did not leave. Nothing here reaches Radient — the autouse fixture makes the
real transports raise if anything ever escapes the mock.

CTRL-C IS PART OF THE CONTRACT. The watch loop's sleep is the seam a Ctrl-C
lands in, so raising ``KeyboardInterrupt`` there proves the three things that
matter together: the process exits 130, the farewell names ``--remote-cancel``,
and NO cancel request was sent — an interrupted watch must not kill work.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator import cli as cli_module
from local_operator.i18n.keys import wire_remote_compute as _wr
from local_operator.i18n.text import active_locale, set_active_locale, tr
from local_operator.network import store
from local_operator.network.types import MemberRecord, NetworkRecord
from local_operator.providers.auth_store import AuthStore
from local_operator.remote_compute import cli as remote_cli
from local_operator.remote_compute import config as config_module
from local_operator.remote_compute import records as records_module
from local_operator.remote_compute import repo as repo_module
from local_operator.remote_compute.arguments import LOCAL_ONLY_FLAGS, wants_remote

_t = tr("wire.remote_compute")

RUN_ID = "run_01HZX"
KEY = "key-fixed"


class _Origin:
    """A fake Radient run endpoint that records every request it receives."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError(f"unexpected request: {request.method} {request.url}")
        return self.responses.pop(0)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def paths(self) -> list[str]:
        return [request.url.raw_path.decode() for request in self.requests]


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Fail loudly if a request leaves the mock transport."""
    escaped: list[str] = []

    def refuse(self: Any, request: httpx.Request) -> httpx.Response:
        escaped.append(f"{request.method} {request.url}")
        raise AssertionError(f"a test attempted a real network call: {request.method}")

    async def arefuse(self: Any, request: httpx.Request) -> httpx.Response:
        return refuse(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse, raising=True)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", arefuse, raising=True)
    yield escaped
    assert escaped == [], f"tests made real network calls: {escaped}"


@pytest.fixture(autouse=True)
def isolated_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    return root


@contextmanager
def _isolated_gc_policy_logger() -> Iterator[None]:
    """Detach stale handlers on ``local_operator.gc_policy`` while keeping propagation.

    Earlier tests in the same xdist worker may call ``gc_policy.tune_serve_gc()``,
    leaving a ``QueueHandler`` on ``local_operator.gc_policy`` backed by a
    ``QueueListener`` whose ``RotatingFileHandler`` points inside that earlier
    test's deleted ``tmp_path``. When a test here emits a slow-GC WARNING, that
    stale listener fails ``doRollover()`` and ``Handler.handleError`` prints
    ``--- Logging error ---`` onto ``capsys`` stderr. Detaching direct handlers
    while preserving ``propagate=True`` lets the warning flow to the root stderr
    handler cleanly without polluting stderr from a prior test's deleted path.
    """
    gc_logger = logging.getLogger("local_operator.gc_policy")
    saved_handlers = list(gc_logger.handlers)
    saved_propagate = gc_logger.propagate
    gc_logger.handlers.clear()
    gc_logger.propagate = True
    try:
        yield
    finally:
        gc_logger.handlers[:] = saved_handlers
        gc_logger.propagate = saved_propagate


@pytest.fixture(autouse=True)
def _isolate_gc_policy_logger() -> Iterator[None]:
    with _isolated_gc_policy_logger():
        yield


@pytest.fixture(autouse=True)
def pinned_language(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin the locale every command in this file resolves, and restore it.

    ``remote_command`` derives its locale from the same chain the TUI boots
    through, whose last step is the MACHINE's language: without this, the
    English assertions below would fail on a developer's French Mac and the
    file would depend on whose laptop ran it. ``LOP_LANG`` is the chain's step
    after ``config.language``, so it pins the default and still lets a written
    ``language:`` win in the tests that exercise it.

    The active locale is process-wide, so it is restored on exit: these tests
    move it, and the next file in the same worker must not inherit the move.
    """
    monkeypatch.setenv("LOP_LANG", "en")
    before = active_locale()
    yield
    set_active_locale(before)


@pytest.fixture()
def origin() -> _Origin:
    return _Origin()


@pytest.fixture(autouse=True)
def fake_origin(origin: _Origin, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        remote_cli, "_http_client", lambda: httpx.AsyncClient(transport=origin.transport)
    )


@pytest.fixture()
def enabled(isolated_roots: Path) -> None:
    (isolated_roots / "config.yml").write_text(
        "values:\n  remote_compute:\n    enabled: true\n", encoding="utf-8"
    )


@pytest.fixture()
def network() -> NetworkRecord:
    record = NetworkRecord(
        network_id=store.new_network_id(),
        name="home",
        self_device_id="d_self",
        members=[MemberRecord(device_id="d_self", name="this device")],
    )
    store.save(record)
    return record


@pytest.fixture()
def signed_in() -> int:
    with closing(AuthStore()) as store_:
        row = store_.upsert_credential(
            "radient", {"type": "oauth", "account_id": "acct", "access": "token-abc"}
        )
        return row.id


def _run(command: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(sys, "argv", ["lop", *command])
    return cli_module.main()


SHA = "0123456789abcdef0123456789abcdef01234567"
BASE = ["exec", "--remote", "--repo", "https://example.invalid/repo.git", "--sha", SHA]
#: The operator's model choice. Only ``--model`` can steer a remote run: the
#: hosting is always Radient's, and this device's config feeds neither field.
MODEL = ["--model", "gpt-5"]

#: Sentinels for the pod's secrets. A create returns them once, for the pod, and
#: nothing on this side may print, log or store them.
RUN_TOKEN = "zq-run-1"
CLOUDFLARED_TOKEN = "zq-tunnel-2"
ORIGIN_AUTH = "zq-origin-3"


def _with_secrets(wrapper: dict[str, Any]) -> dict[str, Any]:
    """The create WRAPPER (``result``) as a 201 really sends it."""
    wrapper["run_token"] = RUN_TOKEN
    wrapper["tunnel"] = {
        "tunnel_id": "tun_1",
        "hostname": "run-1.example.invalid",
        "gateway_port": 8443,
        "cloudflared_token": CLOUDFLARED_TOKEN,
        "origin_auth": ORIGIN_AUTH,
    }
    return wrapper


def _submitted_with_secrets(network_id: str) -> dict[str, Any]:
    """A whole 201: the envelope around a wrapper that carries the pod's secrets."""
    return {
        "msg": "Run created",
        "result": _with_secrets({"run": _wire_run("pending", network_id)}),
    }


def _wire_run(status: str, network_id: str, **extra: Any) -> dict[str, Any]:
    """A run as the server returns it."""
    return {"id": RUN_ID, "status": status, "network_id": network_id, **extra}


def _submitted(network_id: str, **extra: Any) -> dict[str, Any]:
    """The create body: the envelope around the run's own wrapper.

    ``network_id`` is REQUIRED because the client checks the nested run's tenant
    and refuses a receipt it cannot attribute.
    """
    return {
        "msg": "Run created",
        "result": {"run": _wire_run("pending", network_id, **extra)},
    }


def _poll(run: dict[str, Any]) -> httpx.Response:
    """One ``GET /runs/:id`` answer: the envelope around the run itself."""
    return httpx.Response(200, json={"msg": "Run", "result": run})


def _stopped(network_id: str, outcome: str | None = "succeeded", **extra: Any) -> dict[str, Any]:
    """A finished run. ``outcome`` is separate from the status, by contract."""
    run = _wire_run("stopped", network_id, **extra)
    if outcome is not None:
        run["outcome"] = outcome
    return run


# ---------------------------------------------------------------------------
# Refusals: one sentence, non-zero, nothing sent
# ---------------------------------------------------------------------------


def test_the_switch_off_refuses_and_names_the_setting(
    origin: _Origin, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(BASE + ["do the thing"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "remote_compute.enabled" in err
    assert "lop config edit remote_compute.enabled true" in err
    assert origin.requests == []


def test_no_network_surfaces_the_resolution_message(
    enabled: None,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(BASE + ["do the thing"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "lop network init" in err
    assert origin.requests == []


def test_an_ambiguous_network_refuses_rather_than_picking_a_tenant(
    enabled: None,
    signed_in: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for _ in range(2):
        store.save(
            NetworkRecord(
                network_id=store.new_network_id(),
                name="home",
                self_device_id="d_self",
                members=[MemberRecord(device_id="d_self", name="this device")],
            )
        )
    assert _run(BASE + ["do the thing"], monkeypatch) == 1
    # Both candidates are NAMED, so the reader can choose without `lop network ls`.
    err = capsys.readouterr().err
    assert "name a network for this remote run" in err
    assert err.count("(n_") == 2


def test_a_missing_repository_refuses_and_says_nothing_is_uploaded(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(["exec", "--remote", "do the thing"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "--repo" in err and "--sha" in err
    assert "never uploads local files" in err
    assert origin.requests == []


def test_signing_in_is_required_and_the_refusal_names_login(
    enabled: None,
    network: NetworkRecord,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(BASE + ["do the thing"], monkeypatch) == 1
    assert "lop login radient" in capsys.readouterr().err
    assert origin.requests == []


@pytest.mark.parametrize("flag", ["--size", "--detach", "--network", "--idempotency-key"])
def test_a_remote_flag_without_remote_is_refused(
    flag: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    value = [] if flag in ("--detach",) else ["s" if flag == "--size" else "x"]
    assert _run(["exec", flag, *value, "do the thing"], monkeypatch) == 1
    assert f"{flag} only applies with --remote." in capsys.readouterr().err


@pytest.mark.parametrize("name,flag", [pair for pair in LOCAL_ONLY_FLAGS if pair[0] != "resume"])
def test_every_locally_only_flag_is_refused_by_name(
    name: str,
    flag: str,
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The whole table, not a sample: a flag that is silently ignored is the bug."""
    value = {
        "--loop": ["2"],
        "--loop-goal": ["x"],
        "--run-in": ["."],
        "--supervisor-fd": ["3"],
        "--tools": ["bash"],
        "--team": ["release"],
        "--agent": ["helper"],
        "--agent-id": ["a_1"],
        "--profile": ["reviewer"],
        "--effort": ["high"],
        "--status": ["job-1"],
        "--output-format": ["json"],
        "--output-schema": ["schema.json"],
        "--output-retries": ["1"],
        "--goal": ["finish"],
    }.get(flag, [])
    assert _run(BASE + [flag, *value, "do the thing"], monkeypatch) == 1
    assert f"{flag} only makes sense for a local run" in capsys.readouterr().err
    assert origin.requests == []


def test_a_resume_never_reaches_the_remote_command(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--resume`` is resolved globally BEFORE the exec branch, so that refusal
    is the one an operator sees. What this pins is the part that matters here:
    no remote request is sent for a command the CLI already refused."""
    assert _run(BASE + ["--resume", "missing-session", "do the thing"], monkeypatch) == 1
    assert origin.requests == []


def test_a_remote_command_cannot_be_mixed_with_a_run(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(["exec", "--remote", "--remote-status", RUN_ID], monkeypatch) == 1
    assert _t(_wr.alone()) in capsys.readouterr().err
    assert origin.requests == []


# ---------------------------------------------------------------------------
# Local validation: the argument, never the network
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sha",
    ["deadbeef", SHA[:39], SHA + "a", "HEAD", "z" * 40],
)
def test_a_sha_that_is_not_a_full_commit_is_refused_locally(
    sha: str,
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SE4 — a ref or a short hash is resolved later, by the far end, out of sight."""
    command = ["exec", "--remote", "--repo", "https://example.invalid/repo.git", "--sha", sha]
    assert _run(command + MODEL + ["do it"], monkeypatch) == 1
    assert "full 40-character commit SHA" in capsys.readouterr().err
    assert origin.requests == []


@pytest.mark.parametrize(
    "repo",
    ["./repo", "../repo", "git://example.invalid/repo.git", "file:///srv/repo"],
)
def test_a_repo_the_far_end_cannot_clone_is_refused_locally(
    repo: str,
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = ["exec", "--remote", "--repo", repo, "--sha", SHA, *MODEL, "do it"]
    assert _run(command, monkeypatch) == 1
    assert "clones the repository from the far end" in capsys.readouterr().err
    assert origin.requests == []


def test_an_empty_idempotency_key_is_refused_not_replaced(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E2 — the operator asked for a collision with an earlier submission."""
    assert _run(BASE + MODEL + ["--detach", "--idempotency-key", "", "do it"], monkeypatch) == 1
    assert "refused rather than replaced" in capsys.readouterr().err
    assert origin.requests == []


@pytest.mark.parametrize("key", ["with space\tand tab", "ké", "line\nbreak"])
def test_a_key_outside_printable_ascii_is_refused_locally(
    key: str,
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E3 — a control byte is not a header value, and no request is composed."""
    assert _run(BASE + MODEL + ["--detach", "--idempotency-key", key, "do it"], monkeypatch) == 1
    assert "printable ASCII" in capsys.readouterr().err
    assert origin.requests == []


def test_the_key_is_validated_before_the_credential_is_read(
    enabled: None,
    network: NetworkRecord,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E8 — no ``signed_in`` fixture: the key refusal must come FIRST."""
    assert _run(BASE + MODEL + ["--detach", "--idempotency-key", "", "do it"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "refused rather than replaced" in err
    assert "lop login radient" not in err


def test_a_resume_is_refused_before_the_session_store_is_touched(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E6 — ``--resume`` is resolved globally, but a remote run is not a session.

    The patch fails the test if the resume branch reaches the store at all, which
    is the part a refusal sentence alone would not prove.
    """
    from local_operator import resume as resume_module

    def explode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a remote invocation touched the session store")

    monkeypatch.setattr(resume_module, "backfill_session_origins", explode)
    assert _run(BASE + ["--resume", "missing-session", "do it"], monkeypatch) == 1
    assert "--resume only makes sense for a local run" in capsys.readouterr().err
    assert origin.requests == []


# ---------------------------------------------------------------------------
# Submitting
# ---------------------------------------------------------------------------


def test_detach_prints_the_run_and_the_key_and_sends_the_contract(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))
    assert (
        _run(
            BASE
            + MODEL
            + ["--detach", "--size", "l", "--max-hours", "3", "--budget-usd", "4", "do it"],
            monkeypatch,
        )
        == 0
    )
    captured = capsys.readouterr()
    # SE5 — the run id ALONE on stdout, so `id=$(lop exec --remote --detach ...)`
    # captures it; the receipt, key included, is on stderr.
    assert captured.out.strip() == RUN_ID
    assert "Idempotency key: " in captured.err
    # SE1 — the receipt states the network the SERVER returned, labelled as
    # confirmed, never the client's own expectation.
    assert f"network (confirmed by Radient): {network.network_id}" in captured.err
    assert f"lop exec --remote-cancel {RUN_ID}" in captured.err
    (sent,) = origin.requests
    body = json.loads(sent.content)
    assert body["network_id"] == network.network_id
    assert (body["size"], body["max_hours"], body["budget_usd"]) == ("l", 3.0, 4.0)
    assert (body["hosting"], body["model"]) == ("radient", "gpt-5")
    assert body["prompt"] == "do it"
    assert sent.headers["idempotency-key"]


def test_an_oversize_idempotency_key_is_refused_before_the_request(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(BASE + MODEL + ["--idempotency-key", "x" * 129, "do it"], monkeypatch) == 1
    assert "128 bytes" in capsys.readouterr().err
    assert origin.requests == []


def test_the_defaults_are_size_m_and_two_hours(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 0
    body = json.loads(origin.requests[0].content)
    assert (body["size"], body["max_hours"]) == ("m", 2.0)
    assert "budget_usd" not in body


# ---------------------------------------------------------------------------
# The declared hosting and model (the 400 ``invalid_request`` bug)
# ---------------------------------------------------------------------------
#
# A REMOTE RUN NEVER BORROWS THIS DEVICE'S MODEL CONFIG. Radient admits only the
# ``radient`` hosting, because the run token it issues is presented to a host it
# operates; a device configured for ``anthropic`` used to fill ``hosting``/
# ``model`` from ``config.yml`` and the far end refused the body. These four
# tests all fail on the code before the fix, which is the point of them.


def _device_config(isolated_roots: Path, *, hosting: str, model: str) -> None:
    """This device's local model config, in the shape ``lop config edit`` writes."""
    (isolated_roots / "config.yml").write_text(
        "values:\n"
        "  remote_compute:\n"
        "    enabled: true\n"
        f"  hosting: {hosting}\n"
        f"  model_name: {model}\n",
        encoding="utf-8",
    )


def test_the_declared_pair_ignores_this_devices_model_config(
    isolated_roots: Path,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device set to anthropic/claude-opus-5-5 sends radient/auto, not its own pair."""
    _device_config(isolated_roots, hosting="anthropic", model="claude-opus-5-5")
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))

    assert _run(BASE + ["--detach", "do it"], monkeypatch) == 0

    body = json.loads(origin.requests[0].content)
    assert (body["hosting"], body["model"]) == ("radient", "auto")


def test_an_explicit_model_travels_beside_the_radient_hosting(
    isolated_roots: Path,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--model`` is the operator's choice and reaches the far end unchanged."""
    _device_config(isolated_roots, hosting="anthropic", model="claude-opus-5-5")
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))

    assert _run(BASE + ["--model", "gpt-5", "--detach", "do it"], monkeypatch) == 0

    body = json.loads(origin.requests[0].content)
    assert (body["hosting"], body["model"]) == ("radient", "gpt-5")


def test_the_radient_hosting_spelling_is_accepted_and_keeps_the_auto_model(
    isolated_roots: Path,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--hosting radient`` is the same run, and still does not borrow the model."""
    _device_config(isolated_roots, hosting="anthropic", model="claude-opus-5-5")
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))

    assert _run(BASE + ["--hosting", "radient", "--detach", "do it"], monkeypatch) == 0

    body = json.loads(origin.requests[0].content)
    assert (body["hosting"], body["model"]) == ("radient", "auto")


def test_a_non_radient_hosting_is_refused_before_the_credential_is_read(
    enabled: None,
    network: NetworkRecord,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refused locally, with no request and — note — no sign-in in this fixture.

    The missing ``signed_in`` is the assertion: this device cannot even reach the
    credential read, so the operator is told the flag is wrong rather than being
    sent to log in for a run that was never going to be composed.
    """
    assert _run(BASE + ["--hosting", "anthropic", "do it"], monkeypatch) == 1

    assert _t(_wr.hosting_radient_only(hosting="anthropic")) in capsys.readouterr().err
    assert origin.requests == []


def test_a_given_idempotency_key_is_reused(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))
    _run(BASE + MODEL + ["--detach", "--idempotency-key", KEY, "do it"], monkeypatch)
    assert origin.requests[0].headers["idempotency-key"] == KEY


def test_a_created_run_is_not_announced_as_a_replay(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """201 created the run, so nothing is said about an earlier submission."""

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id)),
            _poll(_stopped(network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert "matched an earlier submission" not in captured.err
    assert "matched an earlier submission" not in captured.out


def test_a_200_replay_says_the_key_matched_and_the_watch_goes_on(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """QA Q1 — 200 is THAT run, and the surface must say so instead of looking fresh."""

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(200, json=_submitted(network.network_id)),
            _poll(_stopped(network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["--idempotency-key", KEY, "do it"], monkeypatch) == 0
    captured = capsys.readouterr()
    # The line is about the run, on stderr, and it says both things the operator
    # needs: the key matched, and no new run was created.
    assert "matched an earlier submission" in captured.err
    assert "no new run was created" in captured.err
    assert RUN_ID in captured.err
    assert "matched an earlier submission" not in captured.out
    # ...and the watch continued normally: transitions, then the finished line.
    assert "status: pending" in captured.out
    assert f"Remote run {RUN_ID} finished: succeeded." in captured.out


def test_a_200_replay_with_detach_keeps_stdout_the_run_id_alone(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The replay sentence must not become part of a capturable stdout."""
    origin.responses.append(httpx.Response(200, json=_submitted(network.network_id)))
    assert _run(BASE + MODEL + ["--detach", "--idempotency-key", KEY, "do it"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == RUN_ID
    assert "matched an earlier submission" in captured.err


def test_polling_prints_transitions_until_a_terminal_status(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id)),
            _poll(_wire_run("running", network.network_id)),
            _poll(_stopped(network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 0
    out = capsys.readouterr().out
    assert out.split().count("status:") == 3
    assert "status: pending" in out and "status: running" in out and "status: stopped" in out
    assert f"network (confirmed by Radient): {network.network_id}" in out
    assert f"Remote run {RUN_ID} finished: succeeded." in out


def test_a_failed_run_exits_non_zero(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id)),
            _poll(_stopped(network.network_id, "failed", exit_code=127)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    out = capsys.readouterr().out
    assert f"Remote run {RUN_ID} finished: failed." in out
    assert "exit code: 127" in out


def test_ctrl_c_stops_watching_without_cancelling(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(remote_cli, "_sleep", interrupt)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id)),
            # A second read is armed to prove none happens after the interrupt.
            _poll(_wire_run("running", network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 130
    captured = capsys.readouterr()
    assert f"lop exec --remote-cancel {RUN_ID}" in captured.out
    assert "still running remotely" in captured.out
    # ONE request: the submission. No poll, and above all no cancel.
    assert len(origin.requests) == 1
    assert not any(path.endswith("/cancel") for path in origin.paths())


# ---------------------------------------------------------------------------
# The tenant is confirmed, and the watch is bounded
# ---------------------------------------------------------------------------


def test_a_run_from_another_network_is_never_reported_as_this_one(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SE1 — a receipt may only claim what the server confirmed."""
    origin.responses.append(httpx.Response(201, json=_submitted("n_" + "b" * 24)))
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert "another network" in captured.err
    assert captured.out.strip() == ""


def test_a_poll_from_another_network_stops_the_watch(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id)),
            _poll(_wire_run("running", "n_" + "c" * 24)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    assert "another network" in capsys.readouterr().err


def test_a_bodiless_cancel_is_success(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E4 — 204 is the documented success shape of a cancel."""
    origin.responses.append(httpx.Response(204))
    assert _run(["exec", "--remote-cancel", RUN_ID], monkeypatch) == 0
    assert f"Remote run {RUN_ID} is cancelled." in capsys.readouterr().out


def test_the_watch_wait_backs_off_to_its_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """E5 — growth is monotone, capped, and jittered inside the cap."""
    monkeypatch.setattr(remote_cli.random, "uniform", lambda low, high: high)
    interval = remote_cli.POLL_INTERVAL_SECONDS
    waits = []
    for _ in range(8):
        interval = remote_cli._poll_delay(interval)
        waits.append(interval)
    assert waits[0] == pytest.approx(remote_cli.POLL_INTERVAL_SECONDS * 1.5 * 1.1)
    assert waits == sorted(waits)
    assert waits[-1] == remote_cli.POLL_MAX_INTERVAL_SECONDS


def test_the_watch_stops_at_the_bound_and_says_how_to_check_the_run(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E5 — the bound is REPORTED and exits 0; it is never a silent stop.

    The bound is the SERVER's ``max_hours``, not ``--max-hours``: this run is
    submitted with ``--max-hours 3`` and comes back admitting 1, so a watch that
    trusted the flag would wait two hours past a run that can no longer change.
    """
    clock = {"now": 0.0}

    async def advance(seconds: float) -> None:
        # Past the run's own deadline plus the margin: nothing can change now.
        clock["now"] = 10_000_000.0

    monkeypatch.setattr(remote_cli, "_sleep", advance)
    monkeypatch.setattr(remote_cli, "_monotonic", lambda: clock["now"])
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id, max_hours=1.0)),
            _poll(_wire_run("running", network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["--max-hours", "3", "do it"], monkeypatch) == 0
    out = capsys.readouterr().out
    assert "still running past the 1-hour limit Radient reported" in out
    assert f"lop exec --remote-status {RUN_ID}" in out
    assert "finished" not in out
    # The submission and ONE poll: stopping is the point of the bound.
    assert len(origin.requests) == 2


def test_an_unknown_status_is_printed_once_and_does_not_end_the_watch(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted(network.network_id)),
            _poll(_wire_run("warming_up", network.network_id)),
            _poll(_wire_run("warming_up", network.network_id)),
            _poll(_stopped(network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 0
    out = capsys.readouterr().out
    assert out.count("not a status this build knows") == 1
    assert f"Remote run {RUN_ID} finished: succeeded." in out


# ---------------------------------------------------------------------------
# The two remote commands
# ---------------------------------------------------------------------------


def test_remote_status_prints_the_run(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """STDOUT IS THE RUN ALONE; the network verdict is on stderr."""
    origin.responses.append(
        httpx.Response(200, json={"msg": "Run", "result": _wire_run("running", network.network_id)})
    )
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 0
    captured = capsys.readouterr()
    # E2-3 — a caller can parse the whole stream, not just "the first line".
    assert json.loads(captured.out) == _wire_run("running", network.network_id)
    assert "this device's network" in captured.err
    assert origin.paths() == [f"/v1/remote-compute/runs/{RUN_ID}"]


def test_remote_status_refuses_a_run_it_did_not_ask_for(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A body about another run is not this run's state, and is not printed."""
    other = {"id": "run_OTHER", "status": "running", "network_id": network.network_id}
    origin.responses.append(httpx.Response(200, json={"msg": "Run", "result": other}))
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    # E2-4 — its OWN keyed sentence, naming both ids, rather than the generic
    # "remote compute failed: …" fallback.
    assert "remote run run_OTHER" in captured.err
    assert f"the run {RUN_ID}" in captured.err
    assert "cannot be reported as that run's state" in captured.err
    assert "remote compute failed" not in captured.err


def test_remote_status_says_so_when_the_network_does_not_resolve(
    enabled: None,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No network on this device is not a failure to read the run."""
    origin.responses.append(
        httpx.Response(200, json={"msg": "Run", "result": {"id": RUN_ID, "status": "running"}})
    )
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 0
    captured = capsys.readouterr()
    assert "network unconfirmed" in captured.err
    assert json.loads(captured.out) == {"id": RUN_ID, "status": "running"}


def test_remote_status_names_a_mismatch_it_can_see(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--network`` is allowed beside ``--remote-status``: it is a question."""
    other = "n_" + "d" * 24
    origin.responses.append(
        httpx.Response(200, json={"msg": "Run", "result": _wire_run("running", other)})
    )
    assert _run(["exec", "--remote-status", RUN_ID, "--network", "home"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["network_id"] == other
    assert other in captured.err and "not this device's network" in captured.err


def test_remote_status_drops_the_secret_fields_a_get_should_never_carry(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Defensive: the print is a whole run, so the two secret fields are filtered."""
    run = _wire_run("running", network.network_id)
    run.update({"run_token": RUN_TOKEN, "tunnel": {"cloudflared_token": CLOUDFLARED_TOKEN}})
    origin.responses.append(httpx.Response(200, json={"msg": "Run", "result": run}))
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 0
    out = capsys.readouterr().out
    assert RUN_TOKEN not in out and CLOUDFLARED_TOKEN not in out


def test_remote_cancel_posts_and_works_with_the_switch_off(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cancelling must not be gated on the preview switch: work already running
    has to remain cancellable after the switch is turned off."""
    origin.responses.append(
        httpx.Response(200, json={"msg": "Run", "result": {"id": RUN_ID, "status": "stopping"}})
    )
    assert _run(["exec", "--remote-cancel", RUN_ID], monkeypatch) == 0
    assert f"Remote run {RUN_ID} is cancelled." in capsys.readouterr().out
    assert origin.paths() == [f"/v1/remote-compute/runs/{RUN_ID}/cancel"]
    assert origin.requests[0].method == "POST"


def test_a_cancel_answering_for_another_run_is_refused(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reporting "cancelled" from another run's body would be a lie about THIS run."""
    origin.responses.append(
        httpx.Response(
            200, json={"msg": "Run", "result": {"id": "run_OTHER", "status": "stopping"}}
        )
    )
    assert _run(["exec", "--remote-cancel", RUN_ID], monkeypatch) == 1
    assert "is cancelled" not in capsys.readouterr().out


def test_remote_status_reports_an_unknown_run(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    origin.responses.append(httpx.Response(404, json={"error": "no such run"}))
    assert _run(["exec", "--remote-status", "run_missing"], monkeypatch) == 1
    assert "no such remote run" in capsys.readouterr().err


def test_a_conflict_names_the_key_flag(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # THE CODED CONFLICT, because that is the only reading that names the flag:
    # a 409 with no code could be a run limit or a busy lease, and telling that
    # operator to change the key was the bug M3a fixes.
    origin.responses.append(httpx.Response(409, json={"code": "idempotency_conflict"}))
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
    assert "--idempotency-key" in capsys.readouterr().err


def test_an_envelope_this_build_cannot_read_names_the_format_change(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E2-5 — an envelope-shaped body with stranger keys is a format change, not a run."""
    body = {
        "msg": "Run created",
        "result": {"run": _wire_run("pending", network.network_id)},
        "trace_id": "t_1",
    }
    origin.responses.append(httpx.Response(201, json=body))
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "response format has changed" in captured.err
    assert "lop-update" in captured.err
    assert "remote compute failed" not in captured.err


def test_capacity_and_credit_have_their_own_sentences(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for status, sentence in (
        (402, "no compute credit"),
        (503, "no remote-compute capacity"),
    ):
        origin_ = _Origin(httpx.Response(status, json={"error": "x"}))
        monkeypatch.setattr(
            remote_cli, "_http_client", lambda o=origin_: httpx.AsyncClient(transport=o.transport)
        )
        assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
        assert sentence in capsys.readouterr().err


def test_a_403_says_the_preview_does_not_cover_this_account(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """403 is the server-side preview allowlist, and the body never reaches the user."""
    origin.responses.append(httpx.Response(403, json={"error": "acct_not_allowlisted"}))
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not enabled for this Radient account yet (preview)" in captured.err
    assert "acct_not_allowlisted" not in captured.err


#: The English sentence the CLI must print, with its one placeholder filled in
#: by the test. Pinned by VALUE, not by a prefix: E4-5 is about the copy saying
#: that the Radient login goes to that host, and a prefix match let the rest of
#: the sentence drift unnoticed.
_WARNING = (
    "Remote compute is sending your Radient login and requests to {host} "
    "instead of the default Radient API, because LOP_REMOTE_COMPUTE_API_URL is set. "
    "Unset it unless you control that host."
)


def test_an_override_warns_once_and_leaves_stdout_to_the_run_id(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The destination warning is stderr-only; a `| jq` on stdout is unaffected."""
    monkeypatch.setattr(config_module, "_announced", set())
    monkeypatch.setenv("LOP_REMOTE_COMPUTE_API_URL", "http://127.0.0.1:8123")
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.out == RUN_ID + "\n"
    assert _WARNING.format(host="127.0.0.1:8123") in captured.err.splitlines()
    assert str(origin.requests[0].url).startswith("http://127.0.0.1:8123")


@pytest.mark.parametrize(
    ("command", "answer"),
    [
        (["exec", "--remote-status", RUN_ID], {"id": RUN_ID, "status": "running"}),
        (["exec", "--remote-cancel", RUN_ID], {"id": RUN_ID, "status": "stopping"}),
    ],
)
def test_the_override_warns_before_the_request_on_the_two_run_commands(
    signed_in: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    answer: dict[str, Any],
) -> None:
    """N3: both send the same bearer, so both announce the destination.

    The assertion is made INSIDE the transport, so it proves the line was on
    stderr BEFORE the request left — not merely that it was printed at some
    point in the command.
    """
    monkeypatch.setattr(config_module, "_announced", set())
    monkeypatch.setenv("LOP_REMOTE_COMPUTE_API_URL", "https://staging.example.invalid")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(capsys.readouterr().err)
        return httpx.Response(200, json={"msg": "Run", "result": answer})

    monkeypatch.setattr(
        remote_cli,
        "_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    assert _run(command, monkeypatch) == 0
    assert len(seen) == 1
    assert _copy(seen[0]) == [_WARNING.format(host="staging.example.invalid")]


def test_an_unusable_override_refuses_and_sends_nothing(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A refusal, not a silent fall back to production."""
    monkeypatch.setenv("LOP_REMOTE_COMPUTE_API_URL", "http://staging.example.invalid")
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "LOP_REMOTE_COMPUTE_API_URL" in captured.err
    assert "remote compute did not start" in captured.err
    assert origin.requests == []


@pytest.mark.parametrize(
    "override",
    [
        "https://h.example:" + "9" * 4301,
        "https://xn--a.example",
        "https://xn--0.example",
    ],
    ids=["port-too-long", "alabel-xn--a", "alabel-xn--0"],
)
@pytest.mark.parametrize("inject_gc_warning", [False, True], ids=["plain", "slow-gc-warning"])
def test_a_base_refused_at_parse_time_reaches_the_operator_as_the_typed_sentence(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    override: str,
    inject_gc_warning: bool,
) -> None:
    """E5-1 through the CLI: one keyed sentence, and nothing was sent.

    These three used to raise from inside the resolver (a bare ``int()`` on a
    port longer than CPython's digit bound, and an ``xn--`` label that is not a
    punycode encoding reaching ``httpx.URL``). A raised exception is not the
    typed refusal, so the CLI printed the generic "remote compute failed" with
    nothing to act on. The refusal must be the override's own sentence and the
    origin must see no request at all — also when an ambient log record lands
    on stderr during language resolution.
    """
    if inject_gc_warning:
        _emit_slow_gc_warning_on_language_lookup(monkeypatch)
    monkeypatch.setenv("LOP_REMOTE_COMPUTE_API_URL", override)
    assert _run(BASE + MODEL + ["--detach", "do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    if inject_gc_warning:
        assert "slow GC pause" in captured.err  # the injected ambient record really landed
    assert _copy(captured.err) == [_t(_wr.api_override_invalid())]
    assert origin.requests == []


#: The real entry point (``[project.scripts] lop``), driven in a child process.
_LOP_ENTRY = "from local_operator.cli import main; raise SystemExit(main())"


def test_a_real_lop_process_refuses_an_undecodable_alabel_and_says_only_why(
    enabled: None, network: NetworkRecord, signed_in: int
) -> None:
    """E5-1 END TO END: the refusal survives the real process boundary.

    The in-process tests above patch the module seams; this one proves the
    installed entry point refuses the value on its own — exit 1, ONE line on
    stderr, that line the keyed sentence, no receipt on stdout, no "remote
    compute failed:" fallback and no traceback. The child is isolated exactly
    like the parent (its own ``HOME`` and config root, which is where the
    signed-in row and the mesh record it needs already live) and every
    ``CMUX_*``/``LOP_*`` variable is stripped so the test cannot read or move
    the operator's live environment; the one override is set by the test.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith(("CMUX_", "LOP_"))}
    env["LOP_REMOTE_COMPUTE_API_URL"] = "https://xn--a.example"
    result = subprocess.run(
        [sys.executable, "-c", _LOP_ENTRY, *BASE, *MODEL, "--detach", "do it"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert _copy(result.stderr) == [_t(_wr.api_override_invalid())]
    assert "remote compute failed" not in result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# The language the copy is rendered in (QA Q-1)
# ---------------------------------------------------------------------------

#: The sentences pinned below, copied VERBATIM from the shipped catalogues.
#:
#: Pinned by value on purpose. Deriving them through ``_t`` would resolve under
#: whatever locale the command just left active, so a missing install would
#: compare English against English and pass — the exact bug these tests exist
#: to catch.
_FR_PREVIEW = "Le calcul distant n’est pas encore activé pour ce compte Radient (aperçu)."
_FR_WARNING = (
    "Le calcul distant envoie vos identifiants Radient et vos requêtes à {host} au lieu de "
    "l’API Radient par défaut, car LOP_REMOTE_COMPUTE_API_URL est défini. Supprimez cette "
    "variable sauf si vous contrôlez cet hôte."
)
_HI_WARNING = (
    "रिमोट कंप्यूट आपका Radient लॉगिन और अनुरोध डिफ़ॉल्ट Radient API के बजाय {host} पर भेज रहा है, "
    "क्योंकि LOP_REMOTE_COMPUTE_API_URL सेट है। यदि आप उस होस्ट को नियंत्रित नहीं करते, तो इसे "
    "अनसेट करें।"
)
_EN_PREVIEW = "Remote compute is not enabled for this Radient account yet (preview)."
_EN_UNCONFIRMED = "network unconfirmed: this device cannot tell which network this run belongs to."


def _set_config_language(root: Path, locale: str) -> None:
    """Write the ``language:`` the resolution chain reads, as the app persists it."""
    (root / "config.yml").write_text(f"values:\n  language: {locale}\n", encoding="utf-8")


#: A logging record in the CLI's stderr format, ``%(asctime)s - %(levelname)s - %(message)s``
#: (see ``local_operator.logger.CLI_LOG_FORMAT``). The CLI's own copy is printed without a
#: timestamp or level, so anything matching is ambient rather than copy.
_LOG_RECORD = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - (?:DEBUG|INFO|WARNING|ERROR|CRITICAL) - "
)


def _copy(stderr: str) -> list[str]:
    """The lines the CLI itself wrote, without ambient logging records.

    The suite routes the root logger to stderr, so records fired during a
    command in this file land between the copy lines: ``httpx`` writes an INFO
    record per request, and ``local_operator.gc_policy`` writes a WARNING when
    a collection pause is slow. Both are ambient — they say nothing about the
    copy under test — and are dropped by the logging-record shape, not by
    message. The assertions below compare against the sentences that remain
    rather than against the raw stream.
    """
    return [line for line in stderr.splitlines() if not _LOG_RECORD.match(line)]


def _emit_slow_gc_warning_on_language_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fire a slow GC pause WARNING during the command, as CI's GC did.

    The CLI configures the root logger to stderr with the timestamped record
    format, so the warning lands in capsys' stderr between whatever the CLI
    itself prints — the ambient line that failed the release matrix's shard 5.
    """
    original = remote_cli.resolve_language

    def noisy(configured: str | None) -> str:
        logging.getLogger("local_operator.gc_policy").warning(
            "slow GC pause: generation=1 collected=599541 uncollectable=0 elapsed=723.9ms"
        )
        return original(configured)

    monkeypatch.setattr(remote_cli, "resolve_language", noisy)


def test_copy_filters_ambient_log_records_but_keeps_the_cli_lines() -> None:
    """Ambient records are dropped by shape; copy sentences survive."""
    stderr = (
        "2026-12-30 07:23:09,960 - WARNING - slow GC pause: generation=1 "
        "collected=599541 uncollectable=0 elapsed=723.9ms\n"
        '2026-12-30 07:23:09,961 - INFO - HTTP Request: GET http://x "HTTP/1.1 200 OK"\n'
        f"{_EN_PREVIEW}\n"
        "2026-12-30 07:23:09,962 - ERROR - an unrelated failure record\n"
    )
    assert _copy(stderr) == [_EN_PREVIEW]


def test_isolated_gc_policy_logger_shields_stderr_from_stale_handler(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stale failing handler on ``local_operator.gc_policy`` must not pollute stderr."""

    class _DeletedPathHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                raise FileNotFoundError("deleted tmp_path from earlier xdist test")
            except Exception:
                self.handleError(record)

    gc_logger = logging.getLogger("local_operator.gc_policy")
    root_logger = logging.getLogger()
    stale = _DeletedPathHandler()
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    saved_root_handlers = list(root_logger.handlers)
    saved_root_level = root_logger.level
    gc_logger.addHandler(stale)
    root_logger.handlers[:] = [stderr_handler]
    root_logger.setLevel(logging.WARNING)
    try:
        # Without isolation, the stale handler prints "--- Logging error ---".
        gc_logger.warning("slow GC pause: generation=1 collected=10 uncollectable=0 elapsed=500ms")
        unisolated = capsys.readouterr().err
        assert "--- Logging error ---" in unisolated

        # Under isolation, the slow-GC warning still propagates to root stderr
        # while the stale handler is detached and never pollutes stderr.
        with _isolated_gc_policy_logger():
            gc_logger.warning(
                "slow GC pause: generation=1 collected=10 uncollectable=0 elapsed=500ms"
            )
        isolated = capsys.readouterr().err
        assert "slow GC pause" in isolated
        assert "--- Logging error ---" not in isolated
        assert _copy(isolated) == []
        assert gc_logger.handlers == [stale]
    finally:
        gc_logger.removeHandler(stale)
        root_logger.handlers[:] = saved_root_handlers
        root_logger.setLevel(saved_root_level)


class _Refusing(BaseHTTPRequestHandler):
    """A real socket that answers every request with the preview 403."""

    def do_GET(self) -> None:  # noqa: N802 — the base class's spelling
        body = json.dumps({"error": "acct_not_allowlisted"}).encode("utf-8")
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — base signature
        """Silence the request log: it would land in the parent's stderr."""


@pytest.fixture()
def refusing_origin() -> Iterator[str]:
    """A loopback origin for the child process, on a port the OS picks."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Refusing)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_a_refusal_is_rendered_in_the_language_the_config_asks_for(
    isolated_roots: Path,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``language: fr`` reaches the copy on a CLI path, with no TUI to set it.

    ``cli.main`` dispatches to ``remote_command`` before any boot path runs, so
    nothing had called ``set_active_locale`` and every ``tr`` resolver here
    rendered English regardless of the setting.
    """
    _set_config_language(isolated_roots, "fr")
    origin.responses.append(httpx.Response(403, json={"error": "acct_not_allowlisted"}))
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 1
    assert _copy(capsys.readouterr().err) == [_FR_PREVIEW]


def test_the_override_warning_is_rendered_in_the_configured_language(
    isolated_roots: Path,
    signed_in: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The warning is printed from the client's constructor, which is *after*
    the install — asserted INSIDE the transport so the ordering is proven, and
    in Hindi so a locale cannot be a coincidence with the default."""
    _set_config_language(isolated_roots, "hi")
    monkeypatch.setattr(config_module, "_announced", set())
    monkeypatch.setenv("LOP_REMOTE_COMPUTE_API_URL", "http://127.0.0.1:8123")
    seen: list[str] = []
    _emit_slow_gc_warning_on_language_lookup(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(capsys.readouterr().err)
        answer = {"msg": "Run", "result": {"id": RUN_ID, "status": "running"}}
        return httpx.Response(200, json=answer)

    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(remote_cli, "_http_client", client)
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 0
    assert len(seen) == 1
    assert "slow GC pause" in seen[0]  # the injected ambient record really landed
    assert _copy(seen[0]) == [_HI_WARNING.format(host="127.0.0.1:8123")]


def test_no_language_configured_keeps_the_copy_english(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The ordinary case, unchanged: no ``language:`` key anywhere means English."""
    _emit_slow_gc_warning_on_language_lookup(monkeypatch)
    origin.responses.append(httpx.Response(403, json={"error": "acct_not_allowlisted"}))
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "slow GC pause" in err  # the injected ambient record really landed
    assert _copy(err) == [_EN_PREVIEW]


def test_a_resolver_that_raises_leaves_english_and_the_command_still_runs(
    isolated_roots: Path,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A broken language lookup is copy, never a refusal.

    The config asks for French, so English output proves the FALLBACK rather
    than the absence of a setting, and exit 0 proves the run was read anyway.
    """
    _set_config_language(isolated_roots, "fr")

    def explode() -> str:
        raise RuntimeError("no language available")

    monkeypatch.setattr(remote_cli, "resolve_language", explode)
    origin.responses.append(
        httpx.Response(200, json={"msg": "Run", "result": {"id": RUN_ID, "status": "running"}})
    )
    assert _run(["exec", "--remote-status", RUN_ID], monkeypatch) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"id": RUN_ID, "status": "running"}
    assert _copy(captured.err) == [_EN_UNCONFIRMED]


def test_a_real_lop_process_renders_the_configured_language(
    isolated_roots: Path, signed_in: int, refusing_origin: str
) -> None:
    """Q-1 ACROSS THE PROCESS BOUNDARY: ``language: fr``, a real socket, a 403.

    In-process tests set the locale on the same object they assert through;
    only a child proves the install happens before the copy on the entry point
    an operator runs. The listener is on loopback, so the override the test
    sets is the one the base rules allow, and the warning it triggers is the
    second thing that must be French.
    """
    _set_config_language(isolated_roots, "fr")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("CMUX_", "LOP_"))}
    env["LOP_REMOTE_COMPUTE_API_URL"] = refusing_origin
    result = subprocess.run(
        [sys.executable, "-c", _LOP_ENTRY, "exec", "--remote-status", RUN_ID],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert _copy(result.stderr) == [
        _FR_WARNING.format(host=refusing_origin.removeprefix("http://")),
        _FR_PREVIEW,
    ]


# ---------------------------------------------------------------------------
# The pod's secrets, the outcome vocabulary and the exit codes
# ---------------------------------------------------------------------------


def _detach(
    network: NetworkRecord,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    origin.responses.append(httpx.Response(201, json=_submitted_with_secrets(network.network_id)))
    code = _run(BASE + MODEL + ["--detach", "do it"], monkeypatch)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_the_create_secrets_never_reach_stdout_stderr_or_the_config_root(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    isolated_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--detach: the pod's token and tunnel are dropped the moment the run is read."""
    code, out, err = _detach(network, origin, monkeypatch, capsys)
    assert code == 0
    for sentinel in (RUN_TOKEN, CLOUDFLARED_TOKEN, ORIGIN_AUTH):
        assert sentinel not in out and sentinel not in err
        assert sentinel not in repr(capsys.readouterr())
    stored = [
        path.read_text(errors="replace") for path in isolated_roots.rglob("*") if path.is_file()
    ]
    for sentinel in (RUN_TOKEN, CLOUDFLARED_TOKEN, ORIGIN_AUTH):
        assert all(sentinel not in body for body in stored)


def test_the_watch_path_never_prints_the_create_secrets(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The same 201, watched to a stop: nothing secret is printed either way."""

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.extend(
        [
            httpx.Response(201, json=_submitted_with_secrets(network.network_id)),
            _poll(_stopped(network.network_id)),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert f"Remote run {RUN_ID} finished: succeeded." in captured.out
    for sentinel in (RUN_TOKEN, CLOUDFLARED_TOKEN, ORIGIN_AUTH):
        assert sentinel not in captured.out and sentinel not in captured.err


def _watched(
    network: NetworkRecord,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *polls: dict[str, Any],
) -> tuple[int, str]:
    """Submit, then answer each poll; return the exit code and stdout."""

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(remote_cli, "_sleep", no_sleep)
    origin.responses.append(httpx.Response(201, json=_submitted(network.network_id)))
    origin.responses.extend(_poll(poll) for poll in polls)
    code = _run(BASE + MODEL + ["do it"], monkeypatch)
    return code, capsys.readouterr().out


@pytest.mark.parametrize(
    ("outcome", "code", "sentence"),
    [
        ("succeeded", 0, "finished: succeeded."),
        ("failed", 1, "finished: failed."),
        ("expired", 3, "finished: expired"),
        ("cancelled", 4, "finished: cancelled."),
    ],
)
def test_each_outcome_has_its_own_sentence_and_exit_code(
    outcome: str,
    code: int,
    sentence: str,
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The OUTCOME decides the exit code, not the status: stopped is one word."""
    exit_code, out = _watched(
        network, origin, monkeypatch, capsys, _stopped(network.network_id, outcome)
    )
    assert exit_code == code
    assert f"Remote run {RUN_ID} {sentence}" in out


def test_a_deleted_run_with_no_outcome_is_a_failure(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``deleted`` is terminal; with no outcome there is nothing to claim success for."""
    exit_code, out = _watched(
        network, origin, monkeypatch, capsys, _wire_run("deleted", network.network_id)
    )
    assert exit_code == 1
    assert "no outcome this build can read" in out


def test_the_exit_code_and_the_charge_are_reported_when_the_server_sends_them(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code, out = _watched(
        network,
        origin,
        monkeypatch,
        capsys,
        _stopped(network.network_id, "failed", exit_code=2, charged_usd=0.42),
    )
    assert exit_code == 1
    assert "exit code: 2" in out
    # Quoted as the server sent it: this client computes no prices.
    assert "charged: 0.42" in out


def test_an_errored_run_is_announced_as_retrying_once_and_the_watch_goes_on(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``error`` is NOT terminal: the server retries it, and the watch waits."""
    exit_code, out = _watched(
        network,
        origin,
        monkeypatch,
        capsys,
        _wire_run("error", network.network_id),
        _wire_run("error", network.network_id),
        _stopped(network.network_id),
    )
    assert exit_code == 0
    assert out.count("retries it, so this watch continues") == 1
    assert out.count("status: error") == 1
    assert f"Remote run {RUN_ID} finished: succeeded." in out


def test_a_poll_for_another_run_stops_the_watch_without_reporting_it(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A watch that started answering about another run must not report that run."""
    other = {"id": "run_OTHER", "status": "stopped", "outcome": "succeeded"}
    exit_code, out = _watched(network, origin, monkeypatch, capsys, other)
    assert exit_code == 1
    assert "finished" not in out
    assert "run_OTHER" not in out


# ---------------------------------------------------------------------------
# A 409 is four refusals; the sentence must be the one that names the remedy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (409, {"code": "run_limit"}, _t(_wr.run_limit())),
        (409, {"error": {"code": "workload_limit"}}, _t(_wr.run_limit())),
        (409, {"code": "run_busy"}, _t(_wr.run_busy())),
        (409, {"code": "workload_busy"}, _t(_wr.run_busy())),
        (409, {"code": "name_claimed"}, _t(_wr.refusal_conflict())),
        (409, {"msg": "conflict"}, _t(_wr.refusal_conflict())),
        (
            409,
            {"msg": "This idempotency key was already used with a different request body."},
            _t(_wr.conflict()),
        ),
    ],
)
def test_a_conflict_says_which_conflict_it_was(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    body: dict[str, Any],
    expected: str,
) -> None:
    """The bug this replaces: a run limit reported as an idempotency conflict."""
    origin.responses.append(httpx.Response(status, json=body))
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    assert expected in capsys.readouterr().err


def test_the_idempotency_sentence_is_not_used_for_a_run_limit(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    origin.responses.append(httpx.Response(409, json={"code": "run_limit"}))
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert _t(_wr.run_limit()) in err
    assert _t(_wr.conflict()) not in err


# ---------------------------------------------------------------------------
# The repository refusals carry their own remedy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (repo_module.REASON_NOT_HTTPS, _t(_wr.repo_not_https_remote())),
        (repo_module.REASON_UNPUSHED, _t(_wr.repo_unpushed_commit(detail="abc123 (main)"))),
        (repo_module.REASON_NO_REMOTE, _t(_wr.repo_no_remote())),
        ("something_else", _t(_wr.repo_no_remote())),
    ],
)
def test_a_repository_refusal_names_its_reason(
    capsys: pytest.CaptureFixture[str], reason: str, expected: str
) -> None:
    from local_operator.remote_compute.errors import UnusableRepo

    detail = "abc123 (main)" if reason == repo_module.REASON_UNPUSHED else "/work/repo"
    assert remote_cli._report(UnusableRepo(reason, detail=detail)) == 1
    assert expected in capsys.readouterr().err


# ---------------------------------------------------------------------------
# --remote-delete: a finished run gives its slot back
# ---------------------------------------------------------------------------


def _recorded_run() -> None:
    """A local observation of RUN_ID, so the shared delete layer has a row to mark."""
    records_module.record_submission(
        run_id=RUN_ID,
        repo_url="https://example.invalid/repo.git",
        repo_sha=SHA,
        prompt="do it",
        size="m",
        api_origin="https://api.example.invalid",
        status="stopped",
    )


def test_remote_delete_is_registered_and_yes_is_its_confirmation() -> None:
    """Argparse level: the flag exists, takes a run id, and ``--yes`` rides with it."""
    parser = cli_module.build_cli_parser()
    args = parser.parse_args(["exec", "--remote-delete", RUN_ID, "--yes"])
    assert args.remote_delete == RUN_ID
    assert args.yes is True
    assert wants_remote(args)


def test_a_finished_run_is_deleted_and_the_local_record_is_marked(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The delete goes through the shared layer: the DELETE leaves AND the row is marked."""
    _recorded_run()
    origin.responses.extend([_poll(_stopped("n_" + "a" * 24)), httpx.Response(204)])
    assert _run(["exec", "--remote-delete", RUN_ID, "--yes"], monkeypatch) == 0
    assert f"Deleted remote run {RUN_ID}." in capsys.readouterr().out
    assert [(request.method, request.url.path) for request in origin.requests] == [
        ("GET", f"/v1/remote-compute/runs/{RUN_ID}"),
        ("DELETE", f"/v1/remote-compute/runs/{RUN_ID}"),
    ]
    assert [row.deleted for row in records_module.load() if row.run_id == RUN_ID] == [True]


def test_a_confirmed_delete_asks_with_the_run_id_and_name(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """On a terminal the question names the run, and an explicit yes is what deletes."""
    asked: list[str] = []

    def answer(question: str) -> str:
        asked.append(question)
        return "y"

    monkeypatch.setattr(remote_cli, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", answer)
    origin.responses.extend([_poll(_stopped("n_" + "a" * 24, name="nightly")), httpx.Response(204)])
    assert _run(["exec", "--remote-delete", RUN_ID], monkeypatch) == 0
    assert asked == [_t(_wr.delete_confirm(run_id=RUN_ID, name="nightly")) + " "]
    assert "DELETE" in [request.method for request in origin.requests]
    assert f"Deleted remote run {RUN_ID}." in capsys.readouterr().out


def test_a_declined_delete_deletes_nothing(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The default is no: a bare Return, or anything but yes, sends no DELETE."""
    monkeypatch.setattr(remote_cli, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda question: "")
    origin.responses.append(_poll(_stopped("n_" + "a" * 24)))
    assert _run(["exec", "--remote-delete", RUN_ID], monkeypatch) == 1
    assert _t(_wr.delete_declined(run_id=RUN_ID)) in capsys.readouterr().err
    assert [(request.method, request.url.path) for request in origin.requests] == [
        ("GET", f"/v1/remote-compute/runs/{RUN_ID}")
    ]


def test_no_terminal_and_no_yes_refuses_and_names_the_flag(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A script cannot confirm, so it must say ``--yes`` rather than delete silently."""
    monkeypatch.setattr(remote_cli, "_interactive", lambda: False)
    origin.responses.append(_poll(_stopped("n_" + "a" * 24)))
    assert _run(["exec", "--remote-delete", RUN_ID], monkeypatch) == 1
    err = capsys.readouterr().err
    assert _t(_wr.delete_needs_yes(run_id=RUN_ID)) in err
    assert "--yes" in err
    assert [(request.method, request.url.path) for request in origin.requests] == [
        ("GET", f"/v1/remote-compute/runs/{RUN_ID}")
    ]


def test_a_run_still_in_flight_is_refused_with_the_cancel_command(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mirrors the GUI's rule: delete is offered only once the run has settled."""
    origin.responses.append(_poll(_wire_run("running", "n_" + "a" * 24)))
    assert _run(["exec", "--remote-delete", RUN_ID, "--yes"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert _t(_wr.delete_in_flight(run_id=RUN_ID)) in err
    assert f"lop exec --remote-cancel {RUN_ID}" in err
    assert [request.method for request in origin.requests] == ["GET"]


def test_a_body_about_another_run_is_refused_and_deletes_nothing(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The id in the answer is the check that ties it to the question that was asked."""
    origin.responses.append(_poll(_stopped("n_" + "a" * 24, id="run_OTHER")))
    assert _run(["exec", "--remote-delete", RUN_ID, "--yes"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert _t(_wr.run_identity_mismatch(asked_for=RUN_ID, answered="run_OTHER")) in err
    assert [(request.method, request.url.path) for request in origin.requests] == [
        ("GET", f"/v1/remote-compute/runs/{RUN_ID}")
    ]


def test_a_run_body_without_a_status_is_refused_not_a_traceback(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A document this build cannot read is a sentence and an exit code, not a raise.

    The delete rule reads the run's status through :func:`is_deletable` and
    :func:`run_status`, and both raise the typed refusal for a body that carries
    none. Those reads have to sit inside the command's handler: outside it, the
    only thing a person sees for a malformed answer is a traceback.
    """
    origin.responses.append(_poll({"id": RUN_ID, "network_id": "n_" + "a" * 24}))
    assert _run(["exec", "--remote-delete", RUN_ID, "--yes"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert _t(_wr.failed(error="Radient returned a remote run without a status.")) in err
    assert "Traceback" not in err
    assert [request.method for request in origin.requests] == ["GET"]


def test_a_repeated_delete_is_idempotent_and_says_already_deleted(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The second delete gets the server's 404 and still succeeds, keeping the promise."""
    origin.responses.append(httpx.Response(404, json={"error": "no such run"}))
    assert _run(["exec", "--remote-delete", RUN_ID], monkeypatch) == 0
    assert _t(_wr.delete_already(run_id=RUN_ID)) in capsys.readouterr().out
    assert [request.method for request in origin.requests] == ["GET"]


def test_yes_beside_anything_but_delete_is_refused_not_dropped(
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(["exec", "--remote-status", RUN_ID, "--yes"], monkeypatch) == 1
    assert _t(_wr.yes_only_with_delete()) in capsys.readouterr().err
    assert origin.requests == []


# ---------------------------------------------------------------------------
# The limit refusal: wait or cancel, and the listing only on a legacy server
# ---------------------------------------------------------------------------


def _listed(*runs: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"msg": "Runs", "result": {"runs": list(runs)}})


def _settled(network_id: str, **extra: Any) -> dict[str, Any]:
    """A finished run whose settlement is recorded, so the current server stops counting it."""
    return _stopped(network_id, settled_at="2026-11-25T00:00:00Z", **extra)


#: The submit a limit refusal answers, and the one list read every case makes after it.
_LIMIT_REQUESTS = [
    ("POST", "/v1/remote-compute/runs"),
    ("GET", "/v1/remote-compute/runs"),
]


def test_a_legacy_server_gets_the_delete_advice_and_the_listing(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Zero counting rows: finished runs held by the old rule are the only explanation."""
    network_id = network.network_id
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            _listed(
                _settled(network_id, id="run_a", name="nightly"),
                _settled(network_id, id="run_b", name="backfill"),
                _wire_run("deleted", network_id, id="run_c", name="gone"),
            ),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert _t(_wr.run_limit()) in captured.err
    assert _t(_wr.run_limit_legacy()) in captured.out
    assert _t(_wr.slot_heading()) in captured.out
    assert "nightly: lop exec --remote-delete run_a" in captured.out
    assert "backfill: lop exec --remote-delete run_b" in captured.out
    assert captured.out.count("lop exec --remote-delete run_") == 2
    assert [(request.method, request.url.path) for request in origin.requests] == _LIMIT_REQUESTS


def test_a_full_page_of_settled_runs_proves_nothing_and_gets_no_advice(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A saturated page may hide a counting run: the sentence alone, no listing.

    The page is the newest rows only. With every row it shows settled, a counting
    run just past the page is exactly what it cannot show — and a current server
    would then be told to delete history that frees no slot.
    """
    network_id = network.network_id
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            _listed(
                *[
                    _settled(network_id, id=f"run_{n:03d}", name=f"run{n}")
                    for n in range(remote_cli.RUN_LIMIT_PAGE)
                ]
            ),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert _t(_wr.run_limit()) in captured.err
    assert _t(_wr.run_limit_legacy()) not in captured.out
    assert _t(_wr.slot_heading()) not in captured.out
    assert "lop exec --remote-delete" not in captured.out
    assert [(request.method, request.url.path) for request in origin.requests] == _LIMIT_REQUESTS


def test_a_short_page_of_settled_runs_still_gets_the_advice(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One row short of full is a page the server finished, so the legacy reading stands.

    The boundary is the completeness of the evidence, not caution for its own
    sake: suppressing the advice on a page that could not have hidden anything
    would leave a legacy server's stuck account with no remedy at all.
    """
    network_id = network.network_id
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            _listed(
                *[
                    _settled(network_id, id=f"run_{n:03d}", name=f"run{n}")
                    for n in range(remote_cli.RUN_LIMIT_PAGE - 1)
                ]
            ),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert _t(_wr.run_limit_legacy()) in captured.out
    assert _t(_wr.slot_heading()) in captured.out
    assert captured.out.count("lop exec --remote-delete run_") == 5
    assert [(request.method, request.url.path) for request in origin.requests] == _LIMIT_REQUESTS


def test_a_current_server_gets_no_delete_advice_and_no_listing(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Three rows that still count: wait or cancel — a delete would free nothing.

    The third row is the subtle one: ``stopped`` alone is not finished, because
    the current rule stops counting only once the settlement is recorded.
    """
    network_id = network.network_id
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            _listed(
                _wire_run("running", network_id, id="run_a"),
                _wire_run("pending", network_id, id="run_b"),
                _stopped(network_id, id="run_c"),
            ),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert _t(_wr.run_limit()) in captured.err
    assert "--remote-delete" not in captured.err
    assert _t(_wr.run_limit_legacy()) not in captured.out
    assert _t(_wr.slot_heading()) not in captured.out
    assert "lop exec --remote-delete" not in captured.out
    assert [(request.method, request.url.path) for request in origin.requests] == _LIMIT_REQUESTS


def test_one_counting_run_beside_finished_ones_gets_no_delete_advice(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A legacy server cannot be proven while any row still counts, so no advice is printed."""
    network_id = network.network_id
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            _listed(
                _wire_run("running", network_id, id="run_a"),
                _settled(network_id, id="run_b", name="nightly"),
                _settled(network_id, id="run_c", name="backfill"),
            ),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert _t(_wr.run_limit()) in captured.err
    assert _t(_wr.run_limit_legacy()) not in captured.out
    assert _t(_wr.slot_heading()) not in captured.out
    assert "lop exec --remote-delete" not in captured.out
    assert [(request.method, request.url.path) for request in origin.requests] == _LIMIT_REQUESTS


def test_a_listing_that_fails_leaves_the_sentence_alone(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed read is not evidence of a legacy server, so the sentence is the whole answer."""
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            httpx.Response(500, json={"error": "boom"}),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    captured = capsys.readouterr()
    assert _t(_wr.run_limit()) in captured.err
    assert "--remote-delete" not in captured.err
    assert _t(_wr.run_limit_legacy()) not in captured.out
    assert _t(_wr.slot_heading()) not in captured.out
    assert "lop exec --remote-delete" not in captured.out
    assert [(request.method, request.url.path) for request in origin.requests] == _LIMIT_REQUESTS


def test_the_legacy_listing_is_capped_at_five(
    enabled: None,
    network: NetworkRecord,
    signed_in: int,
    origin: _Origin,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    network_id = network.network_id
    origin.responses.extend(
        [
            httpx.Response(409, json={"code": "run_limit"}),
            _listed(*[_settled(network_id, id=f"run_{n}", name=f"run{n}") for n in range(8)]),
        ]
    )
    assert _run(BASE + MODEL + ["do it"], monkeypatch) == 1
    assert capsys.readouterr().out.count("lop exec --remote-delete run_") == 5


def test_counting_counts_every_status_but_deleted_and_a_settled_stop() -> None:
    """The counting arms spelled out against the server's own predicate.

    The server counts ``status != deleted AND NOT (status == stopped AND
    settled_at != null)``, so every status that is not an explicit deletion or a
    settled stop holds a slot — including the ones this build cannot act on and
    the ones it does not recognise. An unreadable row counting is the fail-safe:
    calling it finished could recommend tearing down live work.
    """
    network_id = "n_" + "a" * 24
    settled = {"settled_at": "2026-11-25T00:00:00Z"}
    cases: dict[str, dict[str, Any]] = {
        "pending": _wire_run("pending", network_id),
        "reconciling": _wire_run("reconciling", network_id),
        "running": _wire_run("running", network_id),
        "stopping": _wire_run("stopping", network_id),
        "revoking": _wire_run("revoking", network_id),
        # ``error`` is retried by the server, so it still holds the slot.
        "error": _wire_run("error", network_id),
        # A token this build cannot read counts rather than being dropped.
        "some_new_state": _wire_run("some_new_state", network_id),
        # ``stopped`` alone is not finished: only the settlement releases the slot.
        "stopped, unsettled": _stopped(network_id),
        "stopped, settled": _stopped(network_id, **settled),
        "deleted": _wire_run("deleted", network_id),
    }
    counted = {case: remote_cli._counting(run) for case, run in cases.items()}
    assert counted == {
        "pending": True,
        "reconciling": True,
        "running": True,
        "stopping": True,
        "revoking": True,
        "error": True,
        "some_new_state": True,
        "stopped, unsettled": True,
        "stopped, settled": False,
        "deleted": False,
    }


# ---------------------------------------------------------------------------
# The copy names the server's remedy, and the delete advice only where it applies
# ---------------------------------------------------------------------------


def test_every_locale_s_limit_copy_waits_or_cancels_and_the_legacy_one_deletes() -> None:
    """A locale that named only delete would recommend destroying a run for nothing."""
    from local_operator.i18n import catalogues

    for locale in catalogues.locales():
        messages = catalogues.load_catalogue(locale, "wire.remote_compute")
        assert "--remote-delete" in messages["wire.remote_compute.alone"], locale
        assert "--remote-cancel" in messages["wire.remote_compute.alone"], locale
        assert "--remote-status" in messages["wire.remote_compute.alone"], locale
        # The limit sentence waits or cancels: finishing and settling is what frees
        # a slot on the current server, and deleting is destructive.
        assert "--remote-cancel" in messages["wire.remote_compute.run_limit"], locale
        assert "--remote-delete" not in messages["wire.remote_compute.run_limit"], locale
        # The legacy sentence is the only place a delete is recommended, and it says
        # the delete is permanent and asks for confirmation.
        assert "--remote-delete" in messages["wire.remote_compute.run_limit_legacy"], locale
        assert "--remote-cancel" not in messages["wire.remote_compute.run_limit_legacy"], locale
        assert set(messages) == set(catalogues.load_catalogue("en", "wire.remote_compute")), locale
        help_messages = catalogues.load_catalogue(locale, "cli.exec_remote_help")
        assert set(help_messages) == set(
            catalogues.load_catalogue("en", "cli.exec_remote_help")
        ), locale
        assert "--remote-delete" in help_messages["cli.exec_remote_help.yes"], locale
