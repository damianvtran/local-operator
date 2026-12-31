"""Paid CLI preflight, owner binding, wire guards and uncertain-response replay."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import uuid
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator import cli
from local_operator.i18n.text import active_locale, set_active_locale
from local_operator.providers.auth_store import AuthStore
from local_operator.remote_compute.cloud_client import (
    CLOUD_BASE_PATH,
    CloudComputeClient,
)
from local_operator.remote_compute.errors import InvalidRequest

SID = "a" * 32
MODEL = "vendor/chat-2.5"
PRICE = "0.123456789012"
COMMAND = str(uuid.uuid4())
PREPARE = ["cloud", "prepare", "--mode", "fast", "--model", MODEL]
RESUME = ["cloud", "resume", f"cloud:{SID}", "  private task  ", "--prepared"]


class _Origin:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.policy: dict[str, Any] = {
            "version": 1,
            "draft_idle_seconds": 300,
            "minimum_billable_seconds": 60,
            "hold_horizon_seconds": 7200,
        }
        self.mode: dict[str, Any] = {
            "id": "fast",
            "pool": "on_demand",
            "ready": True,
            "price_usd_per_hour": PRICE,
            "display_price": "$0.13",
            "idle_timeout_seconds": 1800,
        }
        self.capacity: dict[str, Any] = {
            "enabled": True,
            "eligible": True,
            "funded": True,
            "size": "m",
            "compute_modes": [self.mode],
            "prepare_policy": self.policy,
        }
        self.model: dict[str, Any] = {
            "id": MODEL,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }
        self.prepared: dict[str, Any] = {
            "session_id": SID,
            "status": "provisioning",
            "compute_mode": "fast",
            "model": MODEL,
            "active_generation": 3,
            "is_prewarm_draft": True,
        }
        self.accepted: dict[str, Any] = {
            "accepted": True,
            "queued": True,
            "status": "provisioning",
            "command_id": COMMAND,
        }
        self.status = 202
        self.capacity_status = 200
        self.lose = False

    def request(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer fixture-only"
        path = request.url.path.removeprefix(CLOUD_BASE_PATH)
        if request.method == "GET":
            if path == "/v1/models":
                return httpx.Response(200, json={"data": [self.model]})
            if path == "/capacity":
                return httpx.Response(self.capacity_status, json=self.capacity)
            pytest.fail(f"unexpected read: {path}")
        self.posts.append((path, json.loads(request.content)))
        if self.lose:
            self.lose = False
            raise httpx.ReadError("private transport failure", request=request)
        if self.status != 202:
            return httpx.Response(self.status, json={"message": "private upstream error"})
        return httpx.Response(202, json=self.prepared if path == "/prepare" else self.accepted)


def _sign_in(account: str, endpoint: str = "https://api.radienthq.com/v1") -> None:
    with closing(AuthStore()) as store:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": account,
                "api_endpoint": endpoint,
                "access": "fixture-only",
            },
        )


@pytest.fixture()
def origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Origin]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("LOP_REMOTE_COMPUTE_API_URL", raising=False)
    before = active_locale()
    set_active_locale("en")
    _sign_in("owner-A")
    server = _Origin()
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda: original(transport=httpx.MockTransport(server.request))
    )
    yield server
    set_active_locale(before)


@pytest.fixture(scope="module")
def parser() -> argparse.ArgumentParser:
    return cli.build_cli_parser()


@pytest.fixture()
def run(parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]):
    def invoke(argv: list[str], expected: int = 0) -> tuple[str, str]:
        rc = cli.cloud_command(parser.parse_args(argv))
        out, err = capsys.readouterr()
        assert rc == expected, (out, err)
        assert all(
            value not in out + err for value in ("private", "fixture-only", "owner-A", "Traceback")
        )
        return out.strip(), err

    return invoke


def _prepared(run) -> str:
    code, _ = run([*PREPARE, "--quote-only"])
    out, _ = run([*PREPARE, "--accept", code])
    return out.split("--prepared ")[1]


def test_quote_and_non_interactive_yolo_are_read_only(origin, run):
    code, terms = run([*PREPARE, "--quote-only"])
    assert str(uuid.UUID(code.split(".")[0])) == code.split(".")[0]
    for expected in (
        "fast",
        MODEL,
        PRICE,
        "image pull",
        "1m",
        "2h",
        "hold, not a charge",
        "settlement",
        "5m",
        "30m",
        "costs extra",
        "--prepared",
    ):
        assert expected in terms
    assert "$0.13" not in terms
    _, err = run([*PREPARE, "--yolo"], 2)
    assert "--accept" in err and "No draft requested" in err
    assert not origin.posts


@pytest.mark.parametrize(
    "answer", ["\n", "y\n", "no\n", "Yes\n", " yes\n", "yes \n", "yes", "yes\n"]
)
def test_interactive_requires_typed_consent(origin, run, answer, monkeypatch):
    stdin = io.StringIO(answer)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    _, err = run(PREPARE, 0 if answer == "yes\n" else 1)
    assert err.index("settlement") < err.index("--accept") < err.index("Type yes")
    assert len(origin.posts) == int(answer == "yes\n")


@pytest.mark.parametrize("mode", ["fast", "cheap"])
def test_lost_prepare_and_lost_first_prompt_replay_exact_wire_ids(origin, run, mode):
    origin.mode.update(
        id=mode,
        pool="spot" if mode == "cheap" else "on_demand",
        idle_timeout_seconds=600 if mode == "cheap" else 1800,
    )
    origin.prepared.update(compute_mode=mode)
    argv = ["cloud", "prepare", "--mode", mode, "--model", f"radient/{MODEL}"]
    code, _ = run([*argv, "--quote-only"])
    request = code.split(".")[0]
    accept = [*argv, "--accept", code]
    origin.lose = True
    assert code in run(accept, 1)[1]
    out, _ = run(accept)
    assert f"cloud:{SID}" in out and "provisioning" in out and MODEL in out
    assert (
        origin.posts
        == [
            (
                "/prepare",
                {
                    "client_request_id": request,
                    "model": MODEL,
                    "compute_mode": mode,
                    "accepted_prepare": {"version": 1, "price_usd_per_hour": PRICE},
                },
            )
        ]
        * 2
    )
    send = [*RESUME, out.split("--prepared ")[1]]
    origin.lose = True
    assert "Charges may apply" in run(send, 1)[1]
    # Recovery after sleep must replay only the already accepted command.
    origin.accepted.update(status="hibernated", queued=False)
    sent, _ = run(send)
    assert COMMAND in sent and "accepted" in sent
    assert (
        origin.posts[2:]
        == [
            (
                f"/sessions/{SID}/steer",
                {
                    "request_id": str(uuid.uuid5(uuid.UUID(request), SID)),
                    "text": RESUME[3],
                    "prepared": {
                        "version": 1,
                        "active_generation": 3,
                        "compute_mode": mode,
                        "client_request_id": request,
                        "model": MODEL,
                    },
                },
            )
        ]
        * 2
    )


@pytest.mark.parametrize(
    ("block", "key", "bad"),
    [
        ("capacity", "enabled", "false"),
        ("capacity", "eligible", 1),
        ("capacity", "funded", False),
        ("capacity", "offered", 0),
        ("capacity", "prepare_policy", None),
        ("policy", "draft_idle_seconds", 600),
        ("policy", "version", True),
        ("policy", "minimum_billable_seconds", 0),
        ("policy", "hold_horizon_seconds", None),
        ("mode", "pool", "spot"),
        ("mode", "ready", "true"),
        ("mode", "id", "unknown"),
        ("mode", "idle_timeout_seconds", 1800.1),
        ("model", "id", "missing"),
        ("model", "architecture", {}),
        *(
            ("mode", "price_usd_per_hour", p)
            for p in (None, 0.04, "-1", "0", "0.0", "1e-7", "NaN", "∞", "0.5\n")
        ),
    ],
)
def test_unavailable_or_untrusted_offers_never_spend(origin, run, block, key, bad):
    block = getattr(origin, block)
    if bad is None:
        del block[key]
    else:
        block[key] = bad
    out, err = run([*PREPARE, "--quote-only"], 1)
    assert not out and err and not origin.posts


def test_duplicate_modes_redirects_and_untrusted_defaults(origin, run):
    origin.capacity_status = 302
    run([*PREPARE, "--quote-only"], 1)
    origin.capacity_status = 200
    origin.capacity["compute_modes"].append(origin.mode)
    run([*PREPARE, "--quote-only"], 1)
    for model in ("default", "auto", "radient/", "radient-cloud", "x\x1b[2J"):
        run([*PREPARE[:-1], model], 2)
    assert not origin.posts


def test_quote_change_wrong_owner_or_hub_cannot_reuse_authorization(
    origin, run, monkeypatch, tmp_path
):
    code, _ = run([*PREPARE, "--quote-only"])
    receipt = _prepared(run)
    origin.mode["price_usd_per_hour"] = "0.2"
    run([*PREPARE, "--accept", code], 2)
    origin.mode["price_usd_per_hour"] = PRICE
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "other"))
    _sign_in("owner-B")
    run([*PREPARE, "--accept", code], 2)
    run([*RESUME, receipt], 1)
    monkeypatch.setenv("LOP_REMOTE_COMPUTE_API_URL", "https://another.invalid")
    run([*PREPARE, "--accept", code], 1)
    assert len(origin.posts) == 1


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("model", "vendor/other"),
        ("compute_mode", "cheap"),
        ("session_id", "../other"),
        ("is_prewarm_draft", "true"),
        ("active_generation", True),
        ("status", "hibernated"),
    ],
)
def test_uncertain_prepare_reply_is_not_a_receipt(origin, run, key, bad):
    origin.prepared[key] = bad
    code, _ = run([*PREPARE, "--quote-only"])
    out, err = run([*PREPARE, "--accept", code], 1)
    assert not out and code in err and "Charges may apply" in err
    assert len(origin.posts) == 1


def test_wrong_draft_or_changed_receipt_never_wakes_or_steers(origin, run):
    receipt = _prepared(run)
    for changed in (
        receipt.replace(".3.", ".4."),
        receipt.replace(".fast.", ".cheap."),
        receipt + "0",
    ):
        run([*RESUME, changed], 1)
    run([*RESUME[:2], "b" * 32, *RESUME[3:], receipt], 1)
    run([*RESUME, receipt, "--model", "other"], 2)
    assert len(origin.posts) == 1


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 409, 503])
def test_refusal_never_downgrades_or_prints_error_body(origin, run, status):
    receipt = _prepared(run)
    origin.status = status
    _, err = run([*RESUME, receipt], 1)
    assert err and len(origin.posts) == 2 and "prepared" in origin.posts[-1][1]
    if status == 409:
        assert "expired" in err


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("accepted", 1),
        ("command_id", "private"),
        ("queued", "false"),
        ("status", "deleted"),
    ],
)
def test_unverified_steer_ack_is_uncertain(origin, run, key, bad):
    receipt = _prepared(run)
    origin.accepted[key] = bad
    out, err = run([*RESUME, receipt], 1)
    assert not out and "Charges may apply" in err
    assert len(origin.posts) == 2


def test_prepared_missing_prompt_or_bad_receipt_never_opens_tui(origin, run):
    receipt = _prepared(run)
    run([*RESUME[:3], "--prepared", receipt], 2)
    run([*RESUME, ""], 2)
    run([*RESUME[:3], "é" * 16385, "--prepared", receipt], 2)
    assert len(origin.posts) == 1


def test_legacy_prepare_body_and_image_refusal(origin):
    async def check():
        async with CloudComputeClient() as client:
            await client.prepare(compute_mode="cheap")
            with pytest.raises(InvalidRequest):
                await client.steer(SID, "text", images=[{}], prepared={"version": 1})

    asyncio.run(check())
    assert origin.posts == [("/prepare", {"compute_mode": "cheap"})]
