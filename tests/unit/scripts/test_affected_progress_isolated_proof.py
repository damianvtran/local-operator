"""The isolated child-path proof rows of ``scripts/pytest_plugins/affected_progress.py``.

``make test-affected ISOLATED=<abs>`` (``scripts/affected_isolated.py``) must
prove that EVERY pytest process of its launch, controller and each xdist worker
(replacements included), ran with the isolated HOME/config/XDG/TMPDIR. Only the
processes themselves can say so: these cells run a real pytest, in-process and
with ``-n 2``, on a trivial file and read back the rows the plugin wrote.

The proof file is pre-created by the shim (``O_EXCL``); the plugin only appends.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import affected_isolated, affected_tests
from scripts.pytest_plugins import affected_progress

NONCE = "ab" * 16
REPO_ROOT = Path(__file__).resolve().parents[3]


def _run(tmp_path: Path, workers: str, body: str = "def test_a():\n    pass\n") -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pytest.ini").write_text("[pytest]\n")
    (proj / "test_x.py").write_text(body)
    proof = tmp_path / f"childpaths-{NONCE}.jsonl"
    proof.touch(mode=0o600)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "LOP_AFFECTED"))}
    affected_tests.record_env(env, tmp_path / "rec.jsonl", None)
    env[affected_progress.PROOF_ENV] = str(proof)
    env[affected_progress.NONCE_ENV] = NONCE
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-n",
            workers,
            "test_x.py",
        ],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return proof


def _rows(proof: Path) -> list[dict]:
    return [json.loads(line) for line in proof.read_text().splitlines()]


def test_in_process_run_writes_one_open_and_one_close_with_no_gateways(tmp_path: Path) -> None:
    rows = _rows(_run(tmp_path, "0"))
    assert [r["kind"] for r in rows] == ["open", "close"], rows
    opened, closed = rows
    assert opened["nonce"] == closed["nonce"] == NONCE
    assert opened["pid"] == closed["pid"]
    assert closed["gateways"] == []
    # The record path is carried so the launcher can cross-check the
    # controller count against the selector's own per-run record.
    assert opened["record"] == str(tmp_path / "rec.jsonl")
    assert set(affected_progress.PROOF_PATH_VARS) <= set(opened["paths"])


def test_xdist_run_proves_the_controller_and_every_started_worker(tmp_path: Path) -> None:
    rows = _rows(_run(tmp_path, "2", "def test_a():\n    pass\n\ndef test_b():\n    pass\n"))
    opens = [r for r in rows if r["kind"] == "open"]
    closes = [r for r in rows if r["kind"] == "close"]
    workers = [r for r in rows if r["kind"] == "worker"]
    assert len(opens) == len(closes) == 1, rows
    controller = opens[0]["pid"]
    assert sorted(closes[0]["gateways"]) == ["gw0", "gw1"]
    assert sorted(w["workerid"] for w in workers) == ["gw0", "gw1"]
    for worker in workers:
        assert worker["nonce"] == NONCE
        # Handed down through workerinput AND visible as the parent pid.
        assert worker["controller_pid"] == controller
        assert worker["ppid"] == controller
        assert worker["pid"] != controller
    # The whole launch verifies against itself (paths here are the caller's,
    # so only the structural part is asserted).
    report = affected_isolated.verify_proof_rows(rows, NONCE)
    assert report.problems == [] and report.controllers == 1 and report.workers == 2


def test_a_replaced_worker_is_listed_and_proven(tmp_path: Path) -> None:
    # gw0 dies once mid-test; xdist starts a replacement (gw2) that must
    # write its own row, and the controller's close row names all three.
    marker = tmp_path / "died-once"
    body = (
        "import os\n"
        "def _die_once():\n"
        "    if os.environ.get('PYTEST_XDIST_WORKER') == 'gw0' \\\n"
        f"            and not os.path.exists({str(marker)!r}):\n"
        f"        open({str(marker)!r}, 'w').close()\n"
        "        os._exit(1)\n"
        "def test_a():\n"
        "    _die_once()\n"
        "def test_b():\n"
        "    _die_once()\n"
        "def test_c():\n"
        "    _die_once()\n"
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pytest.ini").write_text("[pytest]\n")
    (proj / "test_x.py").write_text(body)
    proof = tmp_path / f"childpaths-{NONCE}.jsonl"
    proof.touch(mode=0o600)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "LOP_AFFECTED"))}
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(affected_tests.PLUGIN_DIR),
            *(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p),
        ]
    )
    env["PYTEST_PLUGINS"] = affected_tests.PLUGIN
    env[affected_progress.PROOF_ENV] = str(proof)
    env[affected_progress.NONCE_ENV] = NONCE
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "test_x.py"],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if not marker.exists():
        pytest.skip("the scheduler never sent test_a to gw0")
    proj_rows = _rows(proof)
    closes = [r for r in proj_rows if r["kind"] == "close"]
    workers = sorted(r["workerid"] for r in proj_rows if r["kind"] == "worker")
    assert len(closes) == 1
    assert "gw0" in closes[0]["down"]
    assert len(closes[0]["gateways"]) == 3, closes
    assert workers == sorted(closes[0]["gateways"])
    assert affected_isolated.verify_proof_rows(proj_rows, NONCE).problems == []


def test_without_the_variable_nothing_is_written_and_scrub_removes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(affected_progress.PROOF_ENV, "/nonexistent/proof")
    monkeypatch.setenv(affected_progress.NONCE_ENV, NONCE)
    affected_progress._scrub_environment()
    assert affected_progress.PROOF_ENV not in os.environ
    assert affected_progress.NONCE_ENV not in os.environ


def test_a_real_xdist_run_in_the_iso_environment_passes_e5_with_its_paths(tmp_path: Path) -> None:
    """End to end for E5's path rule: the environment the shim builds, a real
    `-n 2` run, and verification against the iso paths, interpreter and checkout."""
    iso = str(tmp_path / "iso")
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pytest.ini").write_text("[pytest]\n")
    (proj / "test_x.py").write_text("def test_a():\n    pass\n\ndef test_b():\n    pass\n")
    proof = tmp_path / f"childpaths-{NONCE}.jsonl"
    proof.touch(mode=0o600)
    env = affected_isolated.iso_env(iso, os.environ, str(proof), NONCE)
    # What the selector adds on top (record_env), plus this checkout for the
    # `local_operator` lookup (the real run's venv imports it from the root).
    affected_tests.record_env(env, tmp_path / "rec.jsonl", None)
    env["PYTHONPATH"] += os.pathsep + str(REPO_ROOT)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "test_x.py"],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    expect = affected_isolated.Expected(
        paths=affected_isolated.iso_paths(iso), interpreter=sys.executable, root=str(REPO_ROOT)
    )
    report = affected_isolated.verify_proof_rows(_rows(proof), NONCE, expect)
    assert report.problems == [] and (report.controllers, report.workers) == (1, 2)
    # And the same run judged against ANOTHER home is refused.
    other = dict(affected_isolated.iso_paths(str(tmp_path / "elsewhere")))
    wrong = affected_isolated.Expected(paths=other, interpreter=sys.executable, root=str(REPO_ROOT))
    assert affected_isolated.verify_proof_rows(_rows(proof), NONCE, wrong).problems
