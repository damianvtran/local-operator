"""Two people, two computers: one asks, the other's agent saves it. Nobody clicks.

Every step is its own process with its own HOME, going through the real ``secret`` tool,
``lop`` command, encrypted store and HTTP client. Only Radient is played by a fixture.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest

from local_operator.secrets.access import open_store
from local_operator.team_bridge.types import VaultItemPill

from ._clickfree import FakeRadient, make_home, run

STEP = "tests.unit.vault_agent._clickfree"
LOP = "local_operator.cli"


@pytest.fixture
def radient() -> Iterator[FakeRadient]:
    fake = FakeRadient()
    yield fake
    fake.close()


def test_one_message_sends_and_the_other_agent_saves_and_uses_it(
    radient: FakeRadient, tmp_path: Path
) -> None:
    value = "synthetic-" + secrets.token_urlsafe(24)
    alice = make_home(tmp_path / "alice", "alice", radient.url)
    ola = make_home(tmp_path / "ola", "bob", radient.url)
    open_store(alice, create=True).set("OPENAI_KEY", value.encode(), description="OpenAI")
    transcript: list[str] = []

    def step(who: str, root: Path, *command: str) -> str:
        done = run(root, radient.url, *command)
        text = done.stdout + done.stderr
        transcript.append(f"[{who}] {' '.join(command[1:])}\n{text}".rstrip())
        assert done.returncode == 0, text + "\n".join(radient.calls)
        return done.stdout

    # Both computers start. Each sets itself up, silently and once.
    assert step("Alice", alice, STEP, "start") == ""
    assert step("Ola", ola, STEP, "start") == ""
    assert step("Alice", alice, STEP, "start") == ""
    assert len(radient.devices) == 2 and radient.count("/vaults/agent/device") == 2

    send = {"op": "vault_share", "source_secret": "OPENAI_KEY", "recipient": "Ola"}
    sent = step("Alice", alice, STEP, "tool", json.dumps(send), "Send Ola my OpenAI key")
    found = re.search(r'"vault_id": "(vlt_\w+)", "item_id": "(vit_\w+)"', sent)
    assert found, sent
    assert "expires on 20" in sent and "isn't set up" not in sent

    # What Ola's agent is shown with the message, and the call it names.
    hint = VaultItemPill(found[1], found[2]).agent_hint()
    transcript.append(f"[Ola] message reference\n{hint}")
    take = {"op": "vault_resolve", "vault_id": found[1], "item_id": found[2], "save_as": "OLA_KEY"}
    assert all(f'"{part}"' in hint for part in (take["op"], found[1], found[2]))
    step("Ola", ola, STEP, "tool", json.dumps(take), "Save the key Alice sent")
    assert open_store(ola).get("OLA_KEY").decode() == value

    used = step(
        "Ola",
        ola,
        LOP,
        "secret",
        "run",
        "--secret",
        "OLA_KEY",
        "--",
        "sh",
        "-c",
        'printf %s "$OLA_KEY" | shasum -a 256',
    )
    assert used.split()[0] == hashlib.sha256(value.encode()).hexdigest()

    seen = "\n".join(transcript)
    print(seen)
    assert value not in seen
    assert all(value not in body for body in radient.wire)
    # Not in any file either, on either computer: logs, crash reports, Vault records.
    for root in (alice, ola):
        for path in root.parent.rglob("*"):
            assert not path.is_file() or value.encode() not in path.read_bytes(), path
        # The one-hour grants were never saved.
        grants = [p for p in (root / "vault").iterdir() if b"vdl_" in p.read_bytes()]
        assert grants == []
    assert not [call for call in radient.calls if "FAULT" in call]
