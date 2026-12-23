"""A refusal in the borrower's language, with the owner's exact words kept after it."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import local_operator
from local_operator.i18n import catalogues
from local_operator.i18n.messages import RenderedMessage
from local_operator.network.credentials.forge import refusal_text
from local_operator.network.credentials.forge.errors import REFUSAL_CODES, ForgeRefusal


def test_every_code_has_a_sentence_with_room_for_the_detail() -> None:
    path = Path(catalogues.catalogue_root()) / "en" / "cli.forge.json"
    source = json.loads(path.read_text("utf-8"))
    assert set(source) == {f"cli.forge.refusal.{code}" for code in REFUSAL_CODES}
    assert all(re.search(r"\S \{detail\}$", text) for text in source.values())


def test_english_says_only_the_exact_message_without_control_characters() -> None:
    refusal = ForgeRefusal("no_force", "feat/a has \x1b[2Jcommits")
    assert refusal_text.refusal_line(refusal) == "[no_force] feat/a has [2Jcommits"


def test_another_language_says_the_meaning_and_keeps_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        refusal_text, "_text", lambda msg: RenderedMessage(f"Refus. {msg.params['detail']}", "fr")
    )
    line = refusal_text.refusal_line(ForgeRefusal("no_force", "feat/a has commits"))
    assert line == "[no_force] Refus. feat/a has commits"


def test_the_guide_says_what_to_do_for_every_code() -> None:
    guide = Path(local_operator.__file__).parent / "guides" / "network" / "GUIDE.md"
    rows = re.findall(r"^\| `(\w+)` \| [^|]+ \| [^|]+ \|$", guide.read_text("utf-8"), re.M)
    assert sorted(rows) == sorted(REFUSAL_CODES)
