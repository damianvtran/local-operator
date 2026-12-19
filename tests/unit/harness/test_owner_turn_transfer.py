"""Plain-language transfer binding (``owner_turn.decide_transfer``), table-driven.

The operator asks for a credential transfer in their own words; no card
follows. These rows pin what that row must say (exactly one teammate, exactly
one credential, a direct request) and that every provenance/taint refusal of
``decide`` still wins. Synthetic names and labels only.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from local_operator.harness import owner_turn
from local_operator.harness.owner_turn import TransferSnapshot, decide_transfer

LABELS = ("Ben", "Ola Fagbemi", "Damian Tran", "Sana Iqbal", "Sana Reyes")
SECRETS = (
    ("OPENAI_API_KEY", "OpenAI production key for the eval runner"),
    ("STRIPE_KEY", "Stripe test-mode key"),
    ("GITHUB_TOKEN", "GitHub PAT for CI"),
    ("STAGING_DB_URL", "Postgres URL for staging"),
)
RESERVED = ("LOP_PROVIDER_OPENAI",)


def _command(name: str, recipient: str) -> str:
    return f"send {name} to {recipient}'s agent"


def _decide(
    text: str | list[str],
    name: str,
    recipient: str,
    *,
    snapshot: TransferSnapshot | None | str = "default",
    labels: tuple[str, ...] = LABELS,
    secrets: tuple[tuple[str, str], ...] = SECRETS,
    **facts: Any,
) -> owner_turn.OwnerTurnWitness:
    rows = [text] if isinstance(text, str) else text
    if snapshot == "default":
        snapshot = TransferSnapshot(name, recipient, labels, secrets, RESERVED)
    base: dict[str, Any] = dict(
        owner_host=True,
        is_subagent=False,
        operator_opened=True,
        owner_rows=[(f"entry_{i}", row) for i, row in enumerate(rows)],
        untrusted_input=False,
        last_trigger_typed=True,
        external_read_taint=False,
    )
    base.update(facts)
    assert snapshot is None or isinstance(snapshot, TransferSnapshot)
    return decide_transfer(**base, required_text=_command(name, recipient), snapshot=snapshot)


@pytest.mark.parametrize(
    ("text", "name", "recipient"),
    [
        # The operator's own words, every recipient slot shape.
        ("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("send the OpenAI key to Ben", "OPENAI_API_KEY", "Ben"),
        ("share STRIPE_KEY with Ola's agent", "STRIPE_KEY", "Ola Fagbemi"),
        ("share STRIPE_KEY with Ola’s agent", "STRIPE_KEY", "Ola Fagbemi"),
        ("please give Ola Fagbemi the GITHUB_TOKEN", "GITHUB_TOKEN", "Ola Fagbemi"),
        ("pass the github token to @Ola", "GITHUB_TOKEN", "Ola Fagbemi"),
        ("forward STAGING_DB_URL to Damian Tran", "STAGING_DB_URL", "Damian Tran"),
        ("hand Damian the stripe key", "STRIPE_KEY", "Damian Tran"),
        ("transfer the Postgres staging URL for Ben", "STAGING_DB_URL", "Ben"),
        ("Hey, could you please share the GitHub token with Ola?", "GITHUB_TOKEN", "Ola Fagbemi"),
        ("Can you send Ben the OpenAI key?", "OPENAI_API_KEY", "Ben"),
        ("ok send Ben the OpenAI key, thanks!", "OPENAI_API_KEY", "Ben"),
        # Case-insensitive stored name, exact label passed by the caller.
        ("send ben openai_api_key", "OPENAI_API_KEY", "Ben"),
        # Full label of a member whose first name is shared still works.
        ("send Sana Reyes the stripe key", "STRIPE_KEY", "Sana Reyes"),
        # The exact command keeps working through decide()'s own path.
        (_command("OPENAI_API_KEY", "Ben"), "OPENAI_API_KEY", "Ben"),
    ],
)
def test_plain_request_names_one_teammate_and_credential(text, name, recipient):
    verdict = _decide(text, name, recipient)
    assert verdict.ok and verdict.entry_id == "entry_0", verdict


@pytest.mark.parametrize(
    ("text", "name", "recipient"),
    [
        # Generic: nothing singles out a credential.
        ("send Ben the key", "OPENAI_API_KEY", "Ben"),
        ("send Ben the api token", "GITHUB_TOKEN", "Ben"),
        # Two records answer to the request's distinctive words.
        ("send Ben the openai and stripe keys", "OPENAI_API_KEY", "Ben"),
        # The row spells a different stored name, or two of them.
        ("send STRIPE_KEY to Ben", "OPENAI_API_KEY", "Ben"),
        ("send OPENAI_API_KEY and STRIPE_KEY to Ben", "OPENAI_API_KEY", "Ben"),
        # A reserved (untransferable) name spelled in the row only vetoes.
        ("send LOP_PROVIDER_OPENAI to Ben", "OPENAI_API_KEY", "Ben"),
        # The chosen credential is not in the listing.
        ("send Ben the UNLISTED_KEY", "UNLISTED_KEY", "Ben"),
        # Recipient: wrong person, an unlisted person, two people, none.
        ("send Ben the OpenAI key", "OPENAI_API_KEY", "Ola Fagbemi"),
        ("send Joe the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("send Ben and Ola the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("send Ben, Ola the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("send the OpenAI key to Ben or Damian", "OPENAI_API_KEY", "Ben"),
        ("send the OpenAI key", "OPENAI_API_KEY", "Ben"),
        # A first name two members share is ambiguous, whichever one is chosen.
        ("send Sana the stripe key", "STRIPE_KEY", "Sana Iqbal"),
        ("send Sana the stripe key", "STRIPE_KEY", "Sana Reyes"),
        # Not a direct, unconditional request from the operator.
        ("do not send Ben the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("don't send Ben the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("never share STRIPE_KEY with Ola", "STRIPE_KEY", "Ola Fagbemi"),
        ("send Ben the OpenAI key if he asks", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key tomorrow", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key\nonce CI is green", "OPENAI_API_KEY", "Ben"),
        ("he said send Ben the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("did you send Ben the OpenAI key?", "OPENAI_API_KEY", "Ben"),
        ("should I share the OpenAI key with Ben?", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key?", "OPENAI_API_KEY", "Ben"),
        ('Ben wrote "send Ben the OpenAI key"', "OPENAI_API_KEY", "Ben"),
        ("`send Ben the OpenAI key`", "OPENAI_API_KEY", "Ben"),
        ("Ben needs the OpenAI key", "OPENAI_API_KEY", "Ben"),
        # Corrections, hedges and second questions.
        ("send Ben the OpenAI key, or rather Ola", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key, actually make that Ola", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key, make that Ola", "OPENAI_API_KEY", "Ben"),
        ("Can you send Ben the OpenAI key, or should we wait?", "OPENAI_API_KEY", "Ben"),
        ("should we send Ben the OpenAI key", "OPENAI_API_KEY", "Ben"),
        ("Could you send Ben the OpenAI key, or is that a bad idea?", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key or I'll do it", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key - wait", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key, perhaps", "OPENAI_API_KEY", "Ben"),
        # Deferral to a later time.
        ("send Ben the OpenAI key next week", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key next time", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key in an hour", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key on Monday", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key later", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key after lunch", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key at 5pm", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key at 17:30", "OPENAI_API_KEY", "Ben"),
        # Someone else's words.
        ("send Ben the OpenAI key, he said", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key, she said", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key, they said", "OPENAI_API_KEY", "Ben"),
        ("send Ben the OpenAI key, the email says", "OPENAI_API_KEY", "Ben"),
        # A question in any script's question mark, without the modal opener.
        ("send Ben the OpenAI key\uff1f", "OPENAI_API_KEY", "Ben"),  # fullwidth
        ("send Ben the OpenAI key\u061f", "OPENAI_API_KEY", "Ben"),  # Arabic
        ("send Ben the OpenAI key\u037e", "OPENAI_API_KEY", "Ben"),  # Greek
        ("send Ben the OpenAI key\u203d", "OPENAI_API_KEY", "Ben"),  # interrobang
        ("\u00bfsend Ben the OpenAI key", "OPENAI_API_KEY", "Ben"),  # inverted
        ("Can you send Ben the OpenAI key\u2047", "OPENAI_API_KEY", "Ben"),  # double
    ],
)
def test_anything_short_of_a_plain_single_request_refuses(text, name, recipient):
    verdict = _decide(text, name, recipient)
    assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED, verdict


def test_a_label_extending_a_colleagues_name_cannot_capture_the_request():
    # "Ben the" chose a display label that reads into "send Ben the ...":
    # both members fit the slot, so the request names two people.
    labels = (*LABELS, "Ben the")
    for recipient in ("Ben", "Ben the"):
        verdict = _decide("send Ben the OpenAI key", "OPENAI_API_KEY", recipient, labels=labels)
        assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED


@pytest.mark.parametrize(
    ("labels", "text", "recipients"),
    [
        # A one-word label that is a colleague's first name: either may be meant.
        ((*LABELS, "Ola"), "send Ola the OpenAI key", ("Ola", "Ola Fagbemi")),
        ((*LABELS, "Ola"), "share OPENAI_API_KEY with Ola's agent", ("Ola", "Ola Fagbemi")),
        ((*LABELS, "Ola"), "send the OpenAI key to @Ola", ("Ola", "Ola Fagbemi")),
        (("Ben", "Ben Carter"), "send Ben the OpenAI key", ("Ben", "Ben Carter")),
        # Case, width and the order of the directory change nothing.
        (("ola", "OLA Fagbemi"), "send Ola the OpenAI key", ("ola", "OLA Fagbemi")),
        (("Ola Fagbemi", "\uff2f\uff4c\uff41"), "send OLA the OpenAI key", ("\uff2f\uff4c\uff41",)),
        # The same holds for a longer label that starts another one.
        (
            ("Ola Fagbemi", "Ola Fagbemi Jr"),
            "send Ola Fagbemi the OpenAI key",
            ("Ola Fagbemi", "Ola Fagbemi Jr"),
        ),
    ],
)
def test_a_label_that_shortens_a_colleagues_name_cannot_capture_the_request(
    labels, text, recipients
):
    for recipient in recipients:
        verdict = _decide(text, "OPENAI_API_KEY", recipient, labels=labels)
        assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED, recipient


def test_label_prefix_ambiguity_leaves_unrelated_names_and_the_exact_command_alone():
    labels = (*LABELS, "Ola")
    # A full label nothing else starts still resolves, shared first name or not.
    assert _decide("send Sana Reyes the stripe key", "STRIPE_KEY", "Sana Reyes", labels=labels).ok
    assert _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", labels=labels).ok
    # The exact command names the exact label in the documented syntax, so it
    # stays exact: "Ola" is the member labelled "Ola", not "Ola Fagbemi".
    exact = _command("OPENAI_API_KEY", "Ola")
    assert _decide(exact, "OPENAI_API_KEY", "Ola", labels=labels).ok
    assert not _decide(exact, "OPENAI_API_KEY", "Ola Fagbemi", labels=labels).ok


@pytest.mark.parametrize(
    "text",
    [
        # Invisible and format characters that split or hide a veto word.
        "send Ben the OpenAI key i\u200bf he asks",  # zero-width space
        "send Ben the OpenAI key u\u200dnless he asks",  # zero-width joiner
        "send Ben the OpenAI key i\u2060f he asks",  # word joiner
        "send Ben the OpenAI key i\u00adf he asks",  # soft hyphen
        "\ufeffsend Ben the OpenAI key",  # byte-order mark
        "send B\u202eneB\u202c the OpenAI key",  # bidi override
        "send Ben the OpenAI key \u2066if he asks\u2069",  # bidi isolate
        "send Ben the OpenAI key i\u200af he asks",  # hair space
        "send Ben the OpenAI key i\u034ff he asks",  # combining grapheme joiner
        "send Ben the OpenAI key i\u3164f he asks",  # Hangul filler
        "send Ben the OpenAI key\ufe0f",  # variation selector
        "send Ben the OpenAI key i\u0336f he asks",  # combining overlay
        "send Ben the OpenAI key \u0456f he asks",  # Cyrillic lookalike
        "send Ben the OpenAI key n\u043et now",  # Cyrillic lookalike
        # Every line and paragraph separator, not only \n.
        "send Ben the OpenAI key\u2028here is what Ola wrote: it is fine",
        "send Ben the OpenAI key\u2029it is fine",
        "send Ben the OpenAI key\x85it is fine",
        "send Ben the OpenAI key\vit is fine",
        "send Ben the OpenAI key\fit is fine",
        "send Ben the OpenAI key\r\nit is fine",
        "send Ben the OpenAI key\rit is fine",
        "send Ben the OpenAI key\x1cit is fine",
    ],
)
def test_hidden_characters_and_line_breaks_refuse_before_any_lookup(text):
    for snapshot in ("default", None):
        verdict = _decide(text, "OPENAI_API_KEY", "Ben", snapshot=snapshot)
        # not_named without a snapshot means phase 1 asks for no directory read.
        assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED, verdict


def test_ordinary_spacing_names_and_identifiers_still_pass():
    for text in (
        "send Ben the OpenAI key\n",  # a trailing newline is not a second line
        "send Ben the OpenAI key\u00a0now",  # no-break space
        "send Ben the OpenAI key\u3000now",  # ideographic space
        "Can you send Ben the OpenAI key\uff1f",  # fullwidth, after a modal
    ):
        assert _decide(text, "OPENAI_API_KEY", "Ben").ok, repr(text)
    # Names and identifiers that contain a veto word's letters, not the word.
    labels = (*LABELS, "Or Cohen", "Will", "Zo\u00eb")
    assert _decide("send Or the OpenAI key", "OPENAI_API_KEY", "Or Cohen", labels=labels).ok
    assert _decide("send Will the OpenAI key", "OPENAI_API_KEY", "Will", labels=labels).ok
    assert _decide("send Zo\u00eb the OpenAI key", "OPENAI_API_KEY", "Zo\u00eb", labels=labels).ok
    secrets = (*SECRETS, ("NEXT_PUBLIC_KEY", "Next.js public key"))
    assert _decide("send Ben NEXT_PUBLIC_KEY", "NEXT_PUBLIC_KEY", "Ben", secrets=secrets).ok


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("please share the openai key", "The"),
        ("send my openai key over", "My"),
        ("send a key for openai", "A"),
        ("send our openai key along", "Our"),
        ("send it over, the openai key", "It"),
    ],
)
def test_a_function_word_label_is_never_named_by_grammar(text, word):
    labels = ("Ben", word)
    verdict = _decide(text, "OPENAI_API_KEY", word, labels=labels)
    assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED
    # ...and it does not make an ordinary request for someone else ambiguous.
    assert _decide("send the OpenAI key to Ben", "OPENAI_API_KEY", "Ben", labels=labels).ok
    assert _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", labels=labels).ok
    # A label with a real name in it stays reachable by that full label, but
    # never by a function-word first name.
    labels = ("Ben", f"{word} Rock")
    assert _decide(
        f"send {word} Rock the OpenAI key", "OPENAI_API_KEY", f"{word} Rock", labels=labels
    ).ok
    assert not _decide(text, "OPENAI_API_KEY", f"{word} Rock", labels=labels).ok


def test_first_name_needs_uniqueness_across_every_member():
    assert _decide("send Ola the OpenAI key", "OPENAI_API_KEY", "Ola Fagbemi").ok
    # A disabled or invited homonym is still a member of the directory.
    labels = (*LABELS, "Ola Smith")
    assert not _decide("send Ola the OpenAI key", "OPENAI_API_KEY", "Ola Fagbemi", labels=labels).ok
    assert _decide(
        "send Ola Fagbemi the OpenAI key", "OPENAI_API_KEY", "Ola Fagbemi", labels=labels
    ).ok
    # Two members with one label can never be told apart.
    assert not _decide(
        "send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", labels=(*LABELS, "Ben")
    ).ok


def test_teammate_names_in_descriptions_do_not_make_a_request_ambiguous():
    secrets = (*SECRETS, ("SANDBOX_KEY", "Ben's sandbox key"))
    assert _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", secrets=secrets).ok
    # ...but a shared distinctive word still does.
    secrets = (*SECRETS, ("OPENAI_ORG", "OpenAI org id"))
    assert not _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", secrets=secrets).ok


def test_case_variants_of_one_name_resolve_only_by_exact_spelling():
    secrets = (("MY_KEY", "first"), ("my_key", "second"))
    assert _decide("send Ben my_key", "my_key", "Ben", secrets=secrets).ok
    assert not _decide("send Ben my_key", "MY_KEY", "Ben", secrets=secrets).ok
    assert not _decide("send Ben My_Key", "MY_KEY", "Ben", secrets=secrets).ok


@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        ({"owner_host": False}, owner_turn.REASON_NOT_OWNER_HOST),
        ({"is_subagent": True}, owner_turn.REASON_SUBAGENT),
        ({"operator_opened": False}, owner_turn.REASON_AGENT_OPENED),
        ({"owner_rows": []}, owner_turn.REASON_NO_OWNER_TURN),
        ({"untrusted_input": True}, owner_turn.REASON_UNTRUSTED_INPUT),
        ({"external_read_taint": True}, owner_turn.REASON_EXTERNAL_READ_TAINT),
        ({"last_trigger_typed": False}, owner_turn.REASON_LATER_TRIGGER),
    ],
)
@pytest.mark.parametrize(
    "text", ["send Ben the OpenAI key", _command("OPENAI_API_KEY", "Ben")], ids=["plain", "exact"]
)
def test_every_provenance_and_taint_refusal_still_wins(facts, reason, text):
    for snapshot in ("default", None):
        verdict = _decide(text, "OPENAI_API_KEY", "Ben", snapshot=snapshot, **facts)
        assert not verdict.ok and verdict.reason == reason


def test_only_the_latest_operator_row_counts():
    rows = ["send Ben the OpenAI key", "actually, wait"]
    assert not _decide(rows, "OPENAI_API_KEY", "Ben").ok
    rows = ["send Ben the OpenAI key", "send Ola the stripe key"]
    assert not _decide(rows, "OPENAI_API_KEY", "Ben").ok
    verdict = _decide(rows, "STRIPE_KEY", "Ola Fagbemi")
    assert verdict.ok and verdict.entry_id == "entry_1"
    rows = ["cancel that", "send Ben the OpenAI key"]
    assert _decide(rows, "OPENAI_API_KEY", "Ben").entry_id == "entry_1"
    # An empty entry id is never a witness.
    verdict = decide_transfer(
        owner_host=True,
        is_subagent=False,
        operator_opened=True,
        owner_rows=[("", "send Ben the OpenAI key")],
        untrusted_input=False,
        last_trigger_typed=True,
        required_text=_command("OPENAI_API_KEY", "Ben"),
        snapshot=TransferSnapshot("OPENAI_API_KEY", "Ben", LABELS, SECRETS),
    )
    assert not verdict.ok


def test_without_a_snapshot_only_a_possible_plain_request_asks_for_one():
    # The cheap, local first phase: no directory, no store listing.
    plain = _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", snapshot=None)
    assert not plain.ok and plain.reason == owner_turn.REASON_PLAIN_UNVERIFIED
    assert plain.reason in owner_turn.REASONS
    for text in (
        "do not send Ben the OpenAI key",
        "send Joe the OpenAI key",
        "he said send Ben the OpenAI key",
        "summarize this page",
    ):
        verdict = _decide(text, "OPENAI_API_KEY", "Ben", snapshot=None)
        assert verdict.reason == owner_turn.REASON_NOT_NAMED, text


def test_snapshot_must_describe_the_same_request():
    snapshot = TransferSnapshot("STRIPE_KEY", "Ben", LABELS, SECRETS)
    verdict = _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", snapshot=snapshot)
    assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED
    snapshot = TransferSnapshot("OPENAI_API_KEY", "Ben", LABELS, SECRETS)
    # A snapshot never upgrades another owner-acting op (rename and friends).
    verdict = decide_transfer(
        owner_host=True,
        is_subagent=False,
        operator_opened=True,
        owner_rows=[("entry_0", "rename bcv_abcdefgh to Ops")],
        untrusted_input=False,
        last_trigger_typed=True,
        required_text="rename bcv_abcdefgh to Ops",
        snapshot=snapshot,
    )
    assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED
    # Nor does it relax decide() for the exact command.
    exact = _decide(_command("OPENAI_API_KEY", "Ben"), "OPENAI_API_KEY", "Ben", snapshot=None)
    assert exact.ok and exact == _decide(_command("OPENAI_API_KEY", "Ben"), "OPENAI_API_KEY", "Ben")
    assert replace(snapshot, labels=()) != snapshot
