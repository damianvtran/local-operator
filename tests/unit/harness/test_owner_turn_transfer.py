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


# Credentials and teammates whose own names contain a veto word. The veto scan
# must not read the operands it is checking (round-2 review, M2).
OPERAND_LABELS = (
    "Ben",
    "Ola Fagbemi",
    "Damian Tran",
    "Sana",
    "Sunday Adeyemi",
    "Friday Okon",
    "Jason Day",
    "Soon Park",
    "Dan Rather",
)
OPERAND_SECRETS = (
    *SECRETS,
    ("HOLD_TOKEN", "Release hold service token"),
    ("MONDAY_API_TOKEN", "monday.com API token for the project board"),
)


def _both_phases(text: str, name: str, recipient: str, **kw: Any) -> bool:
    """Phase 1 (no snapshot) must ask for one, and phase 2 must then pass."""
    first = _decide(text, name, recipient, snapshot=None, **kw)
    if first.reason != owner_turn.REASON_PLAIN_UNVERIFIED:
        return False
    return _decide(text, name, recipient, **kw).ok


def _passes_for_anyone(text: str, labels: tuple[str, ...], secrets: Any) -> list[tuple[str, str]]:
    """Every (credential, member) a model could pass that the witness accepts."""
    return [
        (name, label)
        for name, _ in secrets
        for label in labels
        if _decide(text, name, label, labels=labels, secrets=secrets).ok
    ]


@pytest.mark.parametrize(
    ("text", "name", "recipient"),
    [
        ("send HOLD_TOKEN to Sana", "HOLD_TOKEN", "Sana"),
        ("send Sana the HOLD_TOKEN", "HOLD_TOKEN", "Sana"),
        ("share the hold token with Sana", "HOLD_TOKEN", "Sana"),
        ("hand Sana the hold token", "HOLD_TOKEN", "Sana"),
        ("please send Sana the Hold-Token", "HOLD_TOKEN", "Sana"),
        ("send Sana the hold token, she's holding the release", "HOLD_TOKEN", "Sana"),
        ("send Ben the MONDAY_API_TOKEN", "MONDAY_API_TOKEN", "Ben"),
        ("send Ben the monday token", "MONDAY_API_TOKEN", "Ben"),
        ("share the Monday API token with Ben", "MONDAY_API_TOKEN", "Ben"),
        ("send Ben the monday api key", "MONDAY_API_TOKEN", "Ben"),
        ("send Sunday the OpenAI key", "OPENAI_API_KEY", "Sunday Adeyemi"),
        ("share OPENAI_API_KEY with Sunday's agent", "OPENAI_API_KEY", "Sunday Adeyemi"),
        ("send Friday the OpenAI key", "OPENAI_API_KEY", "Friday Okon"),
        ("send the OpenAI key to Friday Okon", "OPENAI_API_KEY", "Friday Okon"),
        ("send Jason Day the OpenAI key", "OPENAI_API_KEY", "Jason Day"),
        ("send Soon the OpenAI key", "OPENAI_API_KEY", "Soon Park"),
        ("send Dan Rather the OpenAI key", "OPENAI_API_KEY", "Dan Rather"),
        ("send Sunday the hold token", "HOLD_TOKEN", "Sunday Adeyemi"),
    ],
)
def test_operands_containing_a_veto_word_still_pass(text, name, recipient):
    assert _both_phases(text, name, recipient, labels=OPERAND_LABELS, secrets=OPERAND_SECRETS), text


@pytest.mark.parametrize(
    "text",
    [
        # The same veto words OUTSIDE the operands still refuse.
        "send Sana the hold token, hold on",
        "send Sana the hold token, wait",
        "hold on, send Sana the hold token",
        "send Sana the HOLD_TOKEN on hold",
        "send Sunday the OpenAI key on Sunday",
        "send Ben the monday token monday",
        "send Ben the MONDAY_API_TOKEN next monday",
        "send Friday the OpenAI key on Friday",
        "send Jason Day the OpenAI key in a day",
        "send Soon the OpenAI key soon",
        "send Dan Rather the OpenAI key, or rather Ben",
        "send Sunday, or rather Friday, the OpenAI key",
        # Only a primary slot masks the recipient: after a list separator the
        # word may as well be a deferral.
        "send the OpenAI key, Sunday",
        "send the OpenAI key and Sunday",
        # Corrections name the first person in the slot but mean the second
        # (round-2 review, MINOR 4).
        "send Ben the OpenAI key, sorry I meant Ola",
        "send Ben the OpenAI key, correction: Ola",
        "send Ben the OpenAI key, oops, Ola",
    ],
)
def test_veto_words_outside_the_operands_still_refuse_for_every_choice(text):
    assert _passes_for_anyone(text, OPERAND_LABELS, OPERAND_SECRETS) == []


def test_a_one_word_or_unkeyed_name_never_licenses_ignoring_a_hedge():
    # Only a run of the name's words that reads as naming a credential (an
    # identifier, or ending in / followed by a credential noun) is masked.
    secrets = (*SECRETS, ("WAIT", "wait list key"), ("HOLD_ON", "hold-on service"))
    for text in (
        "send Ben the OpenAI key, wait",
        "send Ben the key, wait",
        "send Ben the OpenAI key, hold on",
        "wait, send Ben the wait key",
        "send Ben the wait key wait",
    ):
        assert _passes_for_anyone(text, LABELS, secrets) == [], text
    assert _both_phases("send Ben the wait key", "WAIT", "Ben", secrets=secrets)
    assert _both_phases("send Ben HOLD_ON", "HOLD_ON", "Ben", secrets=secrets)


@pytest.mark.parametrize(
    "labels",
    [
        ("Ben", "Ola", "Ola-Fagbemi"),
        ("Ben", "Ola-Fagbemi", "Ola"),
        ("Ben", "Ola", "Ola'Fagbemi"),
        ("Ben", "Ola", "Ola\u2019Fagbemi"),
        ("Ben", "Ola", "Ola.Fagbemi"),
        ("Ben", "OLA", "ola-fagbemi"),
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        "send Ola the OpenAI key",
        "share OPENAI_API_KEY with Ola's agent",
        "send the OpenAI key to @Ola",
    ],
)
def test_a_label_joined_by_a_hyphen_or_apostrophe_is_a_prefix_too(labels, text):
    # Round-2 review, MINOR 5: the short label may mean either member.
    for recipient in labels[1:]:
        verdict = _decide(text, "OPENAI_API_KEY", recipient, labels=labels)
        assert not verdict.ok and verdict.reason == owner_turn.REASON_NOT_NAMED, recipient
    assert _decide("send Ben the OpenAI key", "OPENAI_API_KEY", "Ben", labels=labels).ok


def test_the_full_joined_label_still_names_only_its_member():
    labels = ("Ben", "Ola", "Ola-Fagbemi")
    text = "send Ola-Fagbemi the OpenAI key"
    assert _decide(text, "OPENAI_API_KEY", "Ola-Fagbemi", labels=labels).ok
    assert not _decide(text, "OPENAI_API_KEY", "Ola", labels=labels).ok
    # Unrelated longer names are not prefixes: "Olamide" does not start "Ola ".
    labels = ("Ben", "Ola", "Olamide")
    assert _decide("send Ola the OpenAI key", "OPENAI_API_KEY", "Ola", labels=labels).ok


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
