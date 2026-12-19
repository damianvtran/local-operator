"""Session incident classification and formatting."""

from __future__ import annotations

import re

import pytest

from local_operator.harness.message_types import (
    SESSION_INCIDENT_MESSAGE_TYPE,
    SESSION_MCP_RECOVERY_MESSAGE_TYPE,
    SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
    SESSION_MODEL_SWITCH_MESSAGE_TYPE,
)
from local_operator.incidents import (
    MCP_BREAKER_REASON_PREFIX,
    classify_incident,
    format_incident_message,
    format_mcp_recovery_message,
    format_mcp_unavailable_message,
    format_model_switch_message,
    render_involuntary_attribution,
)
from local_operator.providers.failover import ProviderError


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("429 Too Many Requests", "rate-limit"),
        ("RATE LIMIT exceeded for claude-opus-5", "rate-limit"),
        ("usage limit reached on this account", "rate-limit"),
        ("401 Unauthorized: invalid api key", "auth"),
        ("403 permission denied for this model", "auth"),
        ("authentication failed (HTTP 403): Forbidden", "auth"),
        ("authentication failed (HTTP 401): see billing notice", "auth"),
        (
            "authentication failed (HTTP 401): Access to resource "
            "promo_verification_required denied",
            "auth",
        ),
        (
            "authentication failed (HTTP 403): Access to resource "
            "promo_verification_required denied",
            "auth",
        ),
        (
            'HTTP 403: {"error":{"code":"permission_denied","message":"Access to resource '
            'promo_verification_required denied"}}',
            "auth",
        ),
        (
            '401 Unauthorized: {"error":{"code":"promo_verification_required",'
            '"message":"bad key"}}',
            "auth",
        ),
        (
            "failed on openai/gpt-5: promo_verification_required (HTTP 403): account policy",
            "auth",
        ),
        ("refresh token expired", "auth"),
        ("402 payment required", "billing"),
        (
            "promo_verification_required (HTTP 403): Your API key is valid. Free promotional "
            "credits on this account are paused pending verification.",
            "billing",
        ),
        (
            "promo_funded_account_required (HTTP 403): This feature requires a funded account. "
            "Add credits at https://console.radienthq.com/dashboard/billing to use it.",
            "billing",
        ),
        (
            "promo_verification_required: account policy "
            "(https://console.radienthq.com/dashboard/billing)",
            "billing",
        ),
        (
            "failed on radient/auto: promo_verification_required (HTTP 403): account policy",
            "billing",
        ),
        (
            "promo_request_cost_limit (HTTP 400): Estimated request cost exceeds promo limit.",
            "billing",
        ),
        (
            "promo_request_unsupported (HTTP 400): Feature unsupported on promo credits.",
            "billing",
        ),
        (
            'HTTP 403: {"error":{"code":"promo_verification_required","message":"paused"}}',
            "billing",
        ),
        (
            'HTTP 403: {"error":{"code":"promo_funded_account_required","message":"funded"}}',
            "billing",
        ),
        ("promo_request_cost_limit: exceeds limit", "billing"),
        ("promo_request_unsupported: unsupported feature", "billing"),
        (
            "rate limit or quota exceeded (HTTP 429, retry in 1h): daily promo cap",
            "rate-limit",
        ),
        ("rate limit or quota exceeded: account policy", "rate-limit"),
        ("promo_spend_limit_reached: daily promo spend cap", "rate-limit"),
        ("promo_concurrency_limit: too many concurrent requests", "rate-limit"),
        ("503 service unavailable", "provider"),
        ("bad gateway from upstream", "provider"),
        ("read timeout while streaming", "network"),
        ("connection reset by peer", "network"),
        ("SSL certificate verify failed", "network"),
        # The 2026-09-15 incident's exact text: anyio's aggregate carried up
        # through the harness's own transport wrapper.
        ("transient provider error: ConnectError: All connection attempts failed", "network"),
        ("maximum context length is 200000 tokens", "context-length"),
        ("the request was too large", "context-length"),
        # The MCP-unavailability text is deliberately ABSENT from this table:
        # nothing about it is a classified failure any more, and the rule that
        # used to claim it is deleted (see
        # ``test_an_mcp_mention_no_longer_earns_an_incident_category``).
        # The DeepSeek thinking-mode validator's refusal, in the rendered form
        # the operator's own incidents carry (and as an aggregator relays it,
        # which is why it is named before the generic ``provider`` rule).
        (
            "invalid request (HTTP 400): The `reasoning_content` in the thinking "
            "mode must be passed back to the API.",
            "reasoning-echo",
        ),
        (
            "invalid request (HTTP 400): upstream error: The `reasoning_content` in "
            "the thinking mode must be passed back to the API.",
            "reasoning-echo",
        ),
        # The three texts the ORed rule misclassified as this category (review
        # round 1, MAJOR 1). Each names the field and none is the refusal, so
        # each must keep the category its OWN fault earns: a throttle is a
        # throttle, a relayed 502 is the provider, and the legacy rows' reject of
        # an input ``reasoning_content`` is the error the capability exists to
        # avoid -- reporting it as our recovery having failed inverted it.
        (
            '429 Too Many Requests: {"error":{"message":"rate limited",'
            ' "metadata":{"requested":{"reasoning_content":null}}}}',
            "rate-limit",
        ),
        (
            "502 Bad Gateway from upstream: the relay could not resolve "
            "reasoning_content for this turn",
            "provider",
        ),
        (
            "invalid request (HTTP 400): unsupported field 'reasoning_content' for "
            "model deepseek-reasoner",
            "unknown",
        ),
        ("something completely novel happened", "unknown"),
    ],
)
def test_classification(raw: str, expected: str) -> None:
    assert classify_incident(raw).category == expected


def test_render_carries_category_source_hint_and_raw():
    text = format_incident_message("429 quota exceeded", "anthropic", "claude-opus-5")
    assert text.startswith("[session incident (anthropic/claude-opus-5)] rate-limit:")
    assert "429 quota exceeded" in text
    assert "suggested action:" in text
    assert "previous turn ended" in text


#: The operator's own screenshot, verbatim: an OpenAI content filter whose body
#: names OpenAI's Daybreak programme and ``platform.openai.com`` while the
#: incident's source read ``anthropic/claude-opus-5-5`` — a provider the turn had
#: already failed over FROM. The reader was being sent to debug the model that
#: did nothing wrong and was never even reached.
OPERATOR_REFUSAL = (
    "transient provider error: cyber_policy: This content was flagged for possible "
    "cybersecurity risk. If this seems wrong, try rephrasing your request. If you're "
    "doing authorized security work that requires more cyber permissive safeguards, "
    "apply for Daybreak access via "
    "https://platform.openai.com/settings/organization/status-and-access before retrying."
)


def test_an_incident_names_the_model_that_produced_the_error():
    """The failure is attributed to the TARGET, never to the selection.

    A user who reads ``anthropic/claude-opus-5-5`` here goes and debugs Anthropic.
    """
    text = format_incident_message(OPERATOR_REFUSAL, "openai", "gpt-5", "anthropic/claude-opus-5-5")
    head = text.splitlines()[0]
    assert head.startswith("[session incident (openai/gpt-5)] content-filter:")
    assert "anthropic" not in head, head
    # …and the failure CLASS survives the relabelling: ``cyber_policy`` is what
    # tells a reader that a retry on the same model fails identically, while a
    # retry on another model may not.
    assert "cyber_policy" in text
    assert "suggested action:" in text


def test_an_incident_states_the_failover_path_when_there_was_one():
    text = format_incident_message(OPERATOR_REFUSAL, "openai", "gpt-5", "anthropic/claude-opus-5-5")
    assert "failed on openai/gpt-5 after failing over from anthropic/claude-opus-5-5" in text


def test_an_incident_on_the_selected_model_says_nothing_about_failover():
    """No hop, no sentence: the head already names the model that answered."""
    text = format_incident_message(OPERATOR_REFUSAL, "openai", "gpt-5", "openai/gpt-5")
    assert "failed over" not in text
    assert format_incident_message(OPERATOR_REFUSAL, "openai", "gpt-5").count("failed on") == 0


def test_the_reasoning_echo_refusal_names_a_next_step():
    """A refusal the harness could not clear must not read as a generic 400.

    It is the one provider refusal whose recovery the harness attempted itself,
    so a user seeing it needs to know the attempt happened and that re-sending
    the same request unchanged is not the move.
    """
    incident = classify_incident(
        "invalid request (HTTP 400): The `reasoning_content` in the thinking "
        "mode must be passed back to the API."
    )
    assert incident.category == "reasoning-echo"
    assert "switching model" in incident.hint


def test_the_reasoning_echo_hint_does_not_claim_a_retry_that_may_not_have_run():
    """The hint is one static string; whether a retry happened is per-model.

    On a model with no thinking-off rung -- which includes the live aggregator
    routes to these weights -- the loop never re-asks, so a hint saying a retry
    "did not clear" this describes a call that was never made (QA round 1, Q2).
    The wording has to be true of both cases, since the category is the same in
    both and nothing on the incident says which one it was.
    """
    hint = classify_incident(
        "invalid request (HTTP 400): The `reasoning_content` in the thinking "
        "mode must be passed back to the API."
    ).hint
    assert "did not clear" not in hint
    assert "no such rung" in hint


@pytest.mark.parametrize(
    "raw",
    [
        # The REAL rendered form: enumerated from ``ProviderError.__str__`` rather
        # than typed, so the test cannot drift from the string users actually see.
        str(ProviderError(402, "insufficient credits")),
        str(ProviderError(402, "Insufficient credits", retryable=False)),
        # The pre-fix rendering, which a transcript written by an older runtime (or
        # a follower attached to an older owner) still carries. It must classify
        # billing too: its "quota" wording is what used to win the rate-limit rule.
        "rate limit or quota exceeded (HTTP 402): insufficient credits",
        # Provider-side wording with no harness label at all (a relayed body):
        # the LATE billing rule still claims both spellings through its `credit`
        # marker, now that the early rule no longer keys on wording (R1-1).
        "insufficient credits",
        "out of credits",
    ],
)
def test_an_http_402_out_of_credits_refusal_is_billing_never_rate_limit(raw: str) -> None:
    """Fix at the source: the rate-limit rule's bare ``quota`` marker used to claim it.

    The desktop keys its "top up" affordance off ``category == "billing"``, so a
    402 filed as ``rate-limit`` sent a user with a spent balance to wait it out.
    """
    incident = classify_incident(raw, "radient", "auto")
    assert incident.category == "billing", raw
    assert incident.render().startswith("[session incident (radient/auto)] billing:")


def test_a_429_rate_limit_and_a_bare_402_digit_run_stay_rate_limit() -> None:
    """The new billing rule is keyed on the status TOKEN, not any "402" substring."""
    assert (
        classify_incident(
            str(
                ProviderError(
                    429, "Limit: 200000 tokens/min.", retryable=True, retry_after_ms=41600
                )
            )
        ).category
        == "rate-limit"
    )
    # ``used 402000 tokens`` is a token count, and it mentions a quota.
    assert classify_incident("quota: used 402000 tokens this window").category == "rate-limit"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Agent review round 1, R1-1's repros: the words describe a balance, but
        # the STATUS owns the failure — a rejected bearer and a throttle.
        ("authentication failed (HTTP 401): insufficient credits to refresh", "auth"),
        ("rate limit or quota exceeded (HTTP 429): out of credits? retry in 5s", "rate-limit"),
        (
            "rate limit or quota exceeded (HTTP 429): insufficient credits for this tier, "
            "slow down",
            "rate-limit",
        ),
    ],
)
def test_billing_wording_never_outranks_the_status_that_owns_the_failure(
    raw: str, expected: str
) -> None:
    """The early 402 rule keys on the status token; wording stays downstream."""
    assert classify_incident(raw).category == expected


def test_unknown_has_no_invented_hint():
    incident = classify_incident("a novel failure mode")
    assert incident.category == "unknown"
    assert incident.hint == ""


@pytest.mark.parametrize(
    "raw",
    [
        # The incident, verbatim. This classified ``provider`` because the
        # harness's own transport wrapper prefixes every wrapped failure with
        # the kind label "transient provider error", and "provider error" was
        # a token in the ``provider`` rule — which is ordered AHEAD of
        # ``network``. A pre-connect failure therefore never reached the rule
        # written for it, and the card told the operator the provider was
        # failing server-side while the machine could not open a socket at all.
        "transient provider error: ConnectError: All connection attempts failed",
        "transient provider error: ConnectError: [Errno 49] can't assign requested address",
        "transient provider error: ConnectError: [Errno 61] Connection refused",
    ],
)
def test_a_pre_connect_connect_failure_is_a_network_incident(raw: str) -> None:
    incident = classify_incident(raw, "deepseek", "deepseek-flash")
    assert incident.category == "network"
    assert incident.render().startswith("[session incident (deepseek/deepseek-flash)] network:")
    # The advice has to name the MACHINE: switching provider cannot help a box
    # that cannot reach the network, and telling the operator to do so is what
    # made them read a working cascade as a broken one.
    assert "machine" in incident.hint
    assert "switching provider" in incident.hint


@pytest.mark.parametrize(
    "raw",
    [
        "transient provider error (HTTP 503): upstream reset",
        "transient provider error (HTTP 502): upstream unavailable",
        # A provider narrating its OWN upstream trouble keeps ``provider``: it
        # is the provider's words, not ours, and it is the provider that is
        # unwell — see the KNOWN IMPRECISION note on the failover classifier,
        # which leans the same way for the backoff it chooses.
        "transient provider error: upstream: network is unreachable at edge",
    ],
)
def test_a_genuine_provider_side_failure_stays_a_provider_incident(raw: str) -> None:
    """The other direction. Removing the harness-authored token must not cost
    the 5xx/upstream cases their category — their evidence is the provider's
    own status and wording, which is what the rule now matches on alone."""
    incident = classify_incident(raw, "deepseek", "deepseek-flash")
    assert incident.category == "provider"
    assert "provider" in incident.hint


@pytest.mark.parametrize("status", [501, 505, 506, 507, 508, 510, 520, 529, 597])
def test_a_5xx_outside_the_enumerated_four_keeps_its_category_and_its_hint(status: int) -> None:
    """Agent review R1-1: the deleted label was these strings' ONLY matcher.

    Enumerating four statuses (500/502/503/504) left 501, 505-510, Cloudflare's
    52x and nginx's 597 falling through to ``unknown``, whose
    ``Incident.render`` omits the ``suggested action:`` line entirely — the
    model was told strictly less than before the change. The statused token
    ``http 5`` is what covers them now, and the harness's own rendering makes it
    unambiguous (``ProviderError.__str__`` writes ``(HTTP <status>)``).
    """
    incident = classify_incident(f"transient provider error (HTTP {status}): something went wrong")
    assert incident.category == "provider"
    assert incident.hint, "the suggested action must not disappear"
    assert "suggested action:" in incident.render()


@pytest.mark.parametrize(
    "name",
    ["ReadError", "WriteError", "CloseError", "ProtocolError", "RemoteProtocolError"],
)
def test_a_statusless_transport_class_keeps_its_category_and_its_hint(name: str) -> None:
    """The same hole, for the class names ``wrap_transport_error`` writes.

    These are routinely raised with an EMPTY detail — ``httpx.ReadError('')`` is
    what a TCP RST mid-body surfaces as — so with no status and no message there
    is no other token to match, and the message is exactly
    ``"transient provider error: <ClassName>"``.
    """
    incident = classify_incident(f"transient provider error: {name}")
    assert incident.category == "network"
    assert incident.hint, "the suggested action must not disappear"


def test_the_network_hint_speaks_for_both_halves_of_its_category() -> None:
    """Agent review R1-2: the category holds two opposite situations.

    A refused or reset connection means the far end DID answer, and the failover
    layer deliberately keeps rotating on it; a pre-connect failure means this
    machine could not reach anyone. Both land on ``network``, so the hint has to
    carry both branches — the previous wording told the refusal reader to
    distrust their own machine instead of switching target.
    """
    refused = classify_incident(
        "transient provider error: ConnectError: [Errno 61] Connection refused"
    )
    offline = classify_incident(
        "transient provider error: ConnectError: All connection attempts failed"
    )
    assert refused.category == offline.category == "network"
    assert "refused or reset" in refused.hint  # the far end answered
    assert "this machine" in offline.hint  # the far end was never reached
    assert "switching provider" in offline.hint


def test_message_type_constant_is_stable():
    # Persisted into transcripts; renaming it would orphan old sessions' replay.
    assert SESSION_INCIDENT_MESSAGE_TYPE == "session_incident"


def test_model_switch_deliberate_names_old_and_new_and_persists():
    text = format_model_switch_message(
        "anthropic/claude-opus-4-8",
        "zai/glm-5.3",
        reason="model switched",
    )
    assert text.startswith("[model switch] You are now running as anthropic/claude-opus-4-8")
    assert "was zai/glm-5.3" in text
    assert "applies from now on" in text
    # A deliberate switch is not transient, so it must not carry the fallback caveat.
    assert "You stay on this fallback" not in text


def test_model_switch_transient_fallback_is_marked_temporary():
    text = format_model_switch_message(
        "kimi/k3",
        "anthropic/claude-opus-4-8",
        reason="anthropic 429 — falling back",
        transient=True,
    )
    assert "You are now running as kimi/k3" in text
    # The pin is sticky across requests and reload and can end mid-turn, so the
    # record must not promise a per-request detour (design D2).
    assert "for the current request" not in text
    assert "You stay on this fallback until a later [model switch] record says you are back" in text
    assert "the Model: line in your environment always names the model serving now" in text
    assert "Reason: anthropic 429 — falling back" in text
    assert "applies from now on" not in text


def test_model_switch_without_previous_label_reads_cleanly():
    # The return-to-primary edge passes no previous label.
    text = format_model_switch_message("anthropic/claude-opus-4-8")
    assert text.startswith("[model switch] You are now running as anthropic/claude-opus-4-8.")
    assert "(was" not in text


def test_model_switch_message_type_constant_is_stable():
    # Persisted into transcripts; renaming it would orphan replay of old sessions.
    assert SESSION_MODEL_SWITCH_MESSAGE_TYPE == "session_model_switch"


@pytest.mark.parametrize(
    "raw",
    [
        "This model's maximum context length is 16385 tokens",
        "prompt is too long: 250000 tokens > 200000 maximum",
        "The input token count (1200000) exceeds the maximum number of tokens allowed",
        "The request exceeds the model's maximum context window",
        "Too many tokens in prompt",
        "too many tokens: input is larger than the model's context length",
        "request too large for model",
        "Input is too long for requested model",
    ],
)
def test_every_vendor_overflow_wording_is_recognised(raw: str) -> None:
    """The overflow rule has to cover how vendors ACTUALLY phrase it.

    An audit against real vendor output found the list recognising 6 of 10
    wordings: google/vertex counts input tokens, mistral and bedrock phrase it
    differently again. The gap mattered beyond this classifier, because
    `providers.clients` shares the list to decide that a relayed overflow is
    deterministic and must not be retried as upstream weather.
    """
    assert classify_incident(raw).category == "context-length"


@pytest.mark.parametrize(
    "raw",
    [
        # Verbatim AWS Bedrock ThrottlingException wording.
        "ThrottlingException: Too many tokens, please wait before trying again.",
        # A TPM limit that quotes a token count in passing.
        "Rate limit reached for gpt-4: Limit 90000 token count per min",
        "Number of request tokens has exceeded your per-minute rate limit",
    ],
)
def test_a_throttle_that_mentions_tokens_is_not_an_overflow(raw: str) -> None:
    """Rate limits must not be read as context overflows.

    context-length is the FIRST rule, so it outranks rate-limit: a bare "too
    many tokens" or "token count" marker captures these and tells the user to
    /compact a request whose only problem is that it arrived too soon. The
    markers are therefore qualified to name the INPUT, which a throttle never
    does.
    """
    assert classify_incident(raw).category != "context-length"


def test_recovery_text_names_server_count_and_supersedes() -> None:
    """The recovery must name the server, the count, and CANCEL the warning.

    All three are load-bearing. The server name is what ties it to the specific
    warning it supersedes. The count is concrete evidence the connection is
    real (and is the REGISTERED count, so it agrees with what the model can
    actually call). The supersede clause is the reason the message exists: the
    model is simultaneously holding a ``session_mcp_unavailable`` row that says
    "Its tools are not callable until the user restores it, and the agent should
    not retry them in a loop.", and a bare "reconnected" leaves both claims live
    for it to choose between.
    """
    text = format_mcp_recovery_message("minerva-qa", 41)
    assert "minerva-qa" in text
    assert "41 tools are available again" in text
    assert "supersedes the earlier warning about this server" in text
    assert text.startswith("[mcp recovery]")
    # Tag is server-scoped, not session-scoped: [session warning] and [session
    # incident] already own the session register, and the subject here is one
    # server.
    assert "[session recovery]" not in text


def test_recovery_text_agrees_in_number() -> None:
    """Singular and plural, because the model reads this text.

    The zero case is a different sentence entirely and is pinned separately
    below; all this asserts here is that it never claims a count.
    """
    assert "1 tool is available again" in format_mcp_recovery_message("files", 1)
    assert "2 tools are available again" in format_mcp_recovery_message("files", 2)
    assert "0 tool" not in format_mcp_recovery_message("files", 0)


def test_recovery_text_promises_no_tools_when_none_are_enabled() -> None:
    """Zero registered tools must not be told to "call them normally".

    A server can be connected with every tool filtered out by
    ``disabledTools``, so this is a reachable state and not a degenerate one.
    The earlier count-free phrasing avoided "0 tools" but still said the tools
    "are available again" and "are usable now" — false against an empty
    inventory, and false in the expensive direction: the model spends a turn
    looking for tools that do not exist (review round 1, R2).

    What must survive is the SUPERSEDE clause. The model is still holding a
    warning saying this server is unreachable, and that part is genuinely no
    longer true, so the notice must still cancel it.
    """
    zero = format_mcp_recovery_message("files", 0)
    assert "is connected again" in zero
    assert "no enabled tools" in zero
    assert "supersedes the earlier warning about this server" in zero
    # The three over-claims the old zero branch made, none of which are true
    # with an empty inventory.
    assert "available again" not in zero
    assert "usable now" not in zero
    assert "call them normally" not in zero


def test_recovery_is_not_an_incident_type() -> None:
    """The distinct type is what keeps the classifier off this message.

    ``journal_incident`` classifies its input, and an MCP mention is exactly
    what the deleted ``mcp`` rule used to claim — a rule matching the bare
    substring "mcp", which gave this text a failure category plus "This is why
    the previous turn ended" while announcing that nothing had failed. Both
    halves are asserted: the type is separate, and the classifier no longer
    arms that trap for either half of the pair.
    """
    assert SESSION_MCP_RECOVERY_MESSAGE_TYPE != SESSION_INCIDENT_MESSAGE_TYPE
    assert SESSION_MCP_RECOVERY_MESSAGE_TYPE != SESSION_MODEL_SWITCH_MESSAGE_TYPE
    assert SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE != SESSION_INCIDENT_MESSAGE_TYPE
    contradiction = classify_incident(format_mcp_recovery_message("files", 3))
    assert contradiction.category == "unknown"


# ---------------------------------------------------------------------------
# The stop attribution: one act, one vocabulary, read back intact
# ---------------------------------------------------------------------------


def test_a_deliberate_stops_attribution_speaks_the_receipts_language() -> None:
    """Design round 1, D2/D3: the durable sentence must not spell a signal.

    The operator reads the stop RECEIPT at the keypress — ``killed "X"`` for the
    terminal rung, ``stopped "X" (sigterm)`` for the one before it — and the
    durable row lands in the list beside that receipt, so ``SIGKILL`` there split
    one act into two vocabularies on two surfaces a reader compares directly.
    The rung is named in the receipt's nouns, and an unrecognised rung renders
    as the neutral word rather than echoing the writer's token.
    """
    from local_operator.incidents import STOP_RUNG_LABELS, render_stop_attribution

    assert STOP_RUNG_LABELS == {
        "socket": "stopped on request",
        "sigterm": "stopped with a signal",
        "sigkill": "killed",
    }
    assert render_stop_attribution(rung="sigkill", command="lop stop") == (" (killed by lop stop)")
    assert render_stop_attribution(rung="socket", command="/stop") == (
        " (stopped on request by /stop)"
    )
    # A rung this build does not know: the operator's word, never the token.
    assert render_stop_attribution(rung="future-rung", command="lop stop") == (
        " (stopped by lop stop)"
    )
    for token in ("SIGKILL", "SIGTERM"):
        assert token not in render_stop_attribution(rung="sigkill", command="lop stop")


def test_the_killers_pid_is_labelled_because_the_neighbouring_one_is_not() -> None:
    """D2: one token, two opposite referents, one list.

    An error row's parenthetical names the runtime that DIED
    (``attention._record_detail``: build, pid, started-at); a deliberate row's
    names the process that killed it. Unlabelled, a reader comparing the two
    concludes the same relationship about both.
    """
    from local_operator.incidents import render_stop_attribution

    assert (
        render_stop_attribution(rung="sigkill", killer_pid=40609) == " (killed by killer pid 40609)"
    )
    assert render_stop_attribution(rung="sigkill", command="/stop", killer_pid=40609) == (
        " (killed by /stop, killer pid 40609)"
    )


def test_the_row_phrase_reads_back_out_of_the_durable_sentence() -> None:
    """The INVERSE, pinned as a round trip: three surfaces have only the sentence.

    ``rows.completion_notice`` and the sidebar entry are handed the stored reason
    and nothing else, so ``stop_rung_phrase`` recovers the attribution from the
    sentence and must spend it exactly when the ladder ESCALATED — a rung-1
    request is what the word ``Interrupted`` already means, and appending its own
    sentence would read ``Interrupted — the session was stopped by the user``.
    """
    from local_operator.incidents import (
        DELIBERATE_CUT_OFF_CAUSE,
        render_cut_off_reason,
        render_stop_attribution,
        stop_rung_phrase,
    )

    def reason(rung: str, *, command: str = "lop stop", pid: object = 4242) -> str:
        return render_cut_off_reason(
            DELIBERATE_CUT_OFF_CAUSE,
            detail=render_stop_attribution(rung=rung, command=command, killer_pid=pid),
        )

    assert stop_rung_phrase(reason("sigkill", command="/stop --all")) == "killed by /stop --all"
    assert stop_rung_phrase(reason("sigterm")) == "stopped with a signal by lop stop"
    # Rung 1 is the plain request, and an unrecognised rung has nothing the row
    # does not already say.
    assert stop_rung_phrase(reason("socket")) == ""
    assert stop_rung_phrase(reason("future-rung")) == ""
    # Not our sentence at all: a provider's prose, a pre-attribution reason, or
    # an involuntary cause must all leave the surface printing what it did.
    assert stop_rung_phrase("") == ""
    assert stop_rung_phrase("the session was stopped by the user") == ""
    assert stop_rung_phrase(render_cut_off_reason("runtime-killed")) == ""
    assert stop_rung_phrase("429 Too Many Requests") == ""


def test_the_list_column_explains_a_plain_request_the_row_word_covers() -> None:
    """``outcome_summary`` for a surface with no deliberate word of its own.

    ``lop sessions`` prints state, not ``Interrupted``, so its WHY column has to
    say something for a stop on the plain request rung — and for a death nobody
    asked for it is the reason's own first clause, with the build/pid
    parenthetical left to the ``--json`` row.
    """
    from local_operator.incidents import (
        DELIBERATE_CUT_OFF_CAUSE,
        outcome_summary,
        render_cut_off_reason,
        render_stop_attribution,
    )

    socket_stop = render_cut_off_reason(
        DELIBERATE_CUT_OFF_CAUSE,
        detail=render_stop_attribution(rung="socket", command="/stop", killer_pid=7),
    )
    assert outcome_summary(socket_stop) == "the session was stopped by the user"
    escalated = render_cut_off_reason(
        DELIBERATE_CUT_OFF_CAUSE,
        detail=render_stop_attribution(rung="sigkill", command="/stop --all", killer_pid=7),
    )
    assert outcome_summary(escalated) == "killed by /stop --all"
    killed = render_cut_off_reason("runtime-killed", detail=" (0.54.39@dec7933, pid 1)")
    assert outcome_summary(killed) == (
        "the runtime disappeared without exiting cleanly while this turn was running, "
        "and no stop was asked for"
    )


def test_runtime_killed_says_no_stop_was_asked_for() -> None:
    """D4: the post-marker meaning of the token, in the sentence itself.

    The row above a deliberate stop reads ``Interrupted``, so "asked for" versus
    "never asked" is decided by this copy — and after this change that is
    decidable from the artifacts rather than guessed at.

    The clause says "asked for" rather than "nothing recorded a stop" because an
    INVOLUNTARY marker now records an act that is not a stop (a prune, an in-place
    install), so the old wording contradicted the attribution its own reason
    carries. The discriminator it was written for is unchanged.
    """
    from local_operator.incidents import cause_from_reason, render_cut_off_reason

    sentence = render_cut_off_reason("runtime-killed", detail=" (build, pid 1)")
    assert "no stop was asked for" in sentence
    # The inverse still recovers the token from the longer sentence.
    assert cause_from_reason(sentence) == "runtime-killed"


def test_a_reclaimed_death_names_the_mechanism_the_actor_and_the_pid() -> None:
    """The 2026-09-28 wave, as a sentence: a sweep's signal narrates itself.

    Before this label existed, every victim of a reclaim sweep read
    "unattributed" — the reason line could not name the act or its actor. This
    is the exact string a reader now gets, rendered through the same function
    the surfaces use, with the constants the sweep actually writes (imported
    from the module rather than respelled, so a rename cannot drift them apart).
    """
    from local_operator.session.runtime.reclaim import (
        RECLAIM_ATTEST_ACTOR,
        RECLAIM_MECHANISM,
    )

    rendered = render_involuntary_attribution(
        mechanism=RECLAIM_MECHANISM,
        actor=RECLAIM_ATTEST_ACTOR,
        killer_pid=4242,
    )
    assert rendered == (
        " (it was reclaimed as an unreachable runtime by runtime residency"
        " sweep, killer pid 4242)"
    )


def test_a_detail_is_separated_from_the_sentence_it_rides_with() -> None:
    """The separator is the RENDERER's, because the callers disagree about it.

    ``render_cut_off_reason``'s output is what every surface prints (the live
    notice, the sidebar tooltip, the phone frame, the next turn's incident
    card) and what the durable outcome stores, so a detail glued to the
    sentence is a defect in all of them at once. Two callers hand over a string
    that already opens with a space and a bracket; ``process._drain_detail``
    hands over a phrase and its own pair (``the runtime declined to hand over 3x
    (0.56.2 → 0.56.6)``) with neither, and rendering that by concatenation
    produced ``…would run a newer builddeclined 3x (0.56.2 → 0.56.6)`` on every
    retirement of a stale runtime (measured on the reporting host, 2026-09-17).

    ONE PARENTHETICAL, NEVER NESTED (design round 1, D1; QA round 1, Q2): a
    bare detail joins the sentence with the em dash this vocabulary already uses
    to append a clause, NOT with a second pair of brackets around a phrase that
    carries its own. The rule is ``journal.row_detail``'s own, stated there
    because a first draft nested them and read ``(SIGTERM received), (turn 4 in
    flight …)``; the assertion that catches a regression is structural rather
    than a golden string — exactly ONE bracket in the rendered sentence, since
    the detail supplies the only one.
    """
    from local_operator.incidents import render_cut_off_reason

    sentence = "the runtime retired so the next engage would run a newer build"
    detail = "the runtime declined to hand over 3x (0.56.2 → 0.56.6)"
    bare = render_cut_off_reason("runtime-retired", detail=detail)
    wrapped = render_cut_off_reason("runtime-retired", detail=" (0.56.2 → 0.56.6)")
    assert bare == f"{sentence} — {detail}"
    assert bare.count("(") == 1 and bare.count(")") == 1
    assert "))" not in bare, "the detail's own pair must not be nested in a second"
    assert "builddeclined" not in bare
    # ONE pair of brackets, not two: the detail was already a parenthetical.
    assert wrapped == f"{sentence} (0.56.2 → 0.56.6)"
    assert render_cut_off_reason("runtime-retired") == sentence
    assert render_cut_off_reason("runtime-retired", detail="   ") == sentence


#: The head is FROZEN as a literal: the desktop renderer strips a leading
#: ``^\[[^\]]{1,32}\]\s*`` from a harness row, so this bracket has to stay a
#: single tag of at most 32 characters and keep its one trailing space. Two
#: independent PRs write this wire value (harness and renderer), and a
#: comparison against the constant would pass whatever the constant became.
_MCP_UNAVAILABLE_HEAD = "[session warning] "


def test_mcp_unavailable_warning_reads_as_a_capability_not_a_failure() -> None:
    """The row the operator complained about, asserted line by line.

    Measured live on 2026-09-20 in the operator's own session: an expired grant
    for ``minerva-qa`` produced ``[session incident (deepseek/deepseek-flash)]
    mcp: …`` followed by ``suggested action:`` and then "This is why the
    previous turn ended." — on an event that ended no turn and failed nothing.
    The assertions below are what was wrong and what design review round 1
    changed: the head, the incident scaffolding, the false claim about the turn,
    the promised self-heal (D2) and the label-less imperative (D5).

    The reason is passed in the shape the manager now sends it — the remedy
    ALONE — because a redundant ``MCP authorization failed;`` in front of it is
    what pushed the command off the front of the line (D3).
    """
    text = format_mcp_unavailable_message("minerva-qa", "/mcp reauth minerva-qa — sign-in expired")
    lines = text.split("\n")
    assert text.startswith(_MCP_UNAVAILABLE_HEAD), text
    assert lines[0] == (
        "[session warning] MCP server 'minerva-qa' is unavailable: its tools are gone for now."
    )
    assert lines[1] == "Reason: /mcp reauth minerva-qa — sign-in expired"
    # The last line is read by the model AND painted for the operator, so it is
    # a statement about the agent rather than an order to whoever is reading,
    # it names the manual recovery, and it keeps the no-hammering rule (D5).
    assert lines[2] == (
        "Its tools are not callable until the user restores it, and the agent "
        "should not retry them in a loop."
    )
    assert len(lines) == 3
    # Nothing may claim a turn ended, and no incident scaffolding may appear —
    # the whole reason this has its own formatter instead of classify_incident.
    # The reason line is the MANAGER's own wording, so the forbidden list names
    # the incident scaffolding and the turn claim, never the bare word "failed".
    for forbidden in (
        "session incident",
        "suggested action:",
        "previous turn ended",
        "the previous turn",
    ):
        assert forbidden not in text, f"{forbidden!r} leaked into the warning: {text!r}"
    assert not text.endswith("\n")


def test_the_warning_promises_no_self_heal() -> None:
    """D2: "until it reconnects" asserted a future that never arrives.

    An expired grant is refused by design (auto-reconnect is non-interactive, so
    only ``/mcp reauth`` restores it), so its row's last line puts the recovery
    in the user's hands. The head is reason-agnostic and says "for now". The
    breaker family now heals on a cool-down and has its own tail, pinned in
    :func:`test_the_breaker_row_says_it_is_retried_and_names_the_app_action`.
    Pinned as an absence because a well-meaning rewording is exactly how the
    promise would come back: a phrase like "until it reconnects" reads as "wait
    and it comes back" and is the sentence most readers take away.
    """
    for reason in ("/mcp reauth minerva-qa — sign-in expired", ""):
        text = format_mcp_unavailable_message("minerva-qa", reason)
        for promise in (
            "until it reconnects",
            "will reconnect",
            "reconnects the tools",
            "available again",
            "comes back",
            "wait ",
        ):
            assert promise not in text, f"{promise!r} promises a self-heal: {text!r}"
        # The manual-recovery FACT is what replaces it, and it must be on every
        # variant — including the one with no reason line to name a command.
        assert "not callable until the user restores it" in text


def test_the_breaker_row_says_it_is_retried_and_names_the_app_action() -> None:
    """The flap breaker's row, pinned verbatim, in the shape the manager sends.

    Since the breaker became half-open it heals unattended, so "not callable
    until the user restores it" was false for it and contradicted its own
    ``Reason:`` ("next attempt in 60s"). Any change to the last line must
    re-verify BOTH routes it names: the manager's half-open probe
    (``McpManager._schedule_probe``), and the desktop app's "Reconnect" row
    action in Settings > Integrations (local-operator-ui
    ``ui.settings.integrations.integration_model.reconnect`` = "Reconnect",
    offered on a loaded server's row; a breaker only trips on a loaded server).
    It still promises no time, so the D2 absences hold for it too.
    """
    reason = f"{MCP_BREAKER_REASON_PREFIX} >5 attempts in 30s; next attempt in 60s"
    assert format_mcp_unavailable_message("slack", reason).split("\n") == [
        "[session warning] MCP server 'slack' is unavailable: its tools are gone for now.",
        "Reason: auto-reconnect paused after >5 attempts in 30s; next attempt in 60s",
        "It is retried automatically, so the agent need not call its tools until it "
        "is back; Reconnect on its row in the app's Integrations settings retries it now.",
    ]
    text = format_mcp_unavailable_message("slack", reason)
    for promise in ("until it reconnects", "will reconnect", "available again", "comes back"):
        assert promise not in text
    # Only the breaker's own reason earns that tail; every other cause keeps the
    # manual-recovery line, including a reason that merely mentions a reconnect.
    for other in ("/mcp reauth slack — sign-in expired", "reconnect failed: refused", ""):
        assert format_mcp_unavailable_message("slack", other).endswith(
            "Its tools are not callable until the user restores it, and the agent "
            "should not retry them in a loop."
        )


def test_mcp_unavailable_warning_omits_an_empty_reason() -> None:
    """A blank reason is OMITTED, not printed empty.

    The reason line is what carries the operator's remedy (``/mcp reauth``,
    a suspended breaker), and it is the one part of the row that can be
    genuinely absent — the manager has no text for some paths. A dangling
    ``Reason:`` reads as a truncation, which is worse than saying nothing.
    """
    for blank in ("", "   ", "\n\t "):
        lines = format_mcp_unavailable_message("files", blank).split("\n")
        assert len(lines) == 2, lines
        assert lines[0].startswith(_MCP_UNAVAILABLE_HEAD)
        assert not any(line.startswith("Reason:") for line in lines)


def test_mcp_unavailable_warning_bounds_a_long_reason() -> None:
    """Bounded at 200 characters, the same bound ``format_model_switch_message``
    applies: the reason is provider text that can be an entire error envelope,
    and a row that is a page long stops being a notice. Asserted on the
    RENDERED line so the bound cannot be moved to the wrong slice."""
    reason = "x" * 500
    line = format_mcp_unavailable_message("files", reason).split("\n")[1]
    assert line == f"Reason: {'x' * 200}"
    assert "y" * 10 not in line
    padded = format_mcp_unavailable_message("files", f"  {'y' * 500}  ").split("\n")[1]
    assert padded == f"Reason: {'y' * 200}", "the strip must happen before the bound"


def test_an_mcp_mention_no_longer_earns_an_incident_category() -> None:
    """The deleted rule, asserted as an ABSENCE — the trap must not come back.

    The ``("mcp", …)`` rule matched the bare substring "mcp", so it claimed
    every MCP-mentioning failure and gave it ``_HINTS["mcp"]`` plus the false
    "previous turn ended" tail. Four of the five phrasings below now land
    ``unknown``, which is the honest answer for text no remaining rule covers
    and carries no hint at all — the MCP unavailability row is written by its
    own formatter and is never classified, so a hint here would be advice for a
    path that no longer exists.

    The exception is recorded rather than tuned away: "model context protocol
    connection lost" still lands ``network``, and that is the RIGHT answer —
    the wording names a transport failure, which the ``network`` rule legitimately
    claims and whose own hint ("if the far end refused or reset it, it did
    answer") is about a connection rather than about an MCP server. Pin it so a
    future edit to either rule has to look at this case.
    """
    now_unknown = (
        "MCP server 'linear' unavailable",
        "MCP authorization failed; /mcp reauth minerva-qa",
        "tool bridge unavailable",
        "circuit breaker opened for server 'files'",
    )
    for text in now_unknown:
        incident = classify_incident(text)
        assert incident.category == "unknown", f"{text!r} -> {incident.category}"
        assert incident.hint == "", "an unclassified failure must not advise"
        # The incident SHAPE is still right for a genuine failure — including
        # the tail this record must never wear. What must not come back is MCP
        # text REACHING it, which is exactly what the deleted rule did.
        assert "previous turn ended" in incident.render()
    assert classify_incident("model context protocol connection lost").category == "network"


def test_a_closed_closure_is_not_a_cut_off_cause() -> None:
    """v2: ``closed`` is a neutral receipt and must never narrate a cut-off.

    The successor narration is gated on ``kind in {"error", "retired"} and
    is_cut_off_cause(cause)`` (``attention._import_transcript_outcome``), so the
    way a closure stays silent is by being OUTSIDE this vocabulary: if
    ``closed`` ever entered ``CUT_OFF_CAUSES``, a reader that folds the two — or
    a future gate that drops the kind check — would tell the next turn its
    finished work was cut off.
    """
    from local_operator.incidents import (
        CUT_OFF_CAUSES,
        is_cut_off_cause,
        is_deliberate_cause,
    )

    assert "closed" not in CUT_OFF_CAUSES
    assert not is_cut_off_cause("closed")
    assert not is_deliberate_cause("closed")


def test_the_retire_for_build_arm_still_narrates_its_cut() -> None:
    """The arm changes the FRAMING, never the fact (retire-for-build, 2026-09-29).

    The successor journal gate admits ``retired`` BESIDE ``error`` — a turn cut
    for an update still opens the next turn's context with ``[session
    incident]`` — and the cause keeps its cut-off vocabulary: only the KIND
    changed, so ``retired`` itself must never leak in as a cause either.
    """
    from local_operator.incidents import CUT_OFF_CAUSES, is_cut_off_cause

    assert is_cut_off_cause("runtime-retired") is True
    assert "retired" not in CUT_OFF_CAUSES


def test_a_fired_stall_bound_has_a_class_of_its_own() -> None:
    """The bound's exit is a NAMED death, not an unattributed one.

    Measured 2026-09-21: a runtime ended by its own stall bound left a dump on
    disk and was recorded as ``unattributed`` — the taxonomy's word for "no act
    was recorded" — because this table had no entry for it. The bound is the one
    involuntary arm whose actor is the VICTIM, which is why its sentence says so:
    a reader who found ``runtime-killed``'s unattributed arm would go looking for
    a reaper or a sweep that never ran.
    """
    from local_operator.incidents import (
        CUT_OFF_CAUSES,
        STALL_BOUND_CAUSE,
        render_cut_off_reason,
    )

    assert (
        STALL_BOUND_CAUSE in CUT_OFF_CAUSES
    ), "a bound that fires without a class is indistinguishable from one that never fired"
    rendered = render_cut_off_reason(STALL_BOUND_CAUSE)
    assert "ITSELF" in rendered, rendered
    assert "stall bound" in rendered, rendered
    # The bound is RENDERED FROM THE CONSTANT, never typed into the sentence, and
    # the default is what a sentence shared by every host can honestly name.
    from local_operator.session.runtime.stall_watchdog import DEFAULT_STALL_S
    from local_operator.session.runtime.types import bound_text

    assert bound_text(DEFAULT_STALL_S) in rendered, rendered

    # THE DETAIL CARRIES THE LEG, which is the only place the two are told apart
    # (one class, two reasons to fire).
    assert "no plane reported" in render_cut_off_reason(
        STALL_BOUND_CAUSE, detail="its own stall bound fired: no plane reported for the whole bound"
    )


def test_signal_receipt_detail_states_the_gap_and_never_names_a_sender() -> None:
    """One parenthetical: the gap, the sender it cannot name, and that nobody asked.

    The wording is the design round 1 one (D1/D5): the reader's vocabulary
    ("nobody asked for a stop", next to ``runtime-killed``'s "no stop was asked
    for") rather than the writer's ("no stop was staged"), and the count joined
    with the same separator as the rest of the clause.
    """
    from local_operator.incidents import KILL_UNATTRIBUTED, render_signal_receipt_detail

    detail = render_signal_receipt_detail(signal_name="SIGTERM", at=0)
    assert detail.startswith(" (") and detail.endswith(")")
    assert KILL_UNATTRIBUTED in detail
    assert "SIGTERM received from an unidentified sender; nobody asked for a stop" in detail
    assert detail.count("(") == 1, "one parenthetical, never nested"
    assert "same uid or root" not in detail, "an inference the receipt never made"

    counted = render_signal_receipt_detail(signal_name="SIGTERM", count=3)
    assert "SIGTERM received 3 times, last from an unidentified sender" in counted, counted

    # THE TIME IS LOCAL WITH ITS OFFSET (D3): the sentence is read days later, from
    # another device, so the clock it is on travels with it.
    dated = render_signal_receipt_detail(signal_name="SIGTERM", at=1_760_000_000.0)
    assert re.search(r"received at \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} [+-]\d{4}", dated), dated


def test_signal_detail_names_a_gone_app_ancestor_and_claims_no_more() -> None:
    """2026-10-09, gated (design round 1, D1): the clause states BOTH readings.

    The app at the ROOT of the recorded chain was alive when the chain was
    recorded for this runtime and is gone at arrival — the clause says exactly
    those two observations, names the app by DESCENT with its bundle name and
    pid (D2/D3), and must not upgrade either reading to "force-quit" or to a
    sender. The closing "nobody asked for a stop" stays final (D4).
    """
    from local_operator.incidents import KILL_UNATTRIBUTED, render_signal_receipt_detail

    detail = render_signal_receipt_detail(
        signal_name="SIGTERM",
        at=1_760_000_000.0,
        spawn_chain=[
            {"pid": 111, "argv0": "lop", "alive_at_spawn": True, "alive_now": False},
            {
                "pid": 66213,
                "argv0": "/Applications/Local Operator.app/Contents/MacOS/Local Operator",
                "alive_at_spawn": True,
                "alive_now": False,
            },
        ],
    )
    assert (
        "the app this runtime descends from (Local Operator.app, pid 66213)"
        " was running when the runtime started and was no longer running when the signal arrived"
        " (when it exited is not recorded)"
    ) in detail
    # The rendered identity is the bundle name plus pid — never the recorded
    # command line (D3) — and the order is sender → app status → the closing
    # conclusion (D4).
    assert "/Applications/" not in detail
    assert detail.index("unidentified sender") < detail.index("this runtime descends from")
    assert detail.rstrip(")").endswith("nobody asked for a stop")
    assert "force quit" not in detail and "force-quit" not in detail
    assert KILL_UNATTRIBUTED in detail


def test_signal_detail_skips_ancestors_that_fail_either_reading() -> None:
    """The gate is strict on both halves — anything but proven-alive → proven-gone says nothing."""
    from local_operator.incidents import render_signal_receipt_detail

    app = "/Applications/Local Operator.app/Contents/MacOS/Local Operator"
    cases: list[dict[str, object]] = [
        # still alive at arrival — it did not outlive anything
        {"pid": 66213, "argv0": app, "alive_at_spawn": True, "alive_now": True},
        # gone at BOTH readings — it was already gone when the chain was written
        {"pid": 66213, "argv0": app, "alive_at_spawn": False, "alive_now": False},
        # a probe that could not be made on either side is not evidence
        {"pid": 66213, "argv0": app, "alive_at_spawn": None, "alive_now": False},
        {"pid": 66213, "argv0": app, "alive_at_spawn": True, "alive_now": None},
        # no recorded reading at all (a chain written by an older build)
        {"pid": 66213, "argv0": app, "alive_now": False},
    ]
    for entry in cases:
        detail = render_signal_receipt_detail(signal_name="SIGTERM", spawn_chain=[entry])
        assert "no longer running" not in detail, entry


def test_signal_detail_ignores_non_app_members_and_malformed_chains() -> None:
    from local_operator.incidents import render_signal_receipt_detail

    gone: dict[str, object] = {"alive_at_spawn": True, "alive_now": False}
    assert "no longer running" not in render_signal_receipt_detail(
        signal_name="SIGTERM", spawn_chain=[{"pid": 9, "argv0": "/bin/zsh", **gone}]
    )
    assert "no longer running" not in render_signal_receipt_detail(
        signal_name="SIGTERM", spawn_chain="garbage"
    )
    assert "no longer running" not in render_signal_receipt_detail(
        signal_name="SIGTERM",
        spawn_chain=[{"argv0": "/Applications/X.app/Contents/MacOS/X", **gone}],
    )


def test_signal_detail_renders_the_bundle_name_for_helper_shaped_lines() -> None:
    """D3: a helper's command line carries flags — the clause cuts to its bundle."""
    from local_operator.incidents import render_signal_receipt_detail

    helper = (
        "/Applications/Local Operator.app/Contents/Frameworks/"
        "Local Operator Helper (Renderer).app/Contents/MacOS/Local Operator Helper (Renderer)"
        " --type=renderer --user-data-dir=/Users/damian/Library/Application Support/Local Operator"
    )
    detail = render_signal_receipt_detail(
        signal_name="SIGTERM",
        spawn_chain=[{"pid": 66213, "argv0": helper, "alive_at_spawn": True, "alive_now": False}],
    )
    assert "Local Operator Helper (Renderer).app, pid 66213" in detail
    assert "--user-data-dir" not in detail and "--type=renderer" not in detail


def test_signal_detail_without_a_chain_is_byte_identical_to_before() -> None:
    from local_operator.incidents import render_signal_receipt_detail

    assert render_signal_receipt_detail(signal_name="SIGTERM") == (
        " (unattributed, SIGTERM received from an unidentified sender; nobody asked for a stop)"
    )


# --- the named-sender arm of the signal receipt detail -------------------------


def test_signal_detail_names_the_sender_when_the_receipt_has_one() -> None:
    """2026-10-30: a captured sender is rendered as a pid and uid, and claims no more.

    The sender is the one fact the 2026-10-30 fleet kill could not state, and this
    arm is what changes when it can. Three things are pinned here, because each is
    a way the sentence could go wrong:

    * the ``unattributed`` lead-in is DROPPED when a party is named — it marks an
      evidence GAP, and printing it beside a pid says the opposite of what the
      sentence knows (the same rule ``involuntary_kill_detail`` follows);
    * the closing conclusion is unchanged and still final — a pid says who
      DELIVERED the signal, never who asked for the stop;
    * the uid stays attached to its pid rather than becoming a comma clause that
      could be read as part of the timestamp.
    """
    from local_operator.incidents import KILL_UNATTRIBUTED, render_signal_receipt_detail

    detail = render_signal_receipt_detail(
        signal_name="SIGTERM",
        at=1_760_000_000.0,
        sender={"state": "known", "reason": "siginfo", "pid": 66213, "uid": 501, "code": 2},
    )
    assert "from pid 66213 (uid 501)" in detail, detail
    assert KILL_UNATTRIBUTED not in detail, "a named party is not an unattributed act"
    assert "unidentified sender" not in detail
    assert re.search(r"received at \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} [+-]\d{4} from pid", detail)
    assert detail.rstrip(")").endswith("nobody asked for a stop")
    assert detail.startswith(" (") and detail.endswith(")")

    counted = render_signal_receipt_detail(
        signal_name="SIGTERM",
        count=3,
        sender={"state": "known", "pid": 9, "uid": 0},
    )
    assert "SIGTERM received 3 times, last from pid 9 (uid 0)" in counted, counted


def test_signal_detail_prints_a_pid_zero_delivery_as_unattributed() -> None:
    """``si_pid == 0`` is the KERNEL, and the sentence must not call it "pid 0".

    Pinned to the exact unknown-sender string: the kernel arm and the never-captured
    arm are different facts in the receipt and the same sentence here, because
    neither names a party — while printing "pid 0" would name one that does not
    exist.
    """
    from local_operator.incidents import render_signal_receipt_detail

    for sender in (
        {"state": "unavailable", "reason": "kernel-originated"},
        {"state": "known", "pid": 0, "uid": 0},
        {"state": "known", "pid": None},
        {"state": "known", "pid": -5},
        {"state": "known", "pid": True},
        {"state": "unavailable", "reason": "no-siginfo", "could_be": "same-uid-or-root"},
        {"pid": 66213},
        "garbage",
        None,
    ):
        assert render_signal_receipt_detail(signal_name="SIGTERM", sender=sender) == (
            " (unattributed, SIGTERM received from an unidentified sender;"
            " nobody asked for a stop)"
        ), sender


def test_signal_detail_names_the_sender_and_the_gone_app_in_that_order() -> None:
    """Both facts at once: the sender first, the outlived app second, conclusion last.

    Order is the design rule (D4) the spawn-chain clause was added under, and a new
    arm is exactly what could break it: a reader must be able to read "who delivered
    this" and then "the app this runtime descends from was already gone" without
    the conclusion landing in the middle.
    """
    from local_operator.incidents import render_signal_receipt_detail

    detail = render_signal_receipt_detail(
        signal_name="SIGTERM",
        sender={"state": "known", "pid": 66213, "uid": 501},
        spawn_chain=[
            {
                "pid": 66213,
                "argv0": "/Applications/Local Operator.app/Contents/MacOS/Local Operator",
                "alive_at_spawn": True,
                "alive_now": False,
            }
        ],
    )
    assert detail.index("from pid 66213 (uid 501)") < detail.index("this runtime descends from")
    assert detail.rstrip(")").endswith("nobody asked for a stop")
