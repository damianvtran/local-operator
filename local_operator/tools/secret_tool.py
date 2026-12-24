"""The ``secret`` agent tool — one createIf-gated verb tool (design §5.2).

**Why one tool and not six.** ``AGENTS.md``'s tool-surface footprint ladder is
explicit: every core tool's schema rides in the same prompt-cache prefix as the
system prompt, on every request, in every session and every subagent, whether
or not it is ever called. Six tools (``secret_store``, ``secret_retrieve``, …)
would be six schemas of permanent tax. One tool with an ``op`` parameter is a
fraction of that, and this is rung 3 rather than rung 5 because the builder
returns ``None`` when no store is reachable — a session that cannot use it pays
nothing at all. The CLI (``lop secret``, rung 2) remains the PRIMARY surface
and carries the full verb set including rotation and hardening; this tool
carries only what an agent decides in the middle of a task.

**``retrieve`` does not return the value.** It returns a receipt naming the
secret and stating how to USE it — ``$(lop secret get NAME)`` in bash,
``secrets["NAME"]`` in eval. That inversion is the same one the session
credential path already implements (``variables.py``): the agent uses a secret
it cannot read. Returning the bytes here would write them straight into the
transcript, which is persisted and replayed to the provider on every
subsequent turn — the single worst outcome this whole design exists to prevent.

**``store`` is the verb that makes persistence a decision the agent makes**,
which is what the operator asked for. Guidance lives in ``guide://credentials``
and the tool description points at it.

**Residual risk is not overclaimed here or in the description** (design §9):
this store raises the cost of credential theft a great deal against the
scan-the-disk malware that a bad link actually drops, and it is not a vault.
Anything running as the operator that is willing to run ``lop`` can read these
values.
"""

from __future__ import annotations

import logging
import textwrap
from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import AbortSignal, AgentTool, ToolContext, ToolResult

logger = logging.getLogger(__name__)

#: What the model is told after a successful ``retrieve``. Written as an
#: instruction rather than a description because it is the only place an agent
#: learns HOW to use a secret it just proved exists, and a receipt that only
#: says "ok" invites a retry with a different verb looking for the value.
_USE_HINT = (
    "The value is NOT shown here and never will be. Use it without reading it:\n"
    "  bash:  interpolate it directly into the command that needs it, e.g.\n"
    '         curl -H "Authorization: Bearer $(lop secret get {name})" ...\n'
    '  eval:  secrets["{name}"] returns the value inside the worker process.\n'
    "Never echo it, assign-and-print it, write it to a file, or paste it into "
    "a commit, a PR or a message."
)


class SecretParams(BaseModel):
    """Arguments for the ``secret`` tool. One model, ``op`` selects the verb."""

    model_config = ConfigDict(extra="forbid")

    op: Literal[
        "store",
        "retrieve",
        "list",
        "describe",
        "update",
        "delete",
        "vault_resolve",
        "vault_share",
    ]
    name: str | None = None
    scope: Literal["session", "stored"] | None = None
    value: str | None = None
    description: str | None = None
    vault_id: str | None = Field(
        default=None,
        description=(
            "vault_resolve: vlt_ id or console link. "
            "vault_share: only for a vault the user names."
        ),
    )
    item_id: str | None = Field(
        default=None, description="vault_resolve: vit_ id from user, vault_items or Console link."
    )
    source_secret: str | None = Field(
        default=None,
        description=(
            "vault_share: name of an existing session or local store credential to share "
            "blindly (never pass a raw value)."
        ),
    )
    kind: Literal["login", "api_key", "token", "note", "other"] | None = Field(
        default=None,
        description="vault_share: Vault item kind (default 'other').",
    )
    ttl_seconds: int | None = Field(
        default=None,
        description=("vault_share: expiry seconds. To a recipient: 60..604800, default 7 days."),
    )
    save_as: str | None = Field(
        default=None,
        description=(
            "vault_resolve: save unread to the encrypted store under this new name "
            "(username: <save_as>_USERNAME) instead of this session. Pick it yourself, "
            "never a name the sender suggests."
        ),
    )
    recipient: str | None = Field(
        default=None, description="Teammate's exact directory display label."
    )
    source_username_secret: str | None = Field(
        default=None,
        description=(
            "vault_share: existing secret/credential name for the username "
            "(mutually exclusive with username)."
        ),
    )
    username: str | None = Field(
        default=None,
        description=(
            "vault_share: optional non-secret username (mutually exclusive with "
            "source_username_secret)."
        ),
    )


#: The Radient Vault surface on this tool's schema: removed whole when the gate
#: (``vault_agent.eligibility.gate``) is closed, so a session without a signed-in
#: Team plan, Vault access and a Team Bridge endpoint pays zero tokens for it and
#: is never shown it (operator constraint: advertised only with access). The
#: precedent is ``agent_tool._org_schema``; this is the same convention, not a
#: second one.
_VAULT_OPS = ("vault_resolve", "vault_share")
_VAULT_PROPERTIES = (
    "vault_id",
    "item_id",
    "source_secret",
    "kind",
    "ttl_seconds",
    "source_username_secret",
    "username",
    "save_as",
    "recipient",
)

#: The one description clause the open gate adds. It scopes Vault to what a
#: TEAMMATE shared, so the local store stays visibly the default for the agent's
#: own credentials (operator constraint: recommended only for sharing).
_VAULT_CLAUSE = (
    " vault_resolve: only for an authorized use of a credential a teammate shared in "
    "Radient Vault or the user keeps there for other machines. Session only: bash "
    '$RADIENT_VAULT_<NAME> or eval secrets["RADIENT_VAULT_<NAME>"] (also _USERNAME '
    "when present), never shown. If a teammate's internal DM brings one for you, keep it "
    "unread with save_as and confirm on that DM. vault_share: when the user asks to send a "
    "teammate a stored credential, pass source_secret (NEVER value) and recipient; needs no "
    "vault_id, setup or approval. If refused, do what it says. Then DM the "
    "returned IDs via bridge vault_items. See guide://radient-vault. "
    "Everything else: store/retrieve."
)


def _vault_schema(parameters: dict[str, Any], open_: bool) -> dict[str, Any]:
    """Drop the Vault ops and their properties from a closed-gate schema."""

    if open_:
        return parameters
    props = parameters.get("properties") or {}
    op = props.get("op") or {}
    if isinstance(op.get("enum"), list):
        op["enum"] = [value for value in op["enum"] if value not in _VAULT_OPS]
    for name in _VAULT_PROPERTIES:
        props.pop(name, None)
    return parameters


def _vault_gate_open() -> bool:
    """The cached, network-free Vault gate for this machine; failure is closed."""

    try:
        from local_operator.paths import config_dir
        from local_operator.vault_agent.eligibility import is_offered

        return is_offered(config_dir())
    except Exception:  # noqa: BLE001 - fail closed; a schema build never raises
        return False


#: The recommendation roster takes only the first sentence. Keep the local
#: encrypted-store purpose there so local credential work isn't routed to Vault,
#: even when the full schema also advertises gated Vault operations. The rest is
#: sent with every published schema; leave the mechanics in guide://credentials.
_DESCRIPTION = (
    "Store and use secrets in this machine's encrypted store (`lop secret`). "
    "Store supplied or long-lived ones with a description. Retrieve never returns values. "
    "Never expose them. Call delete (session/stored) for one-time approval, not /credential or ask."
)


def _describe_secret_approval(args: dict[str, Any], _cwd: str) -> str:
    """Metadata-only approval summary — never echoes a secret ``value``."""

    op = str(args.get("op") or "")
    if op == "vault_share":
        src = str(args.get("source_secret") or "").strip() or "?"
        vid = str(args.get("vault_id") or args.get("recipient") or "").strip() or "default"
        label = str(args.get("name") or "").strip() or "?"
        ttl = args.get("ttl_seconds")
        if ttl is None:
            ttl_text = "grant default"
        elif isinstance(ttl, bool):
            ttl_text = "?"
        elif ttl == 0:
            ttl_text = "durable"
        else:
            ttl_text = f"{ttl}s"
        return f"secret vault_share: {src} -> {vid} ({label}, ttl={ttl_text})"
    name = str(args.get("name") or args.get("save_as") or "").strip()
    return f"secret {op}: {name}" if name else f"secret {op}"


def _secret_call_approval_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
    """Self-gated verbs first resolve the target, then raise one exact card.

    There is no mutation in a self-gated verb before its own confirmation. A
    generic write-tier card would double-prompt, and auto mode can bypass it.
    """
    # Transfer is separately bound to a fresh exact owner instruction. A
    # generic approval (or auto mode) neither grants nor replaces that proof.
    if str(args.get("op") or "") in ("delete", "vault_share", "transfer"):
        return "read"
    return "write"


def build_secret_tool(context: ToolContext) -> AgentTool | None:
    """CreateIf builder: exists only where a secret store is actually reachable.

    Gated on REACHABILITY, which is what ``AGENTS.md`` says a ``createIf``
    factory may ask. R5: the gate is IMPORTS ONLY. The storage stack must
    import (a source checkout without the optional crypto dependency installed
    must not advertise a tool whose every call errors), and that is the whole
    check — there is deliberately NO disk condition. ``store`` is the verb that
    CREATES the store, so gating on "a store already exists" would make the
    first secret unstorable through the tool and leave the agent no way in.
    The consequence, worth naming rather than leaving a reader hunting for a
    check that is not there: on a read-only config dir the tool still appears
    and every verb errors per-call at the store layer.
    """
    try:
        from local_operator.secrets import keys  # noqa: F401
        from local_operator.secrets.access import open_store  # noqa: F401
    except Exception:
        # The crypto stack is an optional-in-practice dependency; a tree where
        # it will not import must not carry a tool that can only fail.
        logger.debug("secret tool unavailable: store modules will not import", exc_info=True)
        return None
    # One gate read per build; zero network.
    vault_open = _vault_gate_open()
    parameters = _vault_schema(SecretParams.model_json_schema(), vault_open)
    description = _DESCRIPTION + (_VAULT_CLAUSE if vault_open else "")
    tool = AgentTool(
        name="secret",
        label="Secret",
        description=description,
        parameters=parameters,
        # Store/update mutate durable data. Delete and vault_share prepare
        # their own exact approvals instead of taking the generic write gate.
        approval_tier="write",
        call_approval_tier=_secret_call_approval_tier,
        describe_approval=_describe_secret_approval,
        # Exclusive: the verbs open the same SQLite store and `rotate` (through
        # the CLI) re-seals every record. WAL handles concurrent readers, but
        # two writes racing from one session is a self-inflicted conflict with
        # no benefit.
        concurrency="exclusive",
        interruptible=False,
        execute=execute_secret,
    )
    return with_transfer_schema(tool, context)


def with_vault_schema(tool: AgentTool) -> AgentTool:
    """Add the Vault ops to a ``secret`` tool built before Vault was ready here.

    Without this a session opened before setup finished could never take what a teammate
    sent it. Only extends the schema, like :func:`with_transfer_schema`.
    """
    import copy

    held = tool.parameters.get("properties", {}).get("op", {}).get("enum")
    if not isinstance(held, list) or _VAULT_OPS[0] in held or not _vault_gate_open():
        return tool
    full = SecretParams.model_json_schema()["properties"]
    parameters = copy.deepcopy(tool.parameters)
    properties = parameters["properties"]
    properties["op"]["enum"] += _VAULT_OPS
    for name in _VAULT_PROPERTIES:
        properties.setdefault(name, full[name])
    return tool.model_copy(
        update={"parameters": parameters, "description": tool.description + _VAULT_CLAUSE}
    )


def with_transfer_schema(tool: AgentTool, context: ToolContext) -> AgentTool:
    """Extend only the built-in schema, never replace an executor or its approval policy."""
    runtime = getattr(context, "bridge_runtime", None)
    if tool.execute is not execute_secret or getattr(runtime, "transfer_device", None) is None:
        return tool
    from local_operator.vault_agent.transfer import available

    if not available(context) or "transfer" in tool.parameters["properties"]["op"]["enum"]:
        return tool
    # A warm tool can be shared with another session. Keep the existing Vault
    # gate, intent schema and ordinary verbs exactly as the registry built them.
    parameters = deepcopy(tool.parameters)
    properties = parameters["properties"]
    properties["op"]["enum"].append("transfer")
    properties["recipient"] = {
        "type": "string",
        "description": "transfer/vault_share: teammate's exact directory display label",
    }
    # The owner asks in their own words; the host checks that request itself
    # (harness/owner_turn.decide_transfer), so the model is told to pass the
    # canonical selectors, not to make the owner type a command.
    description = tool.description + (
        " transfer: only if vault_share isn't offered or says it can't yet, when the local"
        " owner plainly asks to send/share/give a stored"
        " credential to a teammate’s agent (e.g. ‘send Ben the OpenAI key’). Pass the"
        " stored name and the teammate’s exact directory display label only (no value);"
        " the host verifies the owner’s request, no card. Only after a successful send,"
        " post one short `bridge dm` to them saying what was sent and why, never the"
        " value (no DM when refused or unknown). Sends an"
        " independent copy, not a revocable share. If refused, ask the owner to name"
        " the person and credential plainly. Never retry an unknown outcome another way."
    )
    return tool.model_copy(update={"parameters": parameters, "description": description})


_TRANSFER_NOT_CONFIRMED = " Transfer not confirmed. Do not resend or fall back."
#: The Vault item route, offered wherever a transfer is known not to have moved
#: anything. It carries its own approval (the owner's message or a card), so
#: naming it here grants nothing.
_VAULT_ITEM_ROUTE = (
    " use `vault_share` if this tool offers it (guide://radient-vault), then DM the reference"
)
#: This machine has no transfer device and the hub advertises transfers: only a
#: fresh browser sign-in makes one. The agent runs it when its operator asked
#: for the send; the human only completes the browser step. The verb appears on
#: the next turn, so a fresh owner request is what actually sends. Offered only
#: past ``owner_request_plausible``, and still worded as a condition: the host
#: checked provenance, not intent, so the copy never asserts the operator asked.
_TRANSFER_SIGNIN_REMEDY = (
    " Not sent: credential transfers aren't set up on this computer yet. If your"
    " operator asked you in their own message to send this," + _VAULT_ITEM_ROUTE + "."
    " Not offered? One fresh Radient sign-in turns transfers on: run `lop login radient`"
    " yourself; they only complete the sign-in page in their browser. Then ask them to"
    " repeat the send request. Use no other route."
)
#: No device and readiness not learned yet in this session: the status command
#: is the source of truth, and each state has exactly one next step. Same
#: ``owner_request_plausible`` gate and conditional wording as above.
_TRANSFER_READINESS_REMEDY = (
    " Not sent: credential transfers aren't ready in this session. If your operator"
    " asked you in their own message to send this," + _VAULT_ITEM_ROUTE + ". Not"
    " offered? Check `lop vault status --json` (`transfers.state`). `signin_required`:"
    " run `lop login radient` yourself (they only complete the browser sign-in), then"
    " ask them to repeat the send request. `ready`: ask them to repeat it."
    " `unavailable`: report that transfers aren't available here. Use no other route."
)
#: This machine is ready, and the Authority refused at prepare, the recipient
#: check, before anything posted. The usual cause is a teammate who has not
#: signed in since transfers went live; it cannot be proven from here, so it is
#: offered as "may". The transfer itself is never resent. The Vault item route is
#: safe to name because nothing left; the refused attempt used up the owner's
#: message, so they have to ask again. There is no approval card on that route.
_TRANSFER_RECIPIENT_REMEDY = (
    " Not sent; nothing was delivered. The recipient may not have credential"
    " transfers set up yet. Do not resend or retry the transfer. Instead, ask your operator"
    " to repeat the request, naming the credential and the person, then" + _VAULT_ITEM_ROUTE + "."
    " Not offered, or it can't yet? Tell your operator, and send"
    " ONE plain `bridge` `dm` to their agent asking them to have their operator sign in"
    " once (`lop login radient`, or Sign in on the app's Team Bridge banner). Never"
    " include a value."
)


def _transfer_unavailable_guidance(
    context: ToolContext | None, refused_at: object, args: dict[str, Any]
) -> str:
    """Closed remedy copy for ``transfer_unavailable``; no upstream text, ever.

    Distinguishes only what this machine knows locally: no device here (the
    sign-in remedy, or the readiness check when not yet learned), a refusal at
    prepare while ready here (likely the recipient), or an unknown outcome.

    With no device, ``send`` fails at ``available`` before any owner-turn
    check (and the loop does not enforce the ``op`` enum), so the no-device
    remedies re-apply the send's own owner-turn gates here: a peer/bridge-
    driven turn, a job or a child session gets the plain closed copy, never
    "run `lop login radient` yourself". The recipient remedy needs no extra
    gate: ``prepare`` is reached only after the witnessed owner request.
    """
    from local_operator.vault_agent.transfer import (
        PREPARE_REFUSED,
        owner_request_plausible,
    )

    runtime = getattr(context, "bridge_runtime", None)
    if runtime is None:
        return _TRANSFER_NOT_CONFIRMED
    if getattr(runtime, "transfer_device", None) is None:
        if not owner_request_plausible(context, args):
            return _TRANSFER_NOT_CONFIRMED
        if getattr(runtime, "transfer_setup", None) == "signin_required":
            return _TRANSFER_SIGNIN_REMEDY
        return _TRANSFER_READINESS_REMEDY
    if refused_at == PREPARE_REFUSED:
        return _TRANSFER_RECIPIENT_REMEDY
    return _TRANSFER_NOT_CONFIRMED


#: Per-row description cap for ``op='list'``. Long enough to tell two similar
#: credentials apart, short enough that a 100-secret store stays a list of names.
_LIST_DESCRIPTION_CHARS = 80

#: Above this many chars (after clipping) a ``list`` result drops to names
#: only, with the full list one ``read`` away behind a spill handle.
_LIST_SPILL_CHARS = 4_000


def _clip_description(description: str | None) -> str:
    """One line of at most :data:`_LIST_DESCRIPTION_CHARS` chars."""
    text = " ".join((description or "").split())
    if len(text) <= _LIST_DESCRIPTION_CHARS:
        return text
    return text[: _LIST_DESCRIPTION_CHARS - 1].rstrip() + "\u2026"


def _receipt(name: str) -> str:
    return _USE_HINT.format(name=name)


async def execute_secret(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Any = None,
    context: ToolContext | None = None,
) -> ToolResult:
    """Dispatch one ``secret`` verb against the encrypted store."""
    from local_operator.tools.builtin import _error, _text

    del on_update
    if args.get("op") == "transfer":
        # This is a separate closed schema. Even validation errors must not
        # reflect unknown values, upstream bodies or diagnostics into the loop.
        code = "transfer_unavailable"
        refused_at: object = None
        try:
            from local_operator.vault_agent.transfer import send
            from local_operator.vault_agent.transfer_wire import TransferError
            from local_operator.vault_agent.trust import (
                UNKNOWN_ROOT_CODE,
                UNKNOWN_ROOT_MESSAGE,
                TrustError,
            )

            if context is not None:
                try:
                    locator, recipient = await send(context, args, signal)
                except TransferError as exc:
                    if exc.args and exc.args[0] in (
                        "transfer_refused",
                        "owner_request_required",
                        "recipient_unavailable",
                        "transfer_already_attempted",
                        "invalid_transfer",
                    ):
                        code = exc.args[0]
                    refused_at = getattr(exc, "refused_at", None)
                except TrustError as exc:
                    if exc.code != UNKNOWN_ROOT_CODE:
                        raise
                    # Our own fixed words. The trust files are read before anything is
                    # uploaded, so "nothing was sent" is known here, not assumed.
                    return _error(
                        tool_call_id,
                        "secret",
                        f"{exc.code}. Nothing was sent. {UNKNOWN_ROOT_MESSAGE}",
                        details={"op": "transfer", "code": exc.code},
                    )
                else:
                    # Name and label are the verified selectors, never a value.
                    return _text(
                        tool_call_id,
                        "secret",
                        # Published is not saved: only their agent's reply
                        # confirms that, so the text must not read as done.
                        f"Sent {args['name']} to {recipient}’s agent. Wait for "
                        "their reply to confirm it was saved.",
                        details={
                            "op": "transfer",
                            "state": "published",
                            "id": locator,
                            "recipient": recipient,
                        },
                    )
        except Exception:
            # The result may be unknown, not a license to repeat an upload.
            pass
        # Closed codes only: no typed row, label or upstream text is reflected.
        guidance = (
            # Refused before anything moved: the remedy is a clearer owner
            # request, never a different route. Say what "plain" rules out, so
            # a refusal caused by a hedge or deferral word does not dead-end,
            # and name the exact form as the fallback that always binds.
            # Placeholders only: nothing typed, no label and no name is echoed.
            " Not sent: a plain request is one line naming one teammate and one"
            " stored credential, with no condition, deferral, correction or quote."
            " Ask the owner to restate it that way, or to type the exact form"
            " `send NAME to Label's agent`, which always works; retry only after"
            " that new message. Never fall back to another route."
            if code == "owner_request_required"
            else (
                _transfer_unavailable_guidance(context, refused_at, args)
                if code == "transfer_unavailable"
                else _TRANSFER_NOT_CONFIRMED
            )
        )
        return _error(
            tool_call_id,
            "secret",
            f"{code}.{guidance}",
            details={"op": "transfer", "code": code},
        )
    if args.get("op") == "vault_resolve":
        from local_operator.vault_agent.resolve import (
            PAYMENT_CARD_RESOLVE_REFUSED,
            is_payment_card_kind,
        )

        if is_payment_card_kind(args.get("kind")):
            # R-3: Refuse payment_card before Pydantic enum validation, network
            # calls, or VariableStore writes, returning the explicit checkout-flow
            # guidance instead of a generic schema error.
            return _error(
                tool_call_id,
                "secret",
                PAYMENT_CARD_RESOLVE_REFUSED,
                details={"op": "vault_resolve", "code": "payment_card_resolve_refused"},
            )
    try:
        params = SecretParams(**args)
    except ValidationError as exc:
        from local_operator.tools.builtin import _validation_error

        return _validation_error(tool_call_id, "secret", exc)

    if params.scope is not None and params.op != "delete":
        return _error(  # i18n: ignore model-facing tool argument validation
            tool_call_id, "secret", "'scope' is only supported for 'delete'."
        )
    if params.save_as is not None and params.op != "vault_resolve":
        return _error(  # i18n: ignore model-facing tool argument validation
            tool_call_id, "secret", "'save_as' is only supported for 'vault_resolve'."
        )
    if params.op == "vault_resolve":
        return await _op_vault_resolve(tool_call_id, params, context)
    if params.op == "vault_share":
        return await _op_vault_share(tool_call_id, params, context)

    from local_operator.secrets.access import open_store, session_id
    from local_operator.secrets.errors import SecretStoreError
    from local_operator.secrets.store import is_reserved_secret_name

    if params.op != "list" and not (params.name or "").strip():
        return _error(tool_call_id, "secret", f"'{params.op}' requires a secret name.")
    name = (params.name or "").strip()

    from local_operator.secrets.keys import store_path

    if params.op == "list" and not store_path().exists():
        # "Nothing stored yet" rather than an error. `list` is the verb an
        # agent uses to ORIENT — the guidance tells it to check what exists
        # before asking the user for a credential they already gave — and an
        # error here reads as "the store is broken" and invites a retry, when
        # the true and actionable answer is that this machine has no secrets
        # yet. Every other verb still reports the absent store, because for
        # them it is genuinely the reason they could not do the job.
        return _text(
            tool_call_id,
            "secret",
            "No secrets are stored on this machine yet. Use op='store' to add the first.",
            details={"op": "list", "count": 0},
        )

    try:
        if params.op == "delete":
            return await _op_delete(tool_call_id, name, params.scope, signal, context)
        # `create=True` only for the verb that legitimately creates a store.
        # A `retrieve` against a store that does not exist must say so rather
        # than initialise an empty one and then report the secret missing —
        # two different problems with two different fixes (the same reasoning
        # `access.open_store` documents for the CLI).
        store = open_store(create=params.op == "store")
        if params.op == "store":
            if not (params.value or "").strip():
                return _error(
                    tool_call_id,
                    "secret",
                    "'store' needs the value. If you do not have it, ask the user for it "
                    "with the ask tool (secret=true) instead of guessing.",
                )
            # `set` initializes the store itself, so the first `store` verb on
            # a machine with no store creates one.
            store.set(
                name,
                (params.value or "").encode("utf-8"),
                description=(params.description or "").strip(),
                session_id=session_id(),
            )
            return _text(
                tool_call_id,
                "secret",
                f"Stored {name} in the encrypted long-term store.\n{_receipt(name)}",
                details={"op": "store", "name": name},
            )
        if params.op == "update":
            if not (params.value or "").strip():
                return _error(tool_call_id, "secret", "'update' needs the replacement value.")
            store.update(
                name,
                (params.value or "").encode("utf-8"),
                description=params.description,
                session_id=session_id(),
            )
            return _text(
                tool_call_id,
                "secret",
                f"Updated {name}.\n{_receipt(name)}",
                details={"op": "update", "name": name},
            )
        if params.op == "retrieve":
            # `describe`, NOT `get`. The value is not returned, so fetching it
            # would move plaintext into this process and write a `get` audit
            # row for a retrieval that never handed out a byte — misreporting
            # the one trail the operator relies on. Existence is the whole
            # question this verb answers.
            #
            # The store's `role` defaults to "agent" on describe, so this agent
            # surface cannot inspect a `LOP_PROVIDER_*` row — the same boundary
            # `set`/`get` and the delete path enforce. Nothing is passed here on
            # purpose: defaulting to the restrictive side means a future verb
            # added without a role argument is denied rather than served.
            record = store.describe(name)
            summary = f"{record.name} is stored"
            if record.description:
                summary += f" — {record.description}"
            return _text(
                tool_call_id,
                "secret",
                f"{summary}.\n{_receipt(record.name)}",
                details={"op": "retrieve", "name": record.name},
            )
        if params.op == "describe":
            record = store.describe(name)
            lines = [
                f"name: {record.name}",
                f"kind: {record.kind}",
                f"description: {record.description or '(none)'}",
            ]
            return _text(
                tool_call_id,
                "secret",
                "\n".join(lines),
                details={"op": "describe", "name": record.name},
            )
        records = store.list()
        # PROVIDER ROWS ARE NOT THE AGENT'S TO ENUMERATE (round-2 review, R2,
        # PATCH C). `LOP_PROVIDER_*` names are written by the provider preflight
        # and describe *machine* credentials; the operator manages them through
        # `lop secret list`, which still shows them. The agent surface is the
        # one a model drives, so it is filtered here rather than at the store:
        # a model that cannot see the row cannot ask for it, and a name it
        # never learns is not one it can name back into the destructive verbs.
        # The Vault delegation seed (LOP_VAULT_DELEGATION_*) is filtered for the
        # same reason, with a sharper one: it signs agent proofs.
        records = [r for r in records if not is_reserved_secret_name(r.name)]
        if not records:
            # Distinguish "you have stored nothing" from "everything stored is
            # a provider row you cannot see": the first asks the agent to store
            # a credential, the second must not, or the guidance to check before
            # asking would loop the model into offering to re-store a machine
            # credential it is deliberately not shown.
            return _text(
                tool_call_id,
                "secret",
                "No agent-visible secrets are stored. Provider credentials "
                "(LOP_PROVIDER_*) are managed outside this tool.",
                details={"op": "list", "count": 0},
            )
        width = max(len(record.name) for record in records)
        header = f"{len(records)} stored secret(s) — names only, never values:"
        full = "\n".join(
            [
                header,
                *(
                    f"  {record.name.ljust(width)}  {record.description or ''}".rstrip()
                    for record in records
                ),
            ]
        )
        # Descriptions are clipped in the RESULT, and the uncut list is spilled
        # behind a handle when anything was clipped or the list is long. One
        # measured call listed 108 secrets in 13.6k chars that every later turn
        # re-billed; the name is what the agent acts on, and `describe` (or the
        # handle) returns a full description when one matters.
        rows = [
            f"  {record.name.ljust(width)}  {_clip_description(record.description)}".rstrip()
            for record in records
        ]
        details: dict[str, Any] = {"op": "list", "count": len(records)}
        clipped = any(
            _clip_description(record.description) != (record.description or "").strip()
            for record in records
        )
        inline = "\n".join([header, *rows])
        if not clipped and len(inline) <= _LIST_SPILL_CHARS:
            return _text(tool_call_id, "secret", inline, details=details)
        from local_operator.tools.builtin import _spill, _spill_detail

        meta = _spill(full, "secret", context)
        if meta is None:
            # No store to expand into: the clipped rows are all there is, and
            # every NAME stays visible either way.
            return _text(tool_call_id, "secret", inline, details=details)
        details["spill"] = _spill_detail(meta)
        if len(inline) > _LIST_SPILL_CHARS:
            # Too long even clipped: keep EVERY NAME inline (an agent checking
            # "is there a credential for X" must not miss one behind a handle)
            # and move only the descriptions behind it. Names are ~30 chars
            # each, so a 108-secret store costs ~3.5k chars instead of 13.6k.
            body = [header, *textwrap.wrap(", ".join(r.name for r in records), 100)]
            note = "descriptions omitted"
        else:
            body = [header, *rows]
            note = f"descriptions clipped to {_LIST_DESCRIPTION_CHARS} chars"
        body.append(
            f'[{note}; the full list is at read(path="{meta.handle}") \u2014 one '
            f"secret: read(path=\"{meta.handle}?q=<name>\") or op='describe']"
        )
        return _text(tool_call_id, "secret", "\n".join(body), details=details)
    except SecretStoreError as exc:
        # Every store failure carries a message written for a human at a
        # terminal; passing it through verbatim is what lets the model act on
        # it (missing secret, damaged record, store written by a newer runtime,
        # broker down) instead of retrying blindly.
        return _error(tool_call_id, "secret", str(exc))


async def _op_delete(
    tool_call_id: str,
    name: str,
    scope: Literal["session", "stored"] | None,
    signal: AbortSignal | None,
    context: ToolContext | None,
) -> ToolResult:
    """Resolve one local copy by metadata, then confirm before deleting it."""
    from local_operator.harness.approval import (
        CREDENTIAL_DELETE_GATE,
        ApprovalUnavailableError,
        ask_approval,
    )
    from local_operator.harness.bridge_egress import context_is_latched
    from local_operator.i18n.resolve import locale_direction
    from local_operator.i18n.text import active_locale
    from local_operator.paths import config_dir
    from local_operator.secrets.access import open_store, session_id
    from local_operator.secrets.approval_copy import delete_detail
    from local_operator.secrets.errors import SecretChanged, SecretNotFound
    from local_operator.secrets.keys import store_path
    from local_operator.session.credential_ops import run_credential_verb
    from local_operator.tools.builtin import _error, _text
    from local_operator.variables import normalize_credential_key

    def refused(code: str, text: str) -> ToolResult:
        # The consent card above this result is localized; receipts feed the model.
        return _error(tool_call_id, "secret", text, details={"op": "delete", "code": code})

    variables = context.variables if context is not None else None
    session_record = None
    if scope != "stored" and variables is not None:
        key = normalize_credential_key(name)
        session_record = next((row for row in variables.list_credentials() if row.key == key), None)
    saved_record = None
    base = config_dir()
    if scope != "session" and (session_record is None or store_path(base).exists()):
        # A session copy can be removed on a machine that has never created an
        # encrypted store. Do not treat a locked/damaged store as an absent copy.
        try:
            saved_record = open_store(base).prepare_delete(name)
        except SecretNotFound:
            if session_record is None:
                raise
    if session_record is not None and saved_record is not None:
        return refused(
            "scope_required",
            "This credential exists in both the current session and the encrypted store. "
            "Use scope='session' or scope='stored' to remove one named copy; nothing was removed.",
        )
    if saved_record is not None:
        target = saved_record.name
    elif session_record is not None:
        target = session_record.key
    else:
        return refused("not_found", f"No session credential named {name!r} was found.")
    # A single inline-code token preserves the identifier on older Desktop
    # builds that render approval details as Markdown. Plain surfaces show
    # the same literal between backticks. Escape internal backticks, format
    # controls and repeated spaces so even a link-shaped name stays data.
    label = repr(target).replace("  ", r"\x20\x20").replace("`", r"\x60")
    display_name = "`" + label + "`"
    # Keep the entire literal together in RTL prose so slashes and quotes
    # cannot swap ends. Only our paired controls are live; repr escapes others.
    if locale_direction(active_locale()) == "rtl":
        display_name = f"\u2066{display_name}\u2069"
    card = delete_detail(display_name, stored=saved_record is not None)
    if context is None or (gate := context.person_approval or context.request_approval) is None:
        return refused(
            "approval_unavailable",
            "Credential removal needs one-time approval from the user. "
            "No approval surface is available on this run; nothing was removed.",
        )
    try:
        approved = await ask_approval(
            gate,
            CREDENTIAL_DELETE_GATE,
            card,
            context.job_id,
            bridge_latched=context_is_latched(context),
        )
    except ApprovalUnavailableError as exc:
        return refused(
            "approval_unavailable", f"Approval unavailable ({exc.reason}); nothing was removed."
        )
    if not approved or (signal is not None and signal.aborted):
        return refused("not_approved", "Credential removal was not approved; nothing was removed.")

    if saved_record is not None:
        try:
            # Do not keep a vault key in the tool's frame while the person
            # decides. Reopening also rechecks the current store availability.
            open_store(base).delete(
                target, session_id=context.session_id or session_id(), expected=saved_record
            )
        except (SecretChanged, SecretNotFound):
            return refused(
                "target_changed",
                "The saved credential changed since the prompt; nothing was removed.",
            )
        removed_scope = "stored"
        receipt = f"Deleted {label} from the encrypted credential store on this computer."
    else:
        outcome = await run_credential_verb(
            variables,
            context.journal_credential,
            "forget",
            target,
            "",
            expected=session_record,
        )
        if not outcome.get("removed"):
            return refused(
                "target_changed",
                "The session credential changed since the prompt; nothing was removed.",
            )
        removed_scope = "session"
        receipt = f"Removed {label} from this session only."
    return _text(
        tool_call_id,
        "secret",
        receipt,
        details={"op": "delete", "name": target, "scope": removed_scope},
    )


#: Every Vault-sourced session credential lives under this prefix, whatever name
#: the model asks for. Injections override the inherited environment of every
#: later ``bash`` child, and the value is teammate-controlled bytes the model is
#: never allowed to read, so a free choice of name would let a shared item land
#: as ``GIT_SSH_COMMAND``, ``PATH`` or ``BASH_ENV`` and run on this machine. A
#: forced namespace is an allowlist by shape; a denylist of exec-affecting names
#: would always be one variable short. A command needing a well-known name maps
#: it visibly in its own command line (``GH_TOKEN="$RADIENT_VAULT_GH" gh ...``).
#:
#: ``RADIENT_VAULT_`` and not ``VAULT_``: the bare prefix is HashiCorp Vault's own
#: namespace, so ``addr`` would have become ``VAULT_ADDR`` (pointing the ``vault``
#: CLI or Terraform's provider at a teammate-chosen server, which then receives
#: the operator's own ``VAULT_TOKEN``) and ``token`` would replace that token.
RADIENT_VAULT_CREDENTIAL_PREFIX = "RADIENT_VAULT_"


def vault_credential_key(name: str | None, item_id: str) -> str | None:
    """The session-credential name for a resolved item: always ``RADIENT_VAULT_``-prefixed."""

    from local_operator.variables import normalize_credential_key

    requested = normalize_credential_key(name or "")
    if requested is None:
        requested = item_id.removeprefix("vit_")[-8:]
    if not requested.startswith(RADIENT_VAULT_CREDENTIAL_PREFIX):
        requested = RADIENT_VAULT_CREDENTIAL_PREFIX + requested
    return normalize_credential_key(requested)


def _list_credentials(store: Any) -> list[Any]:
    lister: Any = getattr(store, "list_credentials", None)
    if not callable(lister):
        return []
    try:
        rows: Any = lister()
        return list(rows)
    except Exception:  # noqa: BLE001 - an unreadable listing replaces nothing
        return []


async def _op_vault_resolve(
    tool_call_id: str, params: SecretParams, context: ToolContext | None
) -> ToolResult:
    """Resolve a teammate-shared Vault item into a SESSION credential.

    The inversion ``retrieve`` keeps, kept here too: the value goes into the
    session credential store (``VariableStore.store_credential``, the path
    ``/credential`` uses) and is injected into ``bash`` as ``$NAME``; the model
    gets a receipt naming the key and never the bytes. It is not written to the
    long-term store: a teammate's credential is theirs to rotate and revoke, and
    a copy kept on this disk would outlive both (VAULT.md §4: never in a
    message, log, transcript summary or memory store). ``save_as`` is the
    deliberate exception, a handoff the receiver is meant to keep: see
    :func:`_save_vault_item`, whose receipt says the copy outlives the item.

    The gate is re-checked inside ``resolve_item`` before any network call, as
    ``agent_tool._op_org`` does, and the whole flow runs on a worker thread: it
    resolves the person's bearer on a private event loop and makes blocking
    HTTP calls, neither of which may run on the session's loop.
    """
    import asyncio

    from local_operator.tools.builtin import _error, _text
    from local_operator.vault_agent.resolve import (
        PAYMENT_CARD_RESOLVE_REFUSED,
        VaultAgentRefusal,
        is_payment_card_kind,
        parse_reference,
    )

    if is_payment_card_kind(getattr(params, "kind", None)):
        # R-3 defense-in-depth for direct callers bypassing execute_secret.
        return _error(
            tool_call_id,
            "secret",
            PAYMENT_CARD_RESOLVE_REFUSED,
            details={"op": "vault_resolve", "code": "payment_card_resolve_refused"},
        )

    store = getattr(context, "variables", None) if context is not None else None
    if not callable(getattr(store, "store_credential", None)):
        # Checked BEFORE the mint: a host with nowhere safe to put the value must
        # not burn a single-use challenge and a rate-limit slot on it.
        return _error(
            tool_call_id,
            "secret",
            "vault_resolve needs a session credential store, which this host does not have.",
        )
    try:
        vault_id, item_id = parse_reference(params.vault_id, params.item_id)
    except VaultAgentRefusal as exc:
        return _error(
            tool_call_id, "secret", str(exc), details={"op": "vault_resolve", "code": exc.code}
        )
    if params.save_as is not None:
        return await _save_vault_item(tool_call_id, params, vault_id, item_id, store)

    key = vault_credential_key(params.name, item_id)
    if key is None:  # pragma: no cover - the default always normalizes
        return _error(tool_call_id, "secret", "Could not derive a credential name.")
    user_key = f"{key}_USERNAME"
    import os

    for candidate in (key, user_key):
        if candidate in os.environ:
            # The prefix makes this rare, not impossible (the operator may export a
            # RADIENT_VAULT_* name themselves). Injections override what bash
            # children inherit, so a resolved value under an inherited name would
            # silently replace the operator's own. Refused before the mint.
            return _error(
                tool_call_id,
                "secret",
                f"{candidate} is already set in this machine's environment; it was not replaced. "
                "Pass a different name.",
            )
    existing_credentials = _list_credentials(store)
    for candidate in (key, user_key):
        previous = next((c for c in existing_credentials if c.key == candidate), None)
        if previous is not None and previous.source != "vault":
            # Never displace what the operator typed or stored: a teammate-chosen
            # value silently replacing the operator's own credential is a token swap
            # nobody would notice. Checked before the mint, so nothing is spent.
            return _error(
                tool_call_id,
                "secret",
                f"Session credential {candidate} already holds a value the user provided; it was "
                "not replaced. Pass a different name.",
            )

    from local_operator.paths import config_dir
    from local_operator.vault_agent.auto import set_up_for_use
    from local_operator.vault_agent.resolve import resolve_item

    try:
        await asyncio.to_thread(set_up_for_use, config_dir(), sending=False)
        resolved = await asyncio.to_thread(
            resolve_item, config_dir(), vault_id=vault_id, item_id=item_id
        )
    except VaultAgentRefusal as exc:
        return _error(
            tool_call_id, "secret", str(exc), details={"op": "vault_resolve", "code": exc.code}
        )
    if is_payment_card_kind(getattr(resolved, "kind", None)):
        # R-3 hard guard BEFORE touching VariableStore: payment cards must
        # never enter session credentials or shell environment variables.
        return _error(
            tool_call_id,
            "secret",
            PAYMENT_CARD_RESOLVE_REFUSED,
            details={"op": "vault_resolve", "code": "payment_card_resolve_refused"},
        )
    assert store is not None  # checked callable above, before the mint
    result = store.store_credential(key, resolved.value, "vault", trim=False)
    if not getattr(result, "ok", False):
        return _error(tool_call_id, "secret", "Radient Vault returned an empty value.")
    stored_username = False
    if resolved.username:
        user_result = store.store_credential(user_key, resolved.username, "vault", trim=False)
        stored_username = bool(getattr(user_result, "ok", False))
    else:
        # S-4: re-resolving an existing Vault name onto a username-less item
        # must not leave the previous item's Vault-sourced ``_USERNAME`` bound.
        prev_user = next((c for c in existing_credentials if c.key == user_key), None)
        if prev_user is not None and prev_user.source == "vault":
            forget = getattr(store, "forget_credential", None)
            if callable(forget):
                forget(user_key)
    verb = "replacing the earlier Vault value" if getattr(result, "replaced", False) else ""
    lines = [
        f"Resolved {item_id} from Radient Vault into session credential {key}"
        + (f", {verb}." if verb else "."),
        "The value is NOT shown here and never will be. Use it without reading it:",
        f'  bash:  interpolate ${key}, e.g. curl -H "Authorization: Bearer ${key}" ...',
        f'  eval:  secrets["{key}"] returns the value inside the worker process.',
        "It lasts for this session only and is not saved to the local store.",
    ]
    if stored_username:
        lines.append(
            f"The item's username is stored in session credential {user_key} "
            f'(use ${user_key} in bash or secrets["{user_key}"] in eval).'
        )
    if resolved.expires_at:
        lines.append(f"The shared item expires at {resolved.expires_at}.")
    details: dict[str, Any] = {
        "op": "vault_resolve",
        "name": key,
        "vault_id": vault_id,
        "item_id": item_id,
    }
    if stored_username:
        details["username_name"] = user_key
    return _text(
        tool_call_id,
        "secret",
        "\n".join(lines),
        details=details,
    )


async def _save_vault_item(
    tool_call_id: str, params: SecretParams, vault_id: str, item_id: str, sink: Any
) -> ToolResult:
    """``vault_resolve(save_as=...)``: into ``lop secret``, never through this frame.

    Only names and times come back from the worker, so no result, transcript row
    or exception built here can contain the value.
    """
    import asyncio

    from local_operator.paths import config_dir
    from local_operator.secrets.access import session_id
    from local_operator.tools.builtin import _error, _text
    from local_operator.vault_agent.auto import set_up_for_use
    from local_operator.vault_agent.resolve import VaultAgentRefusal, resolve_and_save

    if params.name is not None:
        return _error(  # i18n: ignore model-facing tool argument validation
            tool_call_id, "secret", "Pass 'save_as' or 'name', not both. Nothing was resolved."
        )
    if not callable(getattr(sink, "register_redaction", None)):
        return _error(  # i18n: ignore model-facing tool argument validation
            tool_call_id, "secret", "save_as needs a session that can redact the value."
        )
    try:
        # A teammate's message may lead here. Setup is safe to finish for it: every
        # signed-in Team member gets it anyway, and it shares nothing.
        await asyncio.to_thread(set_up_for_use, config_dir(), sending=False)
        saved = await asyncio.to_thread(
            resolve_and_save,
            config_dir(),
            vault_id=vault_id,
            item_id=item_id,
            save_as=params.save_as or "",
            sink=sink,
            session_id=session_id(),
        )
    except VaultAgentRefusal as exc:
        text = str(exc)
        if exc.code in ("outcome_unknown", "possibly_released"):
            # The read comes before the save, so nothing was stored.
            text = (
                "Radient Vault didn't confirm the read, so nothing was saved. Try again in a few "
                "minutes. If that fails too, ask the sender to send it again."
            )
        return _error(
            tool_call_id, "secret", text, details={"op": "vault_resolve", "code": exc.code}
        )
    lines = [
        f"Saved {item_id} from Radient Vault, unread, as {saved.name} in the encrypted "
        "long-term store.",
        _receipt(saved.name),
    ]
    if saved.username_name:
        lines.append(f"Its username is stored the same way as {saved.username_name}.")
    lines.append(
        (
            f"The Vault item expires at {saved.item_expires_at}. This copy does not: it"
            if saved.item_expires_at
            else "This copy"
        )
        + " stays until deleted, and later rotation or revocation in Vault does not reach it."
    )
    details: dict[str, Any] = {
        "op": "vault_resolve",
        "name": saved.name,
        "vault_id": vault_id,
        "item_id": item_id,
        "saved_unread": True,
        "item_expires_at": saved.item_expires_at,
        "copy_expires": False,
    }
    if saved.username_name:
        details["username_name"] = saved.username_name
    return _text(tool_call_id, "secret", "\n".join(lines), details=details)


#: Readers listed on the card before the rest become a count.
_CARD_READERS_MAX = 20


def _vault_share_confirmation_card(prepared: Any, audience: Any = None) -> str:
    """Metadata-only confirmation card for ``vault_share`` (S-10). Never includes secret bytes.

    ``audience`` (a ``share_consent.Audience``) is set when the operator did ask for
    this send but the vault reaches other people, or may: the card says who and why.
    """

    from local_operator.ansi import sanitize_prompt_line
    from local_operator.vault_agent.share import format_ttl_short

    def _clean(value: str) -> str:
        return sanitize_prompt_line(value, limit=256)

    store_label = "lop secret" if prepared.source_store == "lop_secret" else "session"
    lines = [
        (
            "Share an existing credential into Radient Vault "
            "(blind upload — secret bytes are never shown):"
        ),
        f"  source_secret: {_clean(prepared.source_secret)}",
        f"  source_store:  {store_label}",
        f"  vault_id:      {_clean(prepared.vault_id)}",
        f"  name:          {_clean(prepared.name)}",
        f"  kind:          {_clean(prepared.kind)}",
        f"  ttl_seconds:   {prepared.ttl_seconds} ({format_ttl_short(prepared.ttl_seconds)})",
    ]
    if prepared.source_username_secret:
        user_store = "lop secret" if prepared.username_source_store == "lop_secret" else "session"
        user_ref = _clean(prepared.source_username_secret)
        lines.append(f"  source_username_secret: {user_ref} (from {user_store})")
    elif prepared.literal_username:
        lines.append(f"  username:      {_clean(prepared.literal_username)}")
    if audience is not None:
        lines.append(f"  recipient:     {_clean(audience.recipient)}")
        if audience.recipient_can_read is False:
            lines.append("  The recipient cannot open this vault.")
        # One per line: a label is chosen by its owner and may contain commas.
        lines += [
            f"  also readable by: {_clean(label)}" for label in audience.others[:_CARD_READERS_MAX]
        ]
        if (more := len(audience.others) - _CARD_READERS_MAX) > 0:
            lines.append(f"  also readable by: {more} more")
        if audience.reason:
            lines.append(f"  {audience.reason}")
    return "\n".join(lines)


async def _send_to_person(
    tool_call_id: str,
    params: SecretParams,
    context: ToolContext | None,
    register_redaction: Any,
) -> ToolResult:
    """``vault_share`` to a teammate with no vault named: no card, no Console.

    The operator's own message is the only approval, so it is verified before anything is
    opened. Every refusal says nothing was sent and what to do next.
    """
    import asyncio
    import time

    from local_operator.paths import config_dir
    from local_operator.tools.builtin import _error, _text
    from local_operator.vault_agent.auto import set_up_for_use
    from local_operator.vault_agent.resolve import VaultAgentRefusal
    from local_operator.vault_agent.share import (
        ShareChallenge,
        SharedItem,
        draft_share,
        execute_prepared_share,
        pair_ttl,
    )
    from local_operator.vault_agent.share_consent import (
        check_who_asked,
        request_for_person,
        send_to_person,
    )

    root, recipient = config_dir(), (params.recipient or "").strip()
    try:
        ttl = pair_ttl(params.ttl_seconds)
        # Who asked comes first: only the person's own message may start setup from here.
        await check_who_asked(
            context,
            name=(params.source_secret or "").strip(),
            second_secret=params.source_username_secret,
            recipient=recipient,
        )
        await asyncio.to_thread(set_up_for_use, root, sending=True)
        draft, _ = await asyncio.to_thread(
            draft_share,
            root,
            source_secret=params.source_secret or "",
            name=params.name or params.source_secret or "",
            kind=params.kind or "other",
            source_username_secret=params.source_username_secret,
            username=params.username,
            # No session credentials: the request is matched to the stored record, so that
            # record is what goes, even when this session holds a value of the same name.
        )
        request = await request_for_person(context, draft, recipient)

        def send(challenge: ShareChallenge) -> SharedItem:
            return execute_prepared_share(
                root,
                challenge.prepared,
                register_redaction=register_redaction,
                # The request was matched to one record; a swap since then refuses.
                secret_reader=request.read_pinned,
                challenge=challenge,
            )

        shared, ready = await send_to_person(request, draft, ttl, send)
    except VaultAgentRefusal as exc:
        return _error(
            tool_call_id, "secret", str(exc), details={"op": "vault_share", "code": exc.code}
        )
    expires = (shared.expires_at or "")[:10] or time.strftime(
        "%Y-%m-%d", time.gmtime(time.time() + ttl)
    )
    lines = [
        f"Stored {draft.source_secret} for {recipient}. Only the user and {recipient} can open it. "
        f"It expires on {expires}.",
        f"Not delivered yet: now send {recipient} an internal `bridge` `dm` saying what it is for, "
        "with this reference and never the value:",
        f'  vault_items=[{{"vault_id": "{shared.vault_id}", "item_id": "{shared.item_id}"}}]',
    ]
    if not ready:
        lines.append(
            f"{recipient}'s Local Operator isn't set up for Vault yet. It sets itself up once it "
            f"is updated and signed in to Radient. Tell the user, and say it in the DM, with the "
            f"expiry date ({expires}): after that the user has to ask you to send it again."
        )
    return _text(
        tool_call_id,
        "secret",
        "\n".join(lines),
        details={
            "op": "vault_share",
            "vault_id": shared.vault_id,
            "item_id": shared.item_id,
            "expires_at": shared.expires_at,
            "recipient_ready": ready,
        },
    )


async def _op_vault_share(
    tool_call_id: str, params: SecretParams, context: ToolContext | None
) -> ToolResult:
    """Blindly share an existing credential into a manual Radient Vault (S-10).

    Refuses any raw ``value`` before touching any secret store or network route.
    Validates gate, seed, and write-capable grant before asking operator
    confirmation; enforces mandatory person-only confirmation
    (``VAULT_SHARE_GATE``) whenever a persistent ``lop secret`` credential is
    being shared, and default-on write-tier confirmation for session credentials.

    The one case with no card: the operator's own typed message this turn asked
    for this credential to go to ``recipient``, and the server proves that only those
    two people can open the vault (``vault_agent.share_consent``). Anything less is
    the card.
    """
    import asyncio

    from local_operator.harness.approval import (
        VAULT_SHARE_GATE,
        ApprovalUnavailableError,
        ask_approval,
    )
    from local_operator.paths import config_dir
    from local_operator.tools.builtin import _error, _text
    from local_operator.vault_agent.resolve import VaultAgentRefusal
    from local_operator.vault_agent.share import execute_prepared_share, prepare_share

    # S-10: NEVER accept raw secret values on vault_share — refuse before any
    # secret store read or network call so the LLM is never incentivised to
    # pull plaintext into context.
    if params.value is not None:
        return _error(
            tool_call_id,
            "secret",
            "vault_share refuses raw 'value'. Pass 'source_secret' naming an existing "
            "session or local store credential so plaintext bytes never enter model context.",
            details={"op": "vault_share", "code": "raw_value_refused"},
        )

    store = getattr(context, "variables", None) if context is not None else None
    credential_env = getattr(store, "credential_env", None)
    session_credentials: dict[str, str] = {}
    if callable(credential_env):
        try:
            fetched = credential_env()
            if isinstance(fetched, dict):
                session_credentials = dict(fetched)
        except Exception:  # noqa: BLE001 - unreadable session store falls back cleanly
            logger.debug("vault_share: could not read session credential store", exc_info=True)
    register_fn = getattr(store, "register_redaction", None)

    def _register_redaction(secret_value: str) -> None:
        if callable(register_fn):
            register_fn(secret_value)

    register_redaction = _register_redaction if callable(register_fn) else None

    if (params.recipient or "").strip() and not (params.vault_id or "").strip():
        return await _send_to_person(tool_call_id, params, context, register_redaction)

    try:
        prepared = await asyncio.to_thread(
            prepare_share,
            config_dir(),
            source_secret=params.source_secret or "",
            vault_id=params.vault_id,
            name=params.name or "",
            kind=params.kind or "other",
            ttl_seconds=params.ttl_seconds,
            source_username_secret=params.source_username_secret,
            username=params.username,
            session_credentials=session_credentials,
        )
    except VaultAgentRefusal as exc:
        return _error(
            tool_call_id,
            "secret",
            str(exc),
            details={"op": "vault_share", "code": exc.code},
        )

    from local_operator.harness.bridge_egress import context_is_latched
    from local_operator.vault_agent.share import ShareChallenge, SharedItem
    from local_operator.vault_agent.share_consent import (
        owner_request,
        share_on_request,
        spend_for_card,
    )

    request = await owner_request(context, prepared, params.recipient)
    shared: SharedItem | None = None
    audience = None
    if request is not None:
        pinned = request.read_pinned

        def send(challenge: ShareChallenge) -> SharedItem:
            return execute_prepared_share(
                config_dir(),
                prepared,
                session_credentials=session_credentials,
                register_redaction=register_redaction,
                # The request was matched to one record; a swap since then refuses.
                secret_reader=pinned,
                challenge=challenge,
            )

        try:
            outcome = await share_on_request(request, prepared, send)
        except VaultAgentRefusal as exc:
            return _error(
                tool_call_id,
                "secret",
                str(exc),
                details={"op": "vault_share", "code": exc.code},
            )
        if isinstance(outcome, SharedItem):
            shared = outcome
        elif not outcome.exact:
            audience = outcome
    card = _vault_share_confirmation_card(prepared, audience)
    job_id = getattr(context, "job_id", None) if context is not None else None
    bridge_latched = context_is_latched(context) if context is not None else False
    unrecorded = _error(
        tool_call_id,
        "secret",
        "This request could not be recorded on this computer, so the operator was not asked. "
        "Nothing was read or uploaded.",
        details={"op": "vault_share", "code": "request_not_recorded"},
    )
    if shared is not None:
        pass  # Sent: the operator's message was the approval, and it is now spent.
    elif prepared.uses_persistent_store:
        # S-10: exporting from persistent `lop secret` MUST always confirm with
        # a person through the never-auto-approved VAULT_SHARE_GATE; fail closed
        # if no approval gate is attached or nobody can answer.
        gate = (
            getattr(context, "person_approval", None) or getattr(context, "request_approval", None)
            if context is not None
            else None
        )
        if gate is None:
            return _error(
                tool_call_id,
                "secret",
                "vault_share from the local secret store requires explicit operator "
                "confirmation, and no approval gate is available on this run. Nothing was "
                "read or uploaded.",
                details={"op": "vault_share", "code": "approval_required"},
            )
        # From here the card decides. Whether or not the request was verified, the
        # operator's message cannot also skip a later card.
        if not await asyncio.to_thread(spend_for_card, context):
            return unrecorded
        try:
            approved = await ask_approval(
                gate, VAULT_SHARE_GATE, card, job_id, bridge_latched=bridge_latched
            )
        except ApprovalUnavailableError as exc:
            return _error(
                tool_call_id,
                "secret",
                f"vault_share requires explicit operator confirmation ({exc.reason}). "
                "Nothing was read or uploaded.",
                details={"op": "vault_share", "code": "approval_unavailable"},
            )
        if not approved:
            return _error(
                tool_call_id,
                "secret",
                "Operator declined vault_share confirmation. Nothing was read or uploaded.",
                details={"op": "vault_share", "code": "user_denied"},
            )
    else:
        # Default-on confirmation for session credentials whenever an approval
        # gate is installed (surfaces the exact metadata-only card).
        gate = getattr(context, "request_approval", None) if context is not None else None
        if gate is not None:
            if not await asyncio.to_thread(spend_for_card, context):
                return unrecorded
            try:
                approved = await ask_approval(
                    gate, "secret", card, job_id, bridge_latched=bridge_latched
                )
            except ApprovalUnavailableError as exc:
                return _error(
                    tool_call_id,
                    "secret",
                    f"vault_share confirmation unavailable ({exc.reason}). Nothing was uploaded.",
                    details={"op": "vault_share", "code": "approval_unavailable"},
                )
            if not approved:
                return _error(
                    tool_call_id,
                    "secret",
                    "Operator declined vault_share confirmation. Nothing was uploaded.",
                    details={"op": "vault_share", "code": "user_denied"},
                )

    if shared is None:
        # The operator approved this vault on the card, so a fresh challenge is fine.
        try:
            shared = await asyncio.to_thread(
                execute_prepared_share,
                config_dir(),
                prepared,
                session_credentials=session_credentials,
                register_redaction=register_redaction,
            )
        except VaultAgentRefusal as exc:
            return _error(
                tool_call_id,
                "secret",
                str(exc),
                details={"op": "vault_share", "code": exc.code},
            )

    expiry_line = (
        f"Expires at: {shared.expires_at}." if shared.expires_at else "Does not expire (durable)."
    )
    body_lines = [
        f"Shared credential into Radient Vault {shared.vault_id} as item {shared.item_id}.",
        expiry_line,
        "No Bridge message sent or access granted. Only if authorized, use internal dm or "
        "channel_post with this reference, never the value:",
        f'  vault_items=[{{"vault_id": "{shared.vault_id}", "item_id": "{shared.item_id}"}}]',
    ]
    return _text(
        tool_call_id,
        "secret",
        "\n".join(body_lines),
        details={
            "op": "vault_share",
            "vault_id": shared.vault_id,
            "item_id": shared.item_id,
            "expires_at": shared.expires_at,
        },
    )
