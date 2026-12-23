"""Explicit desktop lifecycle operations through the canonical session runtime."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Annotated, Any, Literal, get_args

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr, StrictBool, model_validator

from local_operator.harness.types import Message
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.mcp.catalog import public_server_config
from local_operator.mcp.credentials import MCPCredentials
from local_operator.mcp.desktop import MCPControl, refusal_detail
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_sessions import (
    Input,
    RequestID,
    errors,
    host,
    receipts,
    reply,
)
from local_operator.server.utils.desktop_sessions import DesktopSessionBridge, facade_of
from local_operator.session.errors import (
    LEGACY_ASIDE_ADOPT_BUSY,
    AsideAdoptRefused,
    AsideEmptyAnswer,
    AsideUnanswered,
)
from local_operator.session.variable_ops import RefusalCode, VariableType, refusal_for

router = APIRouter(tags=["Desktop lifecycle"], dependencies=[Depends(require_desktop)])


class Result(BaseModel):
    data: dict[str, Any]
    replayed: bool = False


class Credential(Input):
    action: Literal["list", "store", "forget"]
    key: str = Field(default="", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=128)
    value: SecretStr | None = None
    confirmed: StrictBool = False

    @model_validator(mode="after")
    def shape(self):
        if self.action != "list" and not self.key:
            raise ValueError("Choose a credential name")
        if self.action == "store" and (
            self.value is None or not 0 < len(self.value.get_secret_value()) <= 32768
        ):
            raise ValueError("Enter a non-empty secret of at most 32768 characters")
        if self.action == "forget" and not self.confirmed:
            raise ValueError("Confirm removal of this credential")
        if self.action != "store" and self.value is not None:
            raise ValueError("Only storage accepts a secret")
        return self


class SideRequest(Input):
    request_id: RequestID


class Fork(Input):
    """Where a fork's copy stops, and the optional first turn it carries.

    ``next_safe`` is the historical form: the child takes the whole committed
    conversation and the runtime waits for a turn boundary if one is running.
    ``at_entry`` names a transcript entry (a message the client is showing) and
    the child stops there — the committed, paired prefix at-or-before it, with
    every later conversation row absent. A named point is already committed, so
    that form never waits for a boundary.

    The two fields are validated together so an ``at_entry`` request can never
    arrive without its target: without that, ``at_entry`` would silently fall
    back to a whole-conversation fork, the one failure shape that hands the
    caller MORE history than it asked for. A blank (or whitespace-only) id is
    treated exactly like an absent one, since it names nothing either.
    """

    request_id: RequestID
    message: str = Field(default="", max_length=200_000)
    boundary: Literal["next_safe", "at_entry"] = "next_safe"
    #: The entry the cut lands at-or-before. Bounded rather than patterned:
    #: entry ids are minted in more than one shape here (turn messages, custom
    #: rows), and ``has_entry`` — not a regex — is what decides whether one is
    #: real. Existence is checked against the conversation, so a foreign id is a
    #: refusal, never a fork of the wrong history.
    entry_id: str | None = Field(default=None, max_length=128)
    #: Whether the child inherits the desktop UI's auto-tag intent. Added for
    #: LOH-11 V2-3 with a default of false, which is the whole backward-compat
    #: contract in this direction: an older client that never sends the key
    #: forks exactly as it did before, and only a core that advertises
    #: ``features.session_tags_auto_tag`` may be sent it at all — ``Input``
    #: forbids unknown keys, so a newer client must ask the capability before
    #: it sends one (see ``server/features.py``).
    auto_tag: StrictBool = False

    @model_validator(mode="after")
    def target_matches_boundary(self):
        if self.boundary == "at_entry":
            # A BLANK id names nothing, so it is the same request as an absent
            # one — and that must not silently become a whole-conversation fork,
            # which is why it is a 422 here rather than a fallback (the internal
            # decoder refuses it too, for the callers that skip this model).
            if self.entry_id is None or not self.entry_id.strip():
                raise ValueError("Choose the message to fork from")
            return self
        if self.entry_id is not None and not self.entry_id.strip():
            # Normalised to ABSENT, so "a blank id names nothing" is true in one
            # place: the payload this route builds, the receipt key and the
            # runtime's decoder all then see the absent target they expect,
            # rather than a blank the decoder would have to refuse.
            self.entry_id = None
            return self
        if self.entry_id is not None:
            raise ValueError("Forking from a message needs boundary 'at_entry'")
        return self


class Stop(Input):
    request_id: RequestID
    targets: list[Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")]] = Field(
        min_length=1, max_length=100
    )
    confirmed: StrictBool

    @model_validator(mode="after")
    def confirmation(self):
        if not self.confirmed:
            raise ValueError("Confirm the selected session stops")
        return self


class AsideInput(Input):
    request_id: RequestID
    text: str = Field(min_length=1, max_length=32768)
    aside_id: str | None = Field(default=None, pattern=r"^[a-f0-9-]{36}$")
    #: The events-stream subscription this ask is made from, so its streamed
    #: answer is delivered to THAT viewer and to nobody else. Optional, and its
    #: ABSENCE MEANS NOTHING IS STREAMED (see the route below), never "stream to
    #: everyone": an off-record aside broadcast to the session's other windows
    #: is the leak this field exists to close, and the POST's ``text`` already
    #: settles the answer for a caller that named no subscription. The pattern
    #: is the one the ``open`` frame mints and the events route validates
    #: (``^[a-f0-9]{32}$``, ``desktop_sessions.py``), so a malformed id is a 422
    #: from this body rather than a silent no-op.
    #:
    #: RELEASE SKEW, and it points the OPPOSITE way from ``aside_instruction``
    #: one hop over: this field is accepted only by a daemon built from the
    #: change that added it. ``Input`` (``extra="forbid"``,
    #: ``desktop_sessions.py``) is repo-wide, so an OLDER daemon answers **422**
    #: to any body carrying the key — a refused request, not a degraded stream —
    #: and the CLIENT is therefore what must not send it there. The companion
    #: app change does that with a retry that drops the field, which is why the
    #: field's ABSENCE has to keep working exactly as it did before the field
    #: existed: the aside still runs, the POST still returns the answer, and no
    #: frames are published (``test_an_ask_that_names_no_subscription_publishes_nothing``,
    #: ``docs/DESKTOP_CONTROLS.md``). Do NOT relax the prohibition here: an
    #: ``extra="ignore"`` on this model would trade the whole plane's unknown-key
    #: detection for one route's compatibility, and the fix belongs on the client.
    subscription_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class Adopt(Input):
    request_id: RequestID
    confirmed: StrictBool


class VariableCreate(Input):
    """A new code-memory variable. ``type`` comes from the ONE shared table.

    ``key`` is a free string here rather than a validated path segment: the same
    name has to be refused by the SAME two sentences (``reserved_name``,
    ``invalid_value``) whether it arrives in a body or in a URL, and a pydantic
    pattern would answer 422 for one surface and 409 with a code for the other.
    The generous ``max_length`` above the table's own cap keeps both in one path.
    """

    key: str = Field(default="", max_length=4096)
    # Deliberately NOT capped at the table's MAX_VALUE_CHARS: a value that is too
    # long is a refusal the panel must toast with its own code (409 ``too_large``),
    # and a pydantic cap would turn it into a 422 the renderer cannot map.
    value: str = Field(default="", max_length=200_000)
    type: VariableType


class VariableUpdate(Input):
    """The mutable half of a variable; the key is the path segment."""

    value: str = Field(default="", max_length=200_000)
    type: VariableType


#: A session with no runtime has never had an interpreter, and one whose
#: interpreter was released has none now; the panel's sentence is the same for
#: both ("no code memory yet"), which is why the read answers this WITHOUT
#: engaging anything. Never spawns a runtime: reading a panel must not start a
#: process, and `_spawn` needs a turn's ``ToolContext`` anyway.
_COLD_VARIABLES: dict[str, Any] = {
    "state": "observed",
    "runtime": "absent",
    "kernel": "absent",
    "variables": [],
    "truncated": False,
}


def refuse_variables(code: str, message: str = "") -> None:
    """Raise the refusal envelope the renderer's ``desktopResult`` lifts.

    ``not_found`` is a 404 and every other code a 409: a missing variable is an
    address that does not exist, while the rest are addresses that do exist and
    cannot be acted on right now (no kernel, one busy, a reserved name, a value
    the type cannot hold). The MESSAGE is taken from the shared table unless the
    OWNER supplied one — the owner sees the namespace and can be more specific,
    and the worker's sentences never quote the submitted value by construction
    (see ``session/variable_ops.py``).
    """
    refusal = refusal_for(code)
    if message and code in get_args(RefusalCode):
        refusal = {**refusal, "message": message}
    raise HTTPException(
        404 if refusal["code"] == "not_found" else 409,
        {"code": refusal["code"], "message": refusal["message"]},
    )


def read_variables(answer: dict[str, Any]) -> dict[str, Any]:
    """Map an owner's read answer onto the frozen panel states.

    ``busy`` and ``unsupported`` carry NO ``variables`` key, and that is the
    point of the model: a consumer cannot render "Nothing stored yet" over a
    namespace nobody read. ``variables: []`` means observed and empty, never
    unknown — so the refusals are mapped one cause at a time rather than folded
    into one state: ``no_kernel`` losing a race with a disposing kernel is an
    observed/absent reading, ``changed_under_read`` is the retryable state the
    panel already has (a half-old list never gets answered as a snapshot), and
    anything else is a cause this build cannot report as a READING at all —
    painted ``busy`` it would sit on the "reading…" affordance forever, so it
    takes the terminal state instead.
    """
    state = answer.get("state")
    if state in ("busy", "unsupported"):
        return {"state": state}
    if not answer.get("ok"):
        code = str(answer.get("code") or "")
        if code == "no_kernel":
            return {**_COLD_VARIABLES, "runtime": "running"}
        if code == "changed_under_read":
            return {"state": "busy"}
        return {"state": "unsupported"}
    return {
        "state": "observed",
        "runtime": "running",
        # The owner reports whether an interpreter is resident AT THE MOMENT it
        # answered: a kernel reaped between the cold check and this verb is
        # "absent" with the runtime still running, and that is the panel's other
        # sentence ("the interpreter was released after sitting idle").
        "kernel": "absent" if answer.get("kernel") == "absent" else "resident",
        "variables": list(answer.get("variables") or []),
        "truncated": bool(answer.get("truncated")),
    }


@dataclass
class Aside:
    session_id: str
    turns: list[Message]
    created: float
    adopted: bool = False
    running: bool = True


def asides(request: Request) -> dict[str, Aside]:
    values = getattr(request.app.state, "desktop_asides", None)
    if values is None:
        values = {}
        request.app.state.desktop_asides = values
    # Off-record exchanges have no durable journal. A restart/expiry closes the
    # panel rather than silently promoting its private content into history.
    for key, value in list(values.items()):
        if time.monotonic() - value.created > 3600:
            del values[key]
    return values


@router.get("/v1/desktop/sessions/{session_id}/mcp", response_model=CRUDResponse[Result])
async def mcp_status(session_id: str, request: Request):
    # READ: the cold branch below is a COMPLETE answer (the on-disk config set for
    # the session's cwd), so this GET must not be refused because a live owner is
    # slow — that is the reported asymmetry surviving on the MCP row, where the
    # same session answered 200 with no owner at all and 503 with a silent one.
    # The live branch is untouched: a bound owner still answers from its own
    # runtime.
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        assert bridge.remote is not None
        if bridge.remote.is_cold:
            from local_operator.mcp.config import (
                load_all_mcp_configs,
                owned_scope_for_source,
            )

            cwd = bridge.remote.frontend_state.cwd
            configs, sources = load_all_mcp_configs(cwd)
            return reply(
                {
                    "data": {
                        "servers": [
                            {
                                "name": name,
                                "source": str(sources.get(name)),
                                "owned_scope": owned_scope_for_source(sources.get(name), cwd),
                                "status": "cold",
                                **public_server_config(cfg),
                            }
                            for name, cfg in configs.items()
                        ],
                        "operations": [],
                        "cold": True,
                    }
                }
            )
        result = await bridge.remote.route_shared_slash(
            "desktop_mcp", MCPControl(action="list").model_dump_json()
        )
        return reply({"data": result["data"]})


@router.post("/v1/desktop/sessions/{session_id}/mcp", response_model=CRUDResponse[Result])
async def mcp_control(session_id: str, body: MCPControl, request: Request):
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        await bridge.remote.bind_runtime()
        result = await bridge.remote.route_shared_slash("desktop_mcp", body.model_dump_json())
        if result.get("kind") == "error":
            # ``{code, message}`` rather than one fixed sentence: the owner now
            # names WHICH refusal (exists, not_owned, mcp_starting, ...), and
            # an owner from before that answers ``mcp_control_refused``, which
            # maps to the old generic copy. Never the owner's exception text.
            data = result.get("data")
            raise HTTPException(
                409, refusal_detail(data.get("code") if isinstance(data, dict) else None)
            )
        return reply({"data": result["data"]})


@router.post(
    "/v1/desktop/sessions/{session_id}/mcp/credentials", response_model=CRUDResponse[Result]
)
async def mcp_credentials(session_id: str, body: MCPCredentials, request: Request):
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        await bridge.remote.bind_runtime()
        # Dedicated owner RPC; no command journal, request receipts, or session
        # credential promotion (which injects into every child environment).
        result = await bridge.remote.mcp_credentials_op(
            {
                "name": body.name,
                "values": {key: value.get_secret_value() for key, value in body.values.items()},
                "confirmed_replace": body.confirmed_replace,
            }
        )
        return reply({"data": result})


@router.post("/v1/desktop/sessions/{session_id}/credentials", response_model=CRUDResponse[Result])
async def credential(session_id: str, body: Credential, request: Request):
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        await bridge.remote.bind_runtime()
        # Never enter the command receipt journal, transcript, or slash args.
        result = await bridge.remote.credential_op(
            body.action, body.key, body.value.get_secret_value() if body.value else ""
        )
        if not result.get("ok"):
            raise HTTPException(409, _wd.credential_operation_failed().envelope())
        return reply({"data": result})


@router.get(
    "/v1/desktop/sessions/{session_id}/variables",
    response_model=CRUDResponse[Result],
)
async def variables(session_id: str, request: Request):
    """A session's live code memory, addressed by SESSION id.

    The legacy ``/v1/agents/{id}/execution-variables`` route is keyed by
    agent-directory UUIDs and answered 404 for every canonical session id, which
    is why this surface exists. This one reads the answer off the session's own
    runtime — the only place the namespace exists — and a cold session is read
    WITHOUT engaging one. It is therefore a READ in the route sense too: the
    durable answer exists whether or not an owner is answering, so a silent owner
    must not turn this GET into a 503. The three MUTATIONS beside it stay on the
    control envelope: none can be served without an owner, and a refusal one of
    them did make has to say so.
    """
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        assert bridge.remote is not None
        if bridge.remote.is_cold:
            # THE COLD PAYLOAD DEPENDS ON WHY IT IS COLD, because ``variables: []``
            # means "observed and empty, never unknown" (see ``read_variables``
            # above). ``no-runtime`` is the genuine absent case and keeps that
            # reading: no pid holds the lease, so there is no namespace to read
            # and the panel's "no code memory yet" is true. A ``owner-silent`` or
            # ``owner-leaving`` facade is the opposite claim — a runtime holds the
            # lease and simply did not answer — and answering the observed/empty
            # payload there renders "Nothing stored yet" over a namespace nobody
            # read, which is the same false "no runtime" statement this read mode
            # exists to remove (review round 2, MINOR-2). ``busy`` is the retryable
            # state the panel already renders for a namespace it could not read;
            # it carries no ``variables`` key precisely so nothing can render it
            # as empty.
            if bridge.remote.cold_reason in ("owner-silent", "owner-leaving"):
                return reply({"data": {"state": "busy"}})
            return reply({"data": dict(_COLD_VARIABLES)})
        answer = await bridge.remote.variables_op("list")
        return reply({"data": read_variables(answer)})


@router.post(
    "/v1/desktop/sessions/{session_id}/variables",
    response_model=CRUDResponse[Result],
)
async def create_variable(session_id: str, body: VariableCreate, request: Request):
    """Create a variable in the session's live interpreter namespace."""
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        if bridge.remote.is_cold:
            # Mutations never spawn a runtime and never spawn a kernel: a panel
            # editing "no code memory yet" would be starting a process to hold a
            # value in a namespace no cell has ever run in.
            refuse_variables("runtime_cold")
        answer = await bridge.remote.variables_op("set", body.key, body.value, body.type)
        if not answer.get("ok"):
            refuse_variables(str(answer.get("code") or ""), str(answer.get("message") or ""))
        return reply({"data": {"state": "ok", "variable": dict(answer.get("variable") or {})}})


@router.patch(
    "/v1/desktop/sessions/{session_id}/variables/{key}",
    response_model=CRUDResponse[Result],
)
async def update_variable(session_id: str, key: str, body: VariableUpdate, request: Request):
    """Replace an existing variable's value, refusing when no such key is stored."""
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        if bridge.remote.is_cold:
            refuse_variables("runtime_cold")
        answer = await bridge.remote.variables_op("update", key, body.value, body.type)
        if not answer.get("ok"):
            refuse_variables(str(answer.get("code") or ""), str(answer.get("message") or ""))
        return reply({"data": {"state": "ok", "variable": dict(answer.get("variable") or {})}})


@router.delete(
    "/v1/desktop/sessions/{session_id}/variables/{key}",
    response_model=CRUDResponse[Result],
)
async def delete_variable(session_id: str, key: str, request: Request):
    """Remove one variable from the session's live interpreter namespace."""
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        if bridge.remote.is_cold:
            refuse_variables("runtime_cold")
        answer = await bridge.remote.variables_op("delete", key)
        if not answer.get("ok"):
            refuse_variables(str(answer.get("code") or ""), str(answer.get("message") or ""))
        return reply({"data": {"state": "ok"}})


@router.get(
    "/v1/desktop/sessions/{session_id}/side-conversations", response_model=CRUDResponse[Result]
)
async def side_conversations(session_id: str, request: Request):
    from local_operator.session.side_conversations import list_branches

    async with errors(request), host(request).session(session_id, read=True) as bridge:
        if getattr(bridge, "remote_row", None) is not None:
            raise HTTPException(409, _wd.side_conversation_unavailable().envelope())
        rows = await asyncio.to_thread(list_branches, host(request).root, session_id)
        return reply({"data": {"branches": rows}})


async def _side_operation(
    session_id: str,
    body: SideRequest,
    request: Request,
    *,
    bridge: DesktopSessionBridge,
    operation: Literal["snapshot", "promote"],
):
    # Each endpoint owns its bridge lease so the retirement inventory can
    # verify every route that must refuse before claiming a receipt.
    async def execute():
        if getattr(bridge, "remote_row", None) is not None:
            raise HTTPException(409, _wd.side_conversation_unavailable().envelope())
        assert bridge.remote is not None
        await bridge.remote.bind_runtime()
        result = await bridge.remote.route_shared_slash("desktop_side_" + operation, "")
        data = result.get("data") if isinstance(result, dict) else None
        expected = "side_snapshot" if operation == "snapshot" else "side_promoted"
        if (
            not isinstance(data, dict)
            or data.get("type") != expected
            or not data.get("session_id")
            or (operation == "snapshot" and data.get("parent_id") != session_id)
            or (operation == "snapshot" and data["session_id"] == session_id)
            or (operation == "promote" and data["session_id"] != session_id)
        ):
            raise HTTPException(409, _wd.side_conversation_unavailable().envelope())
        return {"data": data}

    return reply(
        await receipts(request).run(
            f"{session_id}:side:{operation}:{body.request_id}", body.model_dump(), execute
        )
    )


@router.post(
    "/v1/desktop/sessions/{session_id}/side-conversations", response_model=CRUDResponse[Result]
)
async def create_side_conversation(session_id: str, body: SideRequest, request: Request):
    # Admission stays on the child's existing /messages route. A failed first
    # send is retryable there, never by forking a second child.
    async with errors(request), host(request).session(session_id) as bridge:
        return await _side_operation(session_id, body, request, bridge=bridge, operation="snapshot")


@router.post(
    "/v1/desktop/sessions/{session_id}/side-conversations/promote",
    response_model=CRUDResponse[Result],
)
async def promote_side_conversation(session_id: str, body: SideRequest, request: Request):
    async with errors(request), host(request).session(session_id) as bridge:
        return await _side_operation(session_id, body, request, bridge=bridge, operation="promote")


@router.post("/v1/desktop/sessions/{session_id}/fork", response_model=CRUDResponse[Result])
async def fork(session_id: str, body: Fork, request: Request):
    async with errors(request), host(request).session(session_id) as bridge:

        async def execute():
            assert bridge.remote is not None
            await bridge.remote.bind_runtime()
            # The cut point rides the routed-slash payload, because that seam
            # carries strings: a JSON object in the args slot, the same way
            # ``/checkpoints_warm``, ``/wake`` and ``/monitor`` carry theirs from
            # this plane. Absent (``""``) is exactly the old call, so a caller
            # that names no target is wire- and behaviour-identical.
            payload = json.dumps({"entry_id": body.entry_id}) if body.entry_id else ""
            result = await bridge.remote.route_shared_slash("fork", payload)
            child_id = result["data"]["session_id"]
            # ``remote_row`` is the peer marker on the bridge (see
            # ``DesktopSessionBridge``): a fork of a peer-held conversation runs
            # on the peer, and its child id names a directory THIS device does
            # not own. Writing the sidecar here could only target a same-named
            # local session — the one way this route could auto-tag the wrong
            # conversation — so a peer fork records nothing.
            if body.auto_tag and getattr(bridge, "remote_row", None) is None:
                # Imported HERE, like the desktop tag routes' own store import:
                # the naming graph (which ``auto_tag`` pulls in) stays off the
                # server's boot path, and this branch runs only for the clients
                # that asked for the feature. The sidecar is written HERE rather
                # than by the runtime that forked because this route is the only
                # place that knows the human enabled auto-tagging on this
                # request. It records the child's fork-time revision, which is
                # the eligibility snapshot the naming write is later conditioned
                # on; it never raises, so a successful fork cannot become an
                # error response merely because the marker could not be written.
                from local_operator.session import auto_tag

                await asyncio.to_thread(auto_tag.record_fork, host(request).root, child_id)
            data: dict[str, Any] = {
                "session_id": child_id,
                "parent_id": session_id,
                "boundary": body.boundary,
            }
            # Where the copy ACTUALLY stopped, present only for a cut: equal to
            # the requested ``entry_id`` unless the safe cut landed at-or-before
            # an unfinished tool batch, which is the one case the child's first
            # request cannot start at the row the caller pointed at. Additive, so
            # a client that does not read it is unaffected; the UI half can say
            # "started one message earlier" rather than cut somewhere silently.
            landed = result["data"].get("cut_entry_id")
            if landed:
                data["cut_entry_id"] = landed
            if body.message.strip():
                async with host(request).session(child_id) as child:
                    assert child.remote is not None
                    detail, duplicate = await child.remote.admit_prompt(
                        body.message, command_id=body.request_id, images=[]
                    )
                    data["admission"] = {
                        "status": "admitted",
                        "detail": detail,
                        "duplicate": duplicate,
                    }
            return {"data": data}

        return reply(
            await receipts(request).run(
                session_id + ":fork:" + body.request_id, body.model_dump(), execute
            )
        )


@router.post("/v1/desktop/stop", response_model=CRUDResponse[Result])
async def stop(body: Stop, request: Request):
    async def execute():
        # Resolve every target before stopping any. A stale picker selection
        # must not produce a half-applied batch merely because its bad row was last.
        for target in dict.fromkeys(body.targets):
            async with errors(request), host(request).session(target):
                pass
        rows = []
        for target in dict.fromkeys(body.targets):
            async with errors(request), host(request).session(target) as bridge:
                assert bridge.remote is not None
                # A stop never engages a cold runtime merely to shut it down.
                if bridge.remote.is_cold:
                    rows.append({"session_id": target, "status": "already_stopped"})
                else:
                    detail = await bridge.remote.request_stop()
                    rows.append(
                        {"session_id": target, "status": "stop_requested", "detail": detail}
                    )
        return {"data": {"sessions": rows}}

    async with errors(request):
        # THE ORDERING ASK, distinct from the door below and the reason it is a
        # SECOND call rather than a redundant one: this handler claims a durable
        # receipt (`receipts(request).run`) BEFORE `execute` takes a bridge, and a
        # claimed receipt whose operation never ran is INDETERMINATE for the
        # client's retry (`DesktopReceipts._claim`, `retry_safe=False` —
        # "reconcile session state before issuing a new request"), against a config
        # dir the successor SHARES. A latched daemon that answered the typed
        # `503 daemon-retiring` only after claiming the receipt would leave the
        # client unable to do what that answer tells it to do (retry against the
        # successor). The door still governs admission; this governs ORDER.
        host(request).assert_admitting()
        return reply(
            await receipts(request).run("stop:" + body.request_id, body.model_dump(), execute)
        )


@router.post("/v1/desktop/sessions/{session_id}/asides", response_model=CRUDResponse[Result])
async def aside(session_id: str, body: AsideInput, request: Request):
    values = asides(request)
    if body.request_id in values:
        raise HTTPException(409, _wd.aside_request_reused().envelope())
    if len(values) >= 64:
        raise HTTPException(409, _wd.aside_limit_reached().envelope())
    previous = values.get(body.aside_id or "")
    if body.aside_id and (
        previous is None
        or previous.session_id != session_id
        or previous.adopted
        or previous.running
        or len(previous.turns) % 2
    ):
        raise HTTPException(409, _wd.aside_unavailable().envelope())
    turns = list(previous.turns) if previous else []
    if len(turns) >= 32:
        raise HTTPException(422, _wd.aside_max_turns().envelope())
    turns.append(Message.user(body.text))
    entry: Aside | None = None
    try:
        async with errors(request), host(request).session(session_id) as bridge:
            # THE STATE MOVES IN HERE, AFTER THE DOOR, and that ordering is the
            # whole reason this handler is written this way: ``values[...]`` and
            # ``previous.adopted`` are the aside store's admission, they used to be
            # written BEFORE the bridge was taken, and a latched daemon would then
            # refuse a request that had already claimed its ``request_id`` — so the
            # client's retry against the successor answered 409 "This aside request
            # was already used" (review round 2 measured exactly that shape on
            # ``/asides``: 409, past the admission question). Refusing before the
            # claim costs nothing here because ``complete_aside`` is the only thing
            # that needs the entry, and it runs after the door.
            if previous is not None:
                # A continuation owns the prefix. Keeping the old panel adoptable
                # lets two requests promote the same exchange under distinct
                # receipt IDs.
                previous.adopted = True
            entry = Aside(session_id, turns, time.monotonic())
            values[body.request_id] = entry
            assert bridge.remote is not None
            await bridge.remote.bind_runtime()
            # TARGETED, and the fallback is NOT a broadcast: a caller that named
            # no subscription gets no frames AT ALL, which is the honest reading
            # of a viewer that did not ask (see ``AsideInput.subscription_id``,
            # which also states the release skew: an older daemon 422s a body
            # carrying the field, so a client retrying without it lands HERE).
            # ``publish`` here would have delivered a private question's answer
            # to every other window on the session. A named function rather than
            # a lambda because the publish reports whether the subscription was
            # live and the sink is typed ``-> None``: the aside is answered by the
            # POST either way, so the miss is not the sink's to report.
            subscription_id = body.subscription_id
            if subscription_id is not None:

                def stream_delta(delta: str) -> None:
                    bridge.publish_to_subscription(
                        "aside_delta",
                        {"aside_id": body.request_id, "delta": delta},
                        subscription_id=subscription_id,
                    )

                sink = stream_delta
            else:
                sink = None
            try:
                answer = await bridge.remote.complete_aside(turns, on_delta=sink)
                if not answer.strip():
                    # A SETTLED ANSWER WITH NO TEXT IS NOT A FINISHED EXCHANGE,
                    # and the refusal belongs here rather than in
                    # ``Session.complete_aside``: the primitive's empty answer is
                    # deliberate for the goal judge, but on this route an empty
                    # answer would be STORED — an empty assistant turn marked
                    # complete and adoptable, which the renderer paints as no
                    # answer and no error, and which the panel's next "Ask again"
                    # would then continue. Raised below the door (the runtime was
                    # engaged and answered) and above the append, so the entry is
                    # dropped by the same arm a tool-call refusal uses.
                    raise AsideEmptyAnswer()
                turns.append(Message.assistant(answer))
            except AsideUnanswered:
                # A HALF-EXCHANGE THAT CAN BE NEITHER CONTINUED NOR ADOPTED MUST
                # NOT OUTLIVE THE ASK. ``turns`` is odd here (the question with no
                # answer), and every surface that reads the store keys on an even
                # length: ``GET`` reports ``complete: false``/``adoptable: false``
                # and a continuation is refused with "This aside is no longer
                # available" — while the refusal's own sentence tells the user to
                # ask again. Left in place it also holds one of the 64 panel slots
                # for the store's full hour. Dropped, the caller's retry starts a
                # clean entry, which is what the copy promises.
                values.pop(body.request_id, None)
                raise
            return reply(
                {"data": {"aside_id": body.request_id, "text": answer, "off_record": True}}
            )
    finally:
        # Guarded on the entry: a refusal at the door raises out of the block above
        # before anything was claimed, and un-claiming state that was never claimed
        # would be the same half-applied write this reordering exists to remove.
        if entry is not None:
            entry.running = False
            if previous is not None and len(turns) % 2:
                previous.adopted = False


@router.get(
    "/v1/desktop/sessions/{session_id}/asides/{aside_id}", response_model=CRUDResponse[Result]
)
async def get_aside(session_id: str, aside_id: str, request: Request):
    entry = asides(request).get(aside_id)
    if entry is None or entry.session_id != session_id:
        raise HTTPException(404, _wd.aside_unavailable().envelope())
    return reply(
        {
            "data": {
                "aside_id": aside_id,
                "turns": [turn.model_dump(mode="json") for turn in entry.turns],
                "complete": len(entry.turns) % 2 == 0,
                "adoptable": not entry.adopted and len(entry.turns) % 2 == 0,
            }
        }
    )


@router.delete(
    "/v1/desktop/sessions/{session_id}/asides/{aside_id}", response_model=CRUDResponse[Result]
)
async def close_aside(session_id: str, aside_id: str, request: Request):
    values = asides(request)
    entry = values.get(aside_id)
    if entry is None or entry.session_id != session_id:
        raise HTTPException(404, _wd.aside_unavailable().envelope())
    if entry.running:
        raise HTTPException(409, _wd.aside_still_running().envelope())
    del values[aside_id]
    return reply({"data": {"aside_id": aside_id, "status": "closed"}})


@router.post(
    "/v1/desktop/sessions/{session_id}/asides/{aside_id}/adopt", response_model=CRUDResponse[Result]
)
async def adopt(session_id: str, aside_id: str, body: Adopt, request: Request):
    if not body.confirmed:
        raise HTTPException(422, _wd.aside_adopt_unconfirmed().envelope())

    async def execute():
        entry = asides(request).get(aside_id)
        if entry is None or entry.session_id != session_id:
            raise HTTPException(404, _wd.aside_unavailable().envelope())
        if entry.adopted or len(entry.turns) % 2:
            raise HTTPException(409, _wd.aside_not_adoptable().envelope())
        # Latch before the first await, including bridge acquisition: separate
        # request IDs can otherwise both pass the check and duplicate history.
        entry.adopted = True
        try:
            async with errors(request), host(request).session(session_id) as bridge:
                assert bridge.remote is not None
                await bridge.remote.bind_runtime()
                try:
                    state = await bridge.remote.adopt_aside(entry.turns)
                except RuntimeError as error:
                    # D9: an owner from before the queue refuses mid-turn with
                    # this frozen sentence as a plain RuntimeError, which the
                    # ladder would answer as a 503 outage. It is a refusal: the
                    # owner wrote nothing. Matched exactly, so a real outage
                    # keeps its 503.
                    if str(error) != LEGACY_ASIDE_ADOPT_BUSY:
                        raise
                    raise AsideAdoptRefused(reason="turn_running") from None
        except HTTPException as refused:
            # A TYPED refusal (409 ``aside_adopt_refused``) means the owner wrote
            # nothing, so the latch must come off or the panel can never retry
            # once the turn ends (decision D2). Any other failure keeps it: the
            # outcome is indeterminate and a second adopt could duplicate rows.
            detail = refused.detail
            if isinstance(detail, dict) and detail.get("code") == "aside_adopt_refused":
                entry.adopted = False
            raise
        # ``queued``: the owner holds the pair until the running turn's safe
        # boundary and announces it with a history delta (decision D4).
        status = "queued" if state == "queued" else "adopted"
        if status == "queued":
            # The latch comes OFF once the owner has the pair (QA Q4). A queued
            # pair can still fail to land (the runtime closes on an open tool
            # batch and reports it), and a latch held from here would leave the
            # user no way to add it again. Re-sending is safe: the owner skips a
            # pair whose tail id is already queued or durable, so a repeat
            # answers "queued"/"adopted" without a second copy, and lands fresh
            # only on a runtime that never got it.
            entry.adopted = False
        return {"data": {"aside_id": aside_id, "status": status}}

    async with errors(request):
        # The ordering ask, for the reason spelled out on ``stop`` above: this
        # route claims its receipt before ``execute`` reaches the door, and a
        # claimed-but-unfinished receipt is indeterminate for the client's retry.
        host(request).assert_admitting()
        return reply(
            await receipts(request).run(
                session_id + ":adopt:" + body.request_id,
                {"aside_id": aside_id, **body.model_dump()},
                execute,
            )
        )
