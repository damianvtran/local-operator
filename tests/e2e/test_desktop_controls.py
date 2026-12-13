"""Assembled HTTP/owner/MCP controls; only external model replies are scripted."""

import asyncio
import json
import os
import secrets
import socket
import sys
import uuid
from pathlib import Path

import httpx
import pytest
import uvicorn

from local_operator.harness.types import Message, ToolCall
from local_operator.mcp.manager import McpManager
from local_operator.server.app import app
from local_operator.session.aside import ASIDE_PROMPT
from local_operator.session.goal_loop import LOOP_GOAL_PROMPT, LOOP_JUDGE_PROMPT
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.slash_commands import SLASH_COMMANDS
from tests.e2e.harness import (
    ScriptedStream,
    build_session,
    provider_call_kinds,
    text_turn,
    user_turns,
)

pytestmark = pytest.mark.e2e

#: The standing goal this cell drives, named once: the tape below, the goal
#: judge's question and the census all key off it.
STANDING_GOAL = "Complete two steps"

#: The goal-mode loop's own text, so its prompt is labelled rather than
#: counted as a user turn.
LOOP_GOAL_TEXT = "Verify the fixture goal"


def _message_row_ids(transcript: Path) -> list[str]:
    """The ids of a transcript's conversation rows, oldest first.

    Read off the FILE rather than through the reader route, because the claim
    these cells make ("everything after the cut was not copied") is about bytes
    on disk: a renderer's filter is exactly what a broken copy would still pass.
    """
    return [
        row["id"]
        for row in (
            json.loads(line) for line in transcript.read_text().splitlines() if line.strip()
        )
        if row.get("type") == "message"
    ]


def _completion_publication_event(session, command_id: str, monkeypatch) -> asyncio.Event:
    """Observe the actual publisher and its durable anchor, not just stream end."""
    published = asyncio.Event()
    original = session._publish_attention_outcome

    async def observe():
        await original()
        transcript = session._transcript.directory / "transcript.jsonl"
        rows = [json.loads(line) for line in transcript.read_text().splitlines() if line.strip()]
        messages = [row for row in rows if row.get("type") == "message"]
        users = [row for row in messages if row["payload"].get("role") == "user"]
        markers = [
            row["payload"]["details"]
            for row in rows
            if row.get("type") == "custom"
            and row["payload"].get("custom_type") == "completion_attention"
        ]
        if (
            users
            and users[-1]["payload"].get("producer_command_id") == command_id
            and messages[-1]["payload"].get("role") == "assistant"
            and markers
            and markers[-1].get("kind") == "complete"
            and markers[-1].get("anchor") == messages[-1]["id"]
        ):
            print(f"Published turn witness: command {command_id}, anchor {messages[-1]['id']}")
            published.set()

    monkeypatch.setattr(session, "_publish_attention_outcome", observe)
    return published


def _census(stream: ScriptedStream) -> list[str]:
    """The kinds of provider call this session has made, in call order.

    A total could not answer this cell's question any more: `/goal` now
    drives the judged goal beside its own turn (the owner's turn end forks a
    judge, which may fork a continuation), and `/loop` has its own driver +
    judge. The property the three censuses below keep is that every call is
    ATTRIBUTABLE — one per user message, plus a named harness call each —
    which is a census of kinds rather than of how many there happened to be
    (see ``provider_call_kinds``).
    """
    return provider_call_kinds(
        stream.requests,
        goal=STANDING_GOAL,
        extra={
            # The goal-mode loop drives its OWN goal text, so both of its
            # questions are parameterised by that text rather than by the
            # standing goal: its working turn and its judge, which asks the same
            # LOOP_JUDGE_PROMPT question about a different objective.
            LOOP_GOAL_PROMPT.format(goal=LOOP_GOAL_TEXT): "loop-goal",
            LOOP_JUDGE_PROMPT.format(goal=LOOP_GOAL_TEXT): "judge",
            # The aside arrives WRAPPED: the remote seam composes
            # ``ASIDE_PROMPT`` around the question (#1488), and that wrapper is
            # the last user row the call asks with. Labelling the raw question
            # left this call unlabelled, so it counted as a user turn.
            ASIDE_PROMPT.format(question="Private question"): "aside",
        },
    )


class ControlledStream(ScriptedStream):
    def __init__(self, turns):
        super().__init__(turns)
        self.block = False
        self.started = asyncio.Event()

    def __call__(self, request, signal=None):
        if not self.block:
            return super().__call__(request, signal)
        self.requests.append(request)

        async def blocked():
            self.started.set()
            assert signal is not None
            await signal.wait()
            for event in text_turn("Interrupted"):
                yield event

        return blocked()


def request_id():
    return str(uuid.uuid4())


async def until(predicate):
    async with asyncio.timeout(15):
        while not predicate():
            await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_side_conversation_lifecycle(headless_tui_env: Path, workspace: Path, monkeypatch):
    """Real desktop HTTP + owner sockets; only the model responses are scripted."""
    from local_operator.session.approval_policy import read_override
    from local_operator.tools.builtin import execute_task
    from tests.e2e.harness import tool_call_turn

    root = headless_tui_env
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    (root / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n"
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    owners = []
    base = "/v1/desktop/sessions"

    async def own(sid, stream):
        directory = root / "sessions" / sid

        # Title and checkpoint errands also call the provider, without tools.
        # They must not consume a scripted user response (or the blocking turn).
        def provider(request, signal=None):
            if not request.tools:
                return ScriptedStream([text_turn("Fixture conversation")])(request, signal)
            return stream(request, signal)

        session = build_session(directory, provider, cwd=workspace)
        handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(workspace))
        runtime = RuntimeServer(handle, kind="daemon")
        owners.append((runtime, handle))
        await runtime.start_in_process()
        (directory / ".session.pid").write_text(str(os.getpid()))
        return session

    try:
        await until(lambda: server.started)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=30
        ) as client:

            async def post(path, **data):
                response = await client.post(path, json={"request_id": request_id(), **data})
                assert response.status_code == 200, response.text
                return response.json()["result"]

            async def catalogue():
                response = await client.get(base)
                return {row["id"] for row in response.json()["result"]["sessions"]}

            async def branches(path):
                response = await client.get(path + "/side-conversations")
                return response.json()["result"]["data"]["branches"]

            assert (await client.get(base + "/unknown/side-conversations")).status_code == 401
            client.headers["Authorization"] = "Bearer " + token
            # The configuration editor has a deliberately small tool surface.
            # A snapshot must never reopen its transcript as a normal agent.
            config_id = (await post(base, purpose="agents-config"))["session_id"]
            await own(config_id, ScriptedStream([]))
            config_path = base + "/" + config_id + "/side-conversations"
            refused = await client.post(config_path, json={"request_id": request_id()})
            assert refused.status_code == 409, refused.text
            assert await branches(base + "/" + config_id) == []
            sid = (await post(base, cwd=str(workspace)))["session_id"]
            parent = base + "/" + sid
            stream = ControlledStream([text_turn("Parent answer")])
            session = await own(sid, stream)
            side_path = parent + "/side-conversations"
            assert (await client.post(side_path, json={})).status_code == 422
            refused = await client.post(side_path + "/promote", json={"request_id": request_id()})
            assert refused.status_code == 409, refused.text
            command_id = request_id()
            published = _completion_publication_event(session, command_id, monkeypatch)
            await post(parent + "/messages", request_id=command_id, text="Parent question")
            await asyncio.wait_for(published.wait(), 15)
            stream.block = True
            await post(parent + "/messages", text="Still working")
            await asyncio.wait_for(stream.started.wait(), 15)
            rid = request_id()
            result = (await post(side_path, request_id=rid))["data"]
            assert (await post(side_path, request_id=rid))["data"] == result
            child_id = result["session_id"]
            sibling_id = (await post(side_path))["data"]["session_id"]
            assert child_id != sibling_id and session.is_streaming
            child_path = base + "/" + child_id
            directory = root / "sessions" / child_id
            journal = (directory / "transcript.jsonl").read_bytes()
            assert b"Parent answer" in journal
            assert result["first_child_seq"] == journal.count(b"\n") > 0
            assert (await branches(parent))[0]["first_child_seq"] == result["first_child_seq"]
            assert read_override(directory)[0] == "ask"
            child = await own(
                child_id,
                ScriptedStream(
                    [
                        tool_call_turn(
                            text="Checking",
                            tool_name="jobs",
                            tool_call_id="j1",
                            arguments={"op": "list"},
                        ),
                        text_turn("Side answer"),
                        text_turn("Follow-up answer"),
                    ]
                ),
            )
            names = {tool.name for tool in child._tools}
            assert "task" not in names and "jobs" in names
            with pytest.raises(RuntimeError, match="cannot delegate"):
                child._launch_subagent("test", "not allowed")
            denied = await execute_task(
                "denied",
                {"label": "probe", "prompt": "blocked"},
                None,
                None,
                child._build_tool_context(),
            )
            assert denied.is_error and not child.jobs.list()
            for text in ("Side question", "Follow-up"):
                command_id = request_id()
                done = _completion_publication_event(child, command_id, monkeypatch)
                await post(child_path + "/messages", request_id=command_id, text=text)
                await asyncio.wait_for(done.wait(), 15)
            history = (await client.get(child_path + "/history")).text
            assert "Side answer" in history and "Follow-up answer" in history and "j1" in history
            assert "Side answer" not in (await client.get(parent + "/history")).text
            nested_id = (await post(child_path + "/side-conversations"))["data"]["session_id"]
            assert {row["session_id"]: row["parent_id"] for row in await branches(parent)} == {
                child_id: sid,
                sibling_id: sid,
                nested_id: child_id,
            }
            # The server may also have provisioned Aida and the Librarian.
            family = {sid, child_id, sibling_id, nested_id}
            assert await catalogue() & family == {sid}
            promoted = await post(child_path + "/side-conversations/promote")
            assert promoted["data"]["session_id"] == child_id
            assert "task" in {tool.name for tool in child._tools}
            assert await catalogue() & family == {sid, child_id}
            assert [row["session_id"] for row in await branches(child_path)] == [nested_id]
            assert [row["session_id"] for row in await branches(parent)] == [sibling_id]
            assert "Follow-up answer" in (await client.get(child_path + "/history")).text
            assert read_override(directory)[0] == "ask"
            print("Live side snapshots, child tool, follow-up and nested promotion verified")
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, 30)
        listener.close()
        for runtime, handle in reversed(owners):
            await runtime.aclose()
            await handle.dispose()


@pytest.mark.asyncio
async def test_desktop_control_surface(headless_tui_env: Path, workspace: Path, monkeypatch):
    root = headless_tui_env
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    (root / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n"
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    runtime = handle = manager = None
    spawned_child = None
    try:
        await until(lambda: server.started)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=30
        ) as client:
            for route in (
                "/v1/desktop/commands",
                "/v1/desktop/models",
                "/v1/desktop/usage",
                "/v1/desktop/analytics",
            ):
                assert (await client.get(route)).status_code == 401
                assert (
                    await client.get(route, headers={"Authorization": "Bearer wrong"})
                ).status_code == 401
                assert (
                    await client.get(
                        route,
                        headers={
                            "Authorization": "Bearer " + token,
                            "Origin": "https://evil.example",
                        },
                    )
                ).status_code == 403
            client.headers["Authorization"] = "Bearer " + token
            catalog = (await client.get("/v1/desktop/commands")).json()["result"]["commands"]
            # The catalogue is the registry MINUS the entries deliberately not
            # offered on the desktop (no `desktop_destination`): `/mobile`,
            # whose provisioning has no desktop proxy; `/links`, whose whole
            # reason for existing is that a TERMINAL cannot open the hyperlink it
            # paints — a desktop browser renders the same markdown with real,
            # clickable links, so there is nothing for a proxy to add; `/keys`,
            # whose legend describes THIS terminal's keyboard (`?`/`/keys`,
            # issue #1944) and has no desktop surface it would describe — the
            # decision is stated on the `keys` entry in `slash_commands.py`; and
            # `/unread` (the completion-receipt listing, formerly
            # `/notifications`), whose affordance on the desktop is the sidebar's
            # OWN control, and a destination the renderer has no adapter for is a
            # row that is offered and then dead-ends (the `/mobile` lesson); and
            # `/network`, whose desktop home is not a slash-command destination
            # at all but the networks-and-devices tab (`docs/design/mesh-ui.md`
            # §2.8's node graph), which this pass does not build. The decision is
            # stated on the `network` entry in `slash_commands.py` and pinned by
            # the literal below, so a future reader sees an intent rather than an
            # omission. THE TAB WILL CONSUME a destination that renders a LIVE
            # node graph (networks, member devices, link state) — not a receipt of
            # a CLI run, which is why no existing destination name fits and one
            # must be added with the tab. `/highlights`, whose affordance on the
            # desktop is the supplement block's OWN control pair (the UI side of
            # memo §3.2 T5) rather than a slash-command destination: apart from
            # that pair there is nothing for a route to reach, and offering a
            # destination whose renderer has no adapter is the
            # offered-and-then-dead-ends row the `/mobile` lesson refuses. The
            # decision is stated on the `highlights` entry in `slash_commands.py`.
            # `/hub`, added by the hub-streams slice, is withheld in THIS pass
            # by the same offered-and-then-dead-ends rule: its surface is a
            # terminal overlay (`/hub` opens the hub-links card), no desktop
            # destination is built for it yet, and a row offered with no adapter
            # is the `/mobile` lesson — the decision is to withhold until one
            # exists.
            # `/info` used to be the
            # other one — its every field describes the PROCESS AND HOST it
            # runs in (install prefix, resolved import path, pid, control port,
            # this machine's session registry) — and it is now OFFERED instead,
            # because `GET /v1/desktop/info` serves that same host read rather
            # than a proxied guess at another machine, and the caveat it used to
            # carry is the panel's own host label. Derived from
            # the registry rather than pinned as a literal, because the equality
            # against EVERY registry name could only ever hold if the withheld
            # commands were offered, which is the bug the field exists to
            # prevent; the withheld set is asserted separately so silently
            # dropping a command from the desktop still fails here.
            offered = {spec.name for spec in SLASH_COMMANDS if spec.desktop_destination}
            withheld = {spec.name for spec in SLASH_COMMANDS if not spec.desktop_destination}
            assert {row["name"] for row in catalog} == offered
            # A literal, and updating it is the review prompt: a command that
            # lands in this set without a decision to withhold it is a command
            # silently missing from the desktop.
            # /memory inspection is CLI/TUI-only; no desktop panel/adapter ships.
            assert withheld == {
                # TUI-only by design: `/ask` reveals a row in the terminal's
                # ask list and answers no desktop route. The desktop's ask
                # panel and drawer are its own surfaces, so a slash destination
                # here would be a second, adapter-less one.
                "ask",
                "highlights",
                # Radient Guard consent is enforced by the `lop` backend and
                # `/guard` is only the TUI's consent/status screen. The desktop
                # and mobile surfaces reach the same backend state through the
                # settings API, not a mirrored command, so it is withheld from
                # the desktop catalogue by decision (RFC v0.9 slice L2b).
                "guard",
                "hub",
                # No desktop destination: the page reads and writes THIS
                # terminal's source stores/config root. Withheld deliberately.
                "import",
                "keys",
                "links",
                "memory",
                "mobile",
                "network",
                # `/sound` (notification-sound controls, #3433) is the TUI half
                # of the shared `notifications.sound.*` setting; the desktop
                # edits the same keys in its own Sounds settings section, so a
                # slash destination would be a second, adapter-less surface.
                "sound",
                # The completion-receipt listing, formerly `/notifications`
                # (decision D2): still withheld, for the reason that row gave.
                # `/notifications` itself now NAVIGATES to the Notifications page.
                "unread",
                # TUI-only request ledger; no desktop destination ships.
                "review",
                # TUI-only: one conversation's live wakes, written through that
                # session. The desktop's schedules page reads the machine-wide
                # index instead, so there is no destination to point at.
                "schedule",
                # TUI-local filesystem preview; no desktop adapter.
                "view",
                # TUI-only: this machine's derived asset catalog and its
                # metadata sidecar. The desktop owns a Library pane over its
                # own catalog; a destination here would paint the wrong host.
                "library",
                # TUI-only: the optional Librarian package's local state and
                # its pinned conversation. Same wrong-machine argument.
                "librarian",
                # TUI-only: the tag surface edits THIS config root's store and
                # the grouping preference paints THIS terminal's sidebar. No
                # desktop destination ships in this slice.
                "tag",
                "tags",
                # The desktop owns its own temporary-chat controls (header
                # toggle, header-menu Keep/Make temporary, and
                # `POST /v1/desktop/sessions/{id}/temporary`); a slash
                # destination with no renderer adapter would dead-end.
                "temporary",
                # TUI-only: the transcript display mode is a terminal setting
                # (operator decision, 2026-11-22) and the row's copy lives in
                # the `tui.transcript_display` namespace, which the desktop
                # bundles (built from `wire.*` alone) cannot resolve.
                "transcript",
            }
            assert len(catalog) == len(SLASH_COMMANDS) - len(withheld)
            # The literal is DELIBERATE, unlike its three neighbours. The
            # catalogue's `aliases` are copied straight off `spec.aliases`
            # (`desktop_commands.py:39`), so deriving this bound from
            # SLASH_COMMANDS would compare the registry with itself and pass for
            # any alias added or dropped — the one thing this line exists to
            # notice. Update the number when you intend to change the offered
            # alias surface; a diff here is the review prompt.
            assert sum(len(row["aliases"]) for row in catalog) == 10
            created = await client.post(
                "/v1/desktop/sessions", json={"request_id": request_id(), "cwd": str(workspace)}
            )
            assert created.status_code == 200, created.text
            sid = created.json()["result"]["session_id"]
            target = "/v1/desktop/sessions/" + sid
            stream = ControlledStream(
                [
                    text_turn("Seed answer"),
                    # The goal command's own admitted turn, in call order: the
                    # standing objective is stored AND its argument is submitted,
                    # so it consumes a provider turn before the loop starts.
                    text_turn("Goal turn answered"),
                    # ...and then the judged goal's CHAIN, which this turn's end
                    # forks on the OWNER's host: the judge, the continuation its
                    # CONTINUE verdict admits, and the judge whose ACHIEVED
                    # settles the goal. The tape is POSITIONAL, so these three
                    # entries are what keep every answer below attached to the
                    # call it was written for — without them the judge consumes
                    # the loop's answers and reads plain prose as an unreadable
                    # verdict, and the whole cell drifts.
                    text_turn("VERDICT: CONTINUE\nOne step verified"),
                    text_turn("First goal step"),
                    text_turn("VERDICT: ACHIEVED\nBoth steps verified"),
                    text_turn("First loop step"),
                    text_turn("Second loop step"),
                    text_turn("Private aside answer"),
                    text_turn("Goal work finished"),
                    text_turn("VERDICT: ACHIEVED\nFixture verified"),
                ]
            )
            session = build_session(root / "sessions" / sid, stream, cwd=workspace)
            manager = McpManager(str(workspace))
            session.mcp_manager = manager
            handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(workspace))
            runtime = RuntimeServer(handle, kind="daemon")
            await runtime.start_in_process()
            (root / "sessions" / sid / ".session.pid").write_text(str(os.getpid()))

            async def command(name, args="", rid=None):
                result = await client.post(
                    target + "/commands",
                    json={"request_id": rid or request_id(), "command": name, "args": args},
                )
                assert result.status_code == 200, result.text
                return result.json()["result"]["result"]

            # Every OFFERED canonical name and alias is admitted. Native
            # receipts must carry a destination; owner receipts are not counted
            # as UI proof. A withheld command is asserted the other way round:
            # the route refuses it, which is what keeps "not offered" from
            # degrading into "offered and broken".
            for spec in SLASH_COMMANDS:
                for name in (spec.name, *spec.aliases):
                    if not spec.desktop_destination:
                        refused = await client.post(
                            target + "/commands",
                            json={"request_id": request_id(), "command": name, "args": ""},
                        )
                        assert refused.status_code == 422, refused.text
                        continue
                    result = await command(name)
                    if result["kind"] == "native_action":
                        assert result["destination"] == spec.desktop_destination
                        assert result["session_id"] == sid
            assert not stream.requests
            print(
                (
                    f"Command census: all {len(catalog)} offered canonical +8 "
                    "aliases HTTP200; actionable native destinations, no model "
                    "prompts"
                )
            )

            for route in (
                "/v1/desktop/models",
                "/v1/desktop/usage",
                "/v1/desktop/analytics",
                target + "/failovers",
                "/v1/desktop/skills?session_id=" + sid,
            ):
                response = await client.get(route)
                assert response.status_code == 200, response.text
            for name in ("model", "effort", "approvals", "goal", "team", "agent"):
                response = await client.get(target + "/command-entities", params={"command": name})
                assert response.status_code == 200, response.text
            original_model = session.model
            session.set_model(
                original_model.model_copy(
                    update={"reasoning_efforts": ("low", "high"), "reasoning_effort": "high"}
                )
            )
            choices = await client.get(target + "/command-entities?command=effort")
            assert choices.json()["result"]["entities"] == [{"value": "low"}, {"value": "high"}]
            assert choices.json()["result"]["current"] == "high"
            session.set_model(original_model)
            assert (await client.get("/v1/desktop/usage?provider=nonexistent")).status_code == 422
            assert (
                await client.get("/v1/desktop/analytics?since_ms=2&until_ms=1")
            ).status_code == 422

            # Secret bytes are generated here and never printed on assertion
            # failure. Search durable transcript and receipts, not just responses.
            secret = secrets.token_hex(24)
            saved = await client.post(
                target + "/credentials",
                json={"action": "store", "key": "DESKTOP_TEST_SECRET", "value": secret},
            )
            assert saved.status_code == 200
            assert secret not in saved.text
            listed = await client.post(target + "/credentials", json={"action": "list"})
            assert listed.status_code == 200, listed.text
            assert "DESKTOP_TEST_SECRET" in listed.text and secret not in listed.text
            rejected = await client.post(
                target + "/commands",
                json={"request_id": request_id(), "command": "cred", "args": secret},
            )
            assert rejected.status_code == 422 and secret not in rejected.text
            assert (
                await client.post(
                    target + "/credentials", json={"action": "forget", "key": "DESKTOP_TEST_SECRET"}
                )
            ).status_code == 422
            forgot = await client.post(
                target + "/credentials",
                json={"action": "forget", "key": "DESKTOP_TEST_SECRET", "confirmed": True},
            )
            assert forgot.json()["result"]["data"]["removed"]
            for p in [root / "sessions" / sid / "transcript.jsonl", root / "desktop-receipts.db"]:
                if p.exists():
                    assert secret.encode() not in p.read_bytes()
            print(
                (
                    "Credential store/list/confirmed forget HTTP200; missing "
                    "confirmation422; secret absent from replies/transcript/receipt DB"
                )
            )

            chart = await command("team", "chart missing")
            assert chart["kind"] == "native_action" and chart["data"]["mode"] == "chart"
            defaults = await command("approvals", "default auto")
            assert defaults["data"]["scope"] == "default"
            assert defaults["data"]["submit"]["path"] == "/v1/settings/tool_approval_mode"
            await command("rename", "Control fixture")
            await session.prompt("Seed history")
            before = (await client.get(target + "/history")).json()["result"]
            await command("clear")
            assert (await client.get(target + "/history")).json()["result"] == before
            # ``/goal <text>`` is the one command that BOTH stores a standing
            # objective and submits its argument as an ordinary user turn, and
            # the desktop host is the one that completes the receipt (see
            # ``desktop_viewer_must_submit`` in the route and
            # ``test_desktop_goal_admission`` for the rule and its guards). Its
            # turn is counted with every other provider call below.
            #
            # THE THREE CENSUS NUMBERS (here, and after the achieved loop and
            # the cancelled live loop) are positional hand-counts, and each is
            # this command's ONE turn more than it would be without it. The
            # scripted answers above shift with it, so the next edit that adds
            # or removes a turn must move all three — they are a census of
            # provider calls, deliberately absolute so that an unnoticed extra
            # turn fails here rather than passing as a proportional difference.
            goal_stored = await command("goal", "Complete two steps")
            assert goal_stored["admission"]["status"] == "admitted"
            # WAIT for the goal's chain to settle before driving anything else.
            # The chain runs in the BACKGROUND from the goal turn's end, and the
            # tape is positional: without this the loop's turns could take the
            # judge's slots and vice versa, which is flake dressed as a census.
            # `done` is the judge's ACHIEVED landing on the record — the chain's
            # last step — and it is also what stops the goal judge from firing
            # again (`GoalJudge._enabled` reads the status).
            await until(lambda: session.goal_status == "done")
            loop_id = request_id()
            started = await command("loop", "2", loop_id)
            assert started["data"]["status"] == "running"
            # Wait for ``GoalLoop.run``'s ``finally`` checkpoint to finish too:
            # ``publish(status=...)`` fires before ``await self.checkpoint()``,
            # so ``running`` stays True briefly after the terminal status lands.
            await until(
                lambda: (
                    handle._goal_loop.state["status"] == "completed"
                    and not handle._goal_loop.running
                )
            )
            await command("loop", "2", loop_id)
            kinds = _census(stream)
            assert user_turns(kinds) == 2, (
                "the seed turn and the goal command's ONE turn, and nothing else a"
                f" person typed: {kinds}"
            )
            assert (
                kinds.count("judge") == 2
            ), f"the goal is judged on its owner, twice, before it settles: {kinds}"
            assert (
                kinds.count("continuation") == 1
            ), f"exactly the one continuation its CONTINUE verdict admitted: {kinds}"
            assert kinds.count("loop") == 2, f"the count loop ran two actual model turns: {kinds}"
            snapshot = (await client.get(target)).json()["result"]["payload"]["frontend"][
                "snapshot"
            ]
            assert snapshot["loop"]["completed"] == 2
            # An IDLE driver and a trailing space is the shape that used to start
            # a PAID unbounded goal-mode loop toward the literal flag text — the
            # worst half of MAJOR-2, since neither word is a goal on any host.
            for spaced_arg in ("--stop ", "--clear "):
                idle = await client.post(
                    target + "/commands",
                    json={
                        "request_id": request_id(),
                        "command": "loop",
                        "args": spaced_arg,
                    },
                )
                assert idle.status_code == 200, idle.text
                assert not handle._goal_loop.running, f"{spaced_arg!r} started a loop"
            # And the exact flag on the same idle driver is the dismissal itself:
            # the published state is REPLACED, so the surface stops describing a
            # run that is over (the hop the PR body recorded as unverified).
            dismissed = await command("loop", "--clear")
            assert dismissed["data"] == {"type": "loop", "status": "idle", "completed": 0}
            cleared_snapshot = (await client.get(target)).json()["result"]["payload"]["frontend"][
                "snapshot"
            ]
            assert cleared_snapshot["loop"] == {"status": "idle", "completed": 0}
            print(
                (
                    "Canonical count loop ran two actual model turns, persisted state, "
                    "replay did not restart; /clear preserved history"
                )
            )

            prior = (await client.get(target + "/history")).json()["result"]
            aside = await client.post(
                target + "/asides", json={"request_id": request_id(), "text": "Private question"}
            )
            assert aside.status_code == 200, aside.text
            aside_id = aside.json()["result"]["data"]["aside_id"]
            assert (await client.get(target + "/history")).json()["result"] == prior
            adopt_id = request_id()
            adopted = await client.post(
                target + f"/asides/{aside_id}/adopt",
                json={"request_id": adopt_id, "confirmed": True},
            )
            assert adopted.status_code == 200, adopted.text
            assert "Private aside answer" in (await client.get(target + "/history")).text
            assert (
                await client.post(
                    target + f"/asides/{aside_id}/adopt",
                    json={"request_id": adopt_id, "confirmed": True},
                )
            ).json()["result"]["replayed"]
            print(
                (
                    "Aside HTTP200 off-record until confirmed adoption; canonical history"
                    " then contains exact exchange once"
                )
            )

            forked = await client.post(
                target + "/fork", json={"request_id": request_id(), "boundary": "next_safe"}
            )
            assert forked.status_code == 200, forked.text
            child = forked.json()["result"]["data"]["session_id"]
            assert child != sid
            assert (
                "Private aside answer"
                in (await client.get("/v1/desktop/sessions/" + child + "/history")).text
            )
            print(
                (
                    "Canonical safe-boundary fork HTTP200, distinct identity and "
                    "inherited history; parent remains intact"
                )
            )

            fork_request = {
                "request_id": request_id(),
                "message": "Fork request once",
                "boundary": "next_safe",
            }
            fork_with_prompt = await client.post(target + "/fork", json=fork_request)
            assert fork_with_prompt.status_code == 200, fork_with_prompt.text
            spawned_child = fork_with_prompt.json()["result"]["data"]["session_id"]
            assert fork_with_prompt.json()["result"]["data"]["admission"]["status"] == "admitted"
            replayed_fork = await client.post(target + "/fork", json=fork_request)
            assert replayed_fork.json()["result"]["data"]["session_id"] == spawned_child
            assert replayed_fork.json()["result"]["replayed"]
            child_history = await client.get("/v1/desktop/sessions/" + spawned_child + "/history")
            assert (
                sum(
                    row["id"] == fork_request["request_id"]
                    for row in child_history.json()["result"]["entries"]
                )
                == 1
            )
            print(
                "Fork optional request: real detached child admitted the retained UUID once; "
                "retry returned the same child and one durable user row"
            )

            await command("loop", "Verify the fixture goal")
            await until(
                lambda: (
                    handle._goal_loop.state["status"] == "achieved"
                    and not handle._goal_loop.running
                )
            )
            assert session.goal == "Complete two steps"
            kinds = _census(stream)
            assert (
                user_turns(kinds) == 2
            ), f"the goal-mode loop adds no user turn of its own: {kinds}"
            assert kinds.count("loop-goal") == 1, f"the goal-mode loop's own working turn: {kinds}"
            assert kinds.count("judge") == 3, (
                "the goal's two judges plus the loop driver's own: the SAME"
                f" question, one policy, two triggers: {kinds}"
            )
            stream.block = True
            await command("loop", "3")
            await asyncio.wait_for(stream.started.wait(), 15)
            # The refusal at the surface it exists for, as a STATUS: `/loop
            # --clear` while the driver runs used to answer 200 with `kind:
            # error`, so a client reading the status could not tell it from a
            # success (round 1, reviewer MINOR-4). A raw POST rather than
            # `command(...)`, which asserts 200. It sits HERE, inside the blocked
            # turn, because the refusal needs a loop that is genuinely mid-flight:
            # the scripted stream answers a 2-iteration loop faster than a POST can
            # follow it, which is how this cell first passed locally and failed in
            # CI on an idle driver (it dismissed the state instead of refusing).
            clearing = await client.post(
                target + "/commands",
                json={"request_id": request_id(), "command": "loop", "args": "--clear"},
            )
            assert clearing.status_code == 409, clearing.text
            assert "/loop --stop" in clearing.json()["detail"]
            assert handle._goal_loop.running, "the refusal cancelled live work"
            cancelled = await command("loop", "cancel")
            assert cancelled["data"]["status"] == "cancelled"
            await until(lambda: not session.is_streaming and not handle._prompt_queue)
            kinds = _census(stream)
            assert (
                user_turns(kinds) == 2
            ), f"no turn of the cancelled loop became a user turn: {kinds}"
            assert kinds.count("loop") == 3, (
                "the two completed iterations plus the blocked third the cancel"
                f" aborted, and no next iteration after it: {kinds}"
            )
            print(
                (
                    "Goal loop judged ACHIEVED off-record without replacing standing "
                    "goal; live count loop cancellation aborted its own turn and "
                    "submitted no next iteration"
                )
            )

            mcp = target + "/mcp"
            bad = await client.post(
                mcp,
                json={"action": "add", "name": "fixture", "url": "https://user:secret@example.org"},
            )
            assert bad.status_code == 422 and "user:secret" not in bad.text
            added = await client.post(
                mcp,
                json={
                    "action": "add",
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(Path(__file__).with_name("desktop_mcp_fixture.py"))],
                },
            )
            assert added.status_code == 200, added.text
            await manager.wait_for_connection("fixture")
            assert manager.get_connection_status("fixture") == "connected"
            assert len(manager.get_server_tools("fixture")) == 1
            assert "fixture" in json.loads((root / "mcp.json").read_text())["mcpServers"]
            unsupported = await client.post(mcp, json={"action": "login", "name": "fixture"})
            assert unsupported.status_code == 409
            assert (
                await client.post(mcp, json={"action": "remove", "name": "fixture"})
            ).status_code == 422
            removed = await client.post(
                mcp, json={"action": "remove", "name": "fixture", "confirmed": True}
            )
            assert removed.status_code == 200, removed.text
            assert "fixture" not in manager.get_all_server_names()
            assert "fixture" not in json.loads((root / "mcp.json").read_text())["mcpServers"]
            print(
                (
                    "Real stdio MCP add/connect/tool discovery/remove HTTP200 and file "
                    "side effects; inline secret422, stdio OAuth409, unconfirmed "
                    "remove422"
                )
            )
            stop_payload = {"request_id": request_id(), "targets": [sid, child], "confirmed": False}
            assert (await client.post("/v1/desktop/stop", json=stop_payload)).status_code == 422
            stop_payload["confirmed"] = True
            stopped = await client.post("/v1/desktop/stop", json=stop_payload)
            assert stopped.status_code == 200, stopped.text
            statuses = [row["status"] for row in stopped.json()["result"]["data"]["sessions"]]
            assert statuses == ["stop_requested", "already_stopped"]
            await until(lambda: handle._disposing)
            assert (await client.post("/v1/desktop/stop", json=stop_payload)).json()["result"][
                "replayed"
            ]
            print(
                (
                    "Confirmed selected stop200 acknowledged real owner stop; cold fork "
                    "was not spawned, unconfirmed422, replay did not repeat"
                )
            )
    finally:
        if spawned_child is not None:
            from local_operator.mobile.attach_client import (
                AttachClient,
                find_runtime_record,
            )

            record, _ = await asyncio.to_thread(find_runtime_record, root, spawned_child)
            if record is not None:
                child_client = AttachClient(lambda _: None, lambda _: None)
                await child_client.connect(record, spawned_child)
                try:
                    await child_client.request_stop()
                finally:
                    await child_client.detach()
        server.should_exit = True
        await asyncio.wait_for(serving, 30)
        listener.close()
        if runtime is not None:
            await runtime.aclose()
        if handle is not None:
            await handle.dispose()
        if manager is not None:
            await manager.disconnect_all()


@pytest.mark.asyncio
async def test_desktop_interrupt_stops_the_turn_and_keeps_the_session(
    headless_tui_env: Path, workspace: Path, monkeypatch
):
    """The Stop button's rung, against the assembled app.

    REPORTED DEFECT (2026-09-15): "When I pressed stop/interrupt, it didn't seem
    to work in local-operator-ui." The composer posted
    ``sessions.command`` with ``command: "stop"``, which is not an
    ``OWNER_COMMAND``, so this API answered a ``native_action`` PRESENTATION for
    ``POST /v1/desktop/stop`` and stopped no turn at all — the transport was
    fine and the button called the wrong op. That half is reproduced below and
    must stay reproduced: it is the reason the fix is a new route rather than a
    change to the command catalogue.

    THE FIX IS THE OTHER RUNG. ``/interrupt`` stops the turn that is running and
    leaves the session, its runtime and its process alive — the phone relay's
    ``abort``, reachable from HTTP. Pointing the button at ``/stop`` instead
    would have ended the user's session under a control promising it would not,
    so the kill switch keeps its meaning and this test proves the two differ by
    driving a SECOND real turn after the interrupt.

    Every failure shape the route declares is exercised here rather than only
    the happy path: a cold session answers ``idle`` without spawning a runtime,
    a bad body shape is a 422, an unknown or malformed session id is a 404, and
    the unauthenticated/browser-originated answers are asserted before the rest.
    """
    root = headless_tui_env
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    (root / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n"
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    runtime = handle = None
    try:
        await until(lambda: server.started)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=30
        ) as client:
            # The door first, on the real route: no bearer, a wrong bearer, and
            # a browser origin that is not allowed.
            no_auth = await client.post("/v1/desktop/sessions/x/interrupt", json={})
            assert no_auth.status_code == 401, no_auth.text
            wrong = await client.post(
                "/v1/desktop/sessions/x/interrupt",
                json={},
                headers={"Authorization": "Bearer wrong"},
            )
            assert wrong.status_code == 401, wrong.text
            browser = await client.post(
                "/v1/desktop/sessions/x/interrupt",
                json={},
                headers={
                    "Authorization": "Bearer " + token,
                    "Origin": "https://evil.example",
                },
            )
            assert browser.status_code == 403, browser.text
            client.headers["Authorization"] = "Bearer " + token

            created = await client.post(
                "/v1/desktop/sessions", json={"request_id": request_id(), "cwd": str(workspace)}
            )
            assert created.status_code == 200, created.text
            sid = created.json()["result"]["session_id"]
            target = "/v1/desktop/sessions/" + sid
            stream = ControlledStream(
                # Repeated because the headless naming worker makes a model call of
                # its own through this same stream: pinning the second turn to an
                # exact index made the script's own bookkeeping, not the fix,
                # decide whether this test passed.
                [text_turn("Seed answer")]
                + [text_turn("Second answer")] * 4
            )
            session = build_session(root / "sessions" / sid, stream, cwd=workspace)
            handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(workspace))
            runtime = RuntimeServer(handle, kind="daemon")
            await runtime.start_in_process()
            (root / "sessions" / sid / ".session.pid").write_text(str(os.getpid()))

            # A real turn, parked mid-stream by a scripted model that blocks until
            # the abort signal fires.
            stream.block = True
            admitted = await client.post(
                target + "/messages",
                json={"request_id": request_id(), "text": "start a long turn"},
            )
            assert admitted.status_code == 200, admitted.text
            await asyncio.wait_for(stream.started.wait(), 15)
            assert session.is_streaming

            # THE BUG, reproduced exactly as the composer posted it.
            legacy = await client.post(
                target + "/commands",
                json={"request_id": request_id(), "command": "stop"},
            )
            assert legacy.status_code == 200, legacy.text
            legacy_result = legacy.json()["result"]["result"]
            assert legacy_result["kind"] == "native_action", legacy_result
            assert legacy_result["destination"] == "sessions.stop", legacy_result
            assert session.is_streaming, "the old op stopped a turn; this is not the defect"
            print(
                "REPRO (the reported bug): POST /commands {command: 'stop'} answered "
                "HTTP200 native_action -> destinations.sessions.stop and the turn was "
                "STILL streaming; nothing was interrupted"
            )

            # THE FIX: the same press, aimed at the rung that stops a turn.
            press = request_id()
            answer = await client.post(target + "/interrupt", json={"request_id": press})
            assert answer.status_code == 200, answer.text
            result = answer.json()["result"]
            assert result["status"] == "interrupted", result
            # The owner's own sentence, not one this layer composed.
            assert result["receipt"].startswith("stopping this turn"), result
            assert (result["children_running"], result["background_jobs"]) == (0, 0)
            assert result["replayed"] is False
            await until(lambda: not session.is_streaming and not handle._prompt_queue)
            snapshot = (await client.get(target)).json()["result"]["payload"]["frontend"][
                "snapshot"
            ]
            assert snapshot["streaming"] is False
            # NOT the kill switch: the runtime is alive, undisposed and serving.
            assert not handle._disposing
            print(
                f"FIX: POST {target}/interrupt HTTP200 status=interrupted "
                f"receipt={result['receipt']!r}; session still streaming=False and the "
                "runtime was not disposed"
            )

            # The journal replays rather than firing a second interrupt.
            again = await client.post(target + "/interrupt", json={"request_id": press})
            assert again.status_code == 200, again.text
            assert again.json()["result"]["replayed"] is True
            print("IDEMPOTENT: the same request_id replayed the stored receipt")

            # ...and the session is genuinely still usable: a SECOND real turn.
            calls_before = len(stream.requests)
            stream.block = False
            second = await client.post(
                target + "/messages",
                json={"request_id": request_id(), "text": "and now a second turn"},
            )
            assert second.status_code == 200, second.text
            await until(lambda: not session.is_streaming)
            history = (await client.get(target + "/history")).json()["result"]
            assert "Second answer" in json.dumps(history)
            assert len(stream.requests) > calls_before, "the follow-up turn never reached the model"
            print(
                f"AFTER: a second real turn completed on the SAME session "
                f"({len(stream.requests) - calls_before} more model call(s)), so the "
                "interrupt stopped the work and not the session"
            )

            # A WARM session with nothing to stop: the same `idle` answer as a
            # cold one, because `interrupted` is a claim that work was stopped.
            quiet = await client.post(target + "/interrupt", json={"request_id": request_id()})
            assert quiet.status_code == 200, quiet.text
            quiet_result = quiet.json()["result"]
            assert quiet_result["status"] == "idle", quiet_result
            assert quiet_result["receipt"] == "", "an idle answer must not invent a receipt"
            print(
                "IDLE (warm): a settled session answered HTTP200 status=idle with an empty "
                "receipt and nothing stopped"
            )

            # A COLD session: idle, and nothing spawned to answer it.
            cold = await client.post(
                "/v1/desktop/sessions", json={"request_id": request_id(), "cwd": str(workspace)}
            )
            assert cold.status_code == 200, cold.text
            cold_id = cold.json()["result"]["session_id"]
            from local_operator.mobile.attach_client import find_runtime_record

            assert (await asyncio.to_thread(find_runtime_record, root, cold_id))[
                0
            ] is None, "the cold fixture session already had a runtime"
            cold_answer = await client.post(
                f"/v1/desktop/sessions/{cold_id}/interrupt", json={"request_id": request_id()}
            )
            assert cold_answer.status_code == 200, cold_answer.text
            cold_result = cold_answer.json()["result"]
            assert cold_result["status"] == "idle", cold_result
            assert cold_result["receipt"] == "", "an idle answer must not invent a receipt"
            assert (await asyncio.to_thread(find_runtime_record, root, cold_id))[
                0
            ] is None, "the interrupt spawned a runtime for a cold session"
            print(
                "IDLE: a cold session answered HTTP200 status=idle with an empty receipt "
                "and no runtime record was created"
            )

            # The body's own shape, and the two ids that name nothing.
            bad_uuid = await client.post(target + "/interrupt", json={"request_id": "not-a-uuid"})
            assert bad_uuid.status_code == 422, bad_uuid.text
            extra = await client.post(
                target + "/interrupt",
                json={"request_id": request_id(), "confirmed": True},
            )
            assert extra.status_code == 422, extra.text
            unknown = await client.post(
                "/v1/desktop/sessions/000000000000/interrupt", json={"request_id": request_id()}
            )
            assert unknown.status_code == 404, unknown.text
            malformed = await client.post(
                "/v1/desktop/sessions/not-a-session/interrupt", json={"request_id": request_id()}
            )
            assert malformed.status_code == 404, malformed.text
            print(
                "SHAPES: non-uuid request_id 422, an extra field 422, an unknown session "
                "404 and a malformed id 404"
            )
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, 30)
        listener.close()
        if runtime is not None:
            await runtime.aclose()
        if handle is not None:
            await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutate_copy", [False, True], ids=["late-publication", "real-copy-write"])
async def test_named_fork_snapshot_waits_for_publication_without_hiding_writes(
    headless_tui_env: Path, workspace: Path, monkeypatch, mutate_copy: bool
):
    """A late real publisher is setup work; a real copy write still fails."""
    from local_operator import fork as fork_module
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    entered = asyncio.Event()
    release = asyncio.Event()
    durable = asyncio.Event()
    waiting = asyncio.Event()
    copying = asyncio.Event()
    target_commands: dict[str, str] = {}
    order = []
    publish = Session._publish_attention_outcome
    copy = Transcript.fork_snapshot
    witness = _completion_publication_event
    fork = fork_module.fork_session

    def has_command(session, command_id: str) -> bool:
        session._transcript.flush()
        transcript = session._transcript.directory / "transcript.jsonl"
        if not transcript.exists():
            return False
        for line in transcript.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("type") == "message"
                and row.get("payload", {}).get("role") == "user"
                and row.get("payload", {}).get("producer_command_id") == command_id
            ):
                return True
        return False

    async def held_publication(session):
        if session._attention_outcome is None:
            return await publish(session)
        # Hold the publication that actually closes the target (third) command
        # rather than assuming three separate publications: back-to-back HTTP
        # message posts can coalesce into fewer turns on loaded runners, which
        # previously skipped the hold, left `durable` unset, and deadlocked
        # `observed_copy` for 15s (503 runtime_busy).
        target_command = target_commands.get(session.session_id)
        if (
            not entered.is_set()
            and target_command is not None
            and has_command(session, target_command)
        ):
            order.append("publisher-held")
            entered.set()
            await asyncio.wait_for(release.wait(), 15)
            await publish(session)
            order.append("published")
            durable.set()
            return
        return await publish(session)

    def observed_witness(session, command_id, patch):
        target_commands[session.session_id] = command_id
        event = witness(session, command_id, patch)
        wait = event.wait

        async def observed_wait():
            order.append("publication-wait")
            waiting.set()
            return await wait()

        patch.setattr(event, "wait", observed_wait)
        return event

    async def observed_copy(transcript, *args, **kwargs):
        order.append("copy")
        copying.set()
        # Under the old setup this is the first release signal: publication
        # crosses its stale snapshot, reproducing the original strict failure.
        # The repaired setup instead waits for the real publisher BEFORE copy.
        release.set()
        await asyncio.wait_for(durable.wait(), 15)
        return await copy(transcript, *args, **kwargs)

    def corrupt_copy(config_dir, parent_id, *args, **kwargs):
        result = fork(config_dir, parent_id, *args, **kwargs)
        # Mutate the REAL parent's file from the real copy worker, not the
        # predicate or a fabricated read result. The strict assertion must
        # still catch a fork that writes its parent after making a valid child.
        path = config_dir / "sessions" / parent_id / "transcript.jsonl"
        row = {
            "id": uuid.uuid4().hex,
            "ts": 0,
            "type": "custom",
            "payload": {"custom_type": "fork_mutation_probe", "details": {}},
        }
        with path.open("ab") as stream:
            stream.write((json.dumps(row) + "\n").encode())
        return result

    async def release_after_wait_or_copy():
        await asyncio.wait_for(entered.wait(), 15)
        tasks = [asyncio.create_task(waiting.wait()), asyncio.create_task(copying.wait())]
        try:
            done, _ = await asyncio.wait(tasks, timeout=15, return_when=asyncio.FIRST_COMPLETED)
            assert done, "fixture reached neither publication wait nor fork copy"
            release.set()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    monkeypatch.setattr(Session, "_publish_attention_outcome", held_publication)
    monkeypatch.setattr(Transcript, "fork_snapshot", observed_copy)
    monkeypatch.setattr(sys.modules[__name__], "_completion_publication_event", observed_witness)
    if mutate_copy:
        monkeypatch.setattr(fork_module, "fork_session", corrupt_copy)
    controller = asyncio.create_task(release_after_wait_or_copy())
    try:
        if mutate_copy:
            with pytest.raises(AssertionError, match="fork changed parent transcript"):
                await test_a_fork_cut_through_a_named_entry(
                    headless_tui_env, workspace, monkeypatch
                )
            print("Strict parent comparison rejected the real fork_mutation_probe write")
        else:
            await test_a_fork_cut_through_a_named_entry(headless_tui_env, workspace, monkeypatch)
        await controller
        assert entered.is_set() and waiting.is_set() and durable.is_set() and copying.is_set()
        assert order.index("publication-wait") < order.index("published") < order.index("copy")
        print(f"Named fork publication order: {order}")
    finally:
        release.set()
        controller.cancel()
        await asyncio.gather(controller, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_fork_cut_through_a_named_entry(
    headless_tui_env: Path, workspace: Path, monkeypatch
):
    """A fork taken AT a message — "fork the conversation from that point on".

    Its own test rather than a cell inside ``test_desktop_control_surface``, and
    that is structural: the neighbouring fork cells ride that test's whole
    fixture (goals, asides, an MCP server), any of which can fail for its own
    reason and mask this contract. What is claimed here is about BYTES on the
    child's own transcript file — the thing a renderer's filter would still hide
    even if the copy were wrong.

    The refusal cells DO pin their status now: they read the classification the
    control plane used to answer with an owner outage (see the comment at them),
    and the last one closes the runtime to keep the genuine owner-outage answer
    itself under test.
    """
    root = headless_tui_env
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    (root / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n"
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    runtime = handle = None
    try:
        await until(lambda: server.started)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=30
        ) as client:
            client.headers["Authorization"] = "Bearer " + token
            created = await client.post(
                "/v1/desktop/sessions", json={"request_id": request_id(), "cwd": str(workspace)}
            )
            assert created.status_code == 200, created.text
            sid = created.json()["result"]["session_id"]
            target = "/v1/desktop/sessions/" + sid
            # Generous tape, because the headless naming worker makes model calls
            # of its own through this same stream (see the interrupt test below):
            # pinning answers to exact indices lets the harness's bookkeeping,
            # rather than the contract under test, decide whether this passes.
            stream = ControlledStream(
                [text_turn(f"Answer {n}") for n in range(1, 4)] + [text_turn("Spare")] * 4
            )
            session = build_session(root / "sessions" / sid, stream, cwd=workspace)
            handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(workspace))
            runtime = RuntimeServer(handle, kind="daemon")
            await runtime.start_in_process()
            (root / "sessions" / sid / ".session.pid").write_text(str(os.getpid()))

            third_command = request_id()
            published = _completion_publication_event(session, third_command, monkeypatch)
            # Real turns, admitted through the route the composer uses.
            for text, command_id in zip(
                ("First question", "Second question", "Third question"),
                (request_id(), request_id(), third_command),
            ):
                admitted = await client.post(
                    target + "/messages", json={"request_id": command_id, "text": text}
                )
                assert admitted.status_code == 200, admitted.text

            # Named forks may run mid-turn, and streaming clears before the
            # turn's finally journals completion_attention. Quiesce this test's
            # last real producer BEFORE measuring copy immutability; otherwise
            # a legitimate completion append can masquerade as a fork write.
            # Keep the existing 15s fixture bound and the FULL byte comparison.
            await asyncio.wait_for(published.wait(), 15)
            parent_transcript = root / "sessions" / sid / "transcript.jsonl"
            parent_ids = _message_row_ids(parent_transcript)
            assert len(parent_ids) >= 3, parent_ids
            # A row with conversation on BOTH sides of it, so the cut has
            # something to keep and something to drop.
            cut_index = len(parent_ids) // 2
            parent_bytes = parent_transcript.read_bytes()
            sessions_before = sorted(p.name for p in (root / "sessions").iterdir())

            cut_fork = await client.post(
                target + "/fork",
                json={
                    "request_id": request_id(),
                    "boundary": "at_entry",
                    "entry_id": parent_ids[cut_index],
                },
            )
            assert cut_fork.status_code == 200, cut_fork.text
            assert cut_fork.json()["result"]["data"]["boundary"] == "at_entry"
            # The landed row rides the answer: a client can tell the fork started
            # where it pointed rather than having to diff the child's rows.
            assert cut_fork.json()["result"]["data"]["cut_entry_id"] == parent_ids[cut_index]
            cut_child = cut_fork.json()["result"]["data"]["session_id"]
            assert cut_child != sid
            # EQUALITY, not "contains": the child's conversation rows are exactly
            # the parent's prefix through the named entry, so nothing after it was
            # copied AND nothing before it was dropped.
            child_ids = _message_row_ids(root / "sessions" / cut_child / "transcript.jsonl")
            assert child_ids == parent_ids[: cut_index + 1], child_ids
            assert parent_transcript.read_bytes() == parent_bytes, "fork changed parent transcript"
            print(
                f"Fork at a named entry: {len(parent_ids)} parent rows -> "
                f"{len(child_ids)} child rows, exactly the prefix through "
                f"{parent_ids[cut_index]}; parent byte-unchanged"
            )

            # A point this conversation does not have REFUSES, and the refusal is
            # its OWN answer rather than an owner outage. This cell used to pin
            # nothing: the runtime's sentence came back on an unrecognised error
            # frame, the attach client re-raised it as a plain RuntimeError, and
            # this route's ladder could only read that as an unreachable owner — so
            # every fork refusal (the cut's own, and the pre-existing compaction
            # one) arrived as 503 runtime_unreachable, "reconnect and reconcile",
            # for a request the owner answered promptly and deliberately. The
            # classification carries the CAUSE (PR #1917's review/QA rounds), so
            # the status, the cause and the sentence are pinned here.
            before_refusal = sorted(p.name for p in (root / "sessions").iterdir())
            refused_fork = await client.post(
                target + "/fork",
                json={
                    "request_id": request_id(),
                    "boundary": "at_entry",
                    "entry_id": "ffffffffffffffffffffffffffffffff",
                },
            )
            assert refused_fork.status_code == 409, refused_fork.text
            refusal = refused_fork.json()["detail"]
            assert refusal["code"] == "fork_refused", refusal
            assert refusal["reason"] == "entry_unknown", refusal
            assert refusal["text"] == (
                "that message is not part of this conversation; "
                "pick a message from this session to fork from"
            ), refusal
            assert sorted(p.name for p in (root / "sessions").iterdir()) == before_refusal
            assert parent_transcript.read_bytes() == parent_bytes
            print(
                f"A foreign entry id: 409 {refusal['code']}/{refusal['reason']} — "
                f"{refusal['text']}"
            )

            # The ABSENT target is still the call this route has always made.
            whole_fork = await client.post(target + "/fork", json={"request_id": request_id()})
            assert whole_fork.status_code == 200, whole_fork.text
            assert whole_fork.json()["result"]["data"]["boundary"] == "next_safe"
            whole_child = whole_fork.json()["result"]["data"]["session_id"]
            assert (
                root / "sessions" / whole_child / "transcript.jsonl"
            ).read_bytes() == parent_bytes
            # ...and the cut added exactly one session and the refusal none.
            assert set(before_refusal) - set(sessions_before) == {cut_child}
            print(
                "No target: still boundary=next_safe, and the child is a byte-identical "
                "copy of the parent; a foreign entry id refused without creating anything"
            )

            # A CUT BEFORE THE NEWEST SUMMARY'S ANCHOR refuses too, in the runtime
            # and with its OWN cause: the child's whole history would be rows the
            # parent had summarized away, so the cut is refused rather than made
            # from the resurrected context. Driven against the live session by
            # recording a compaction whose anchor is the last row, then cutting at
            # the first — nothing but the transcript's own API is faked.
            await session._transcript.append_compaction(
                summary="earlier context, summarized away",
                first_kept_entry_id=parent_ids[-1],
                tokens_before=500,
            )
            anchored_bytes = parent_transcript.read_bytes()
            anchor_refusal = await client.post(
                target + "/fork",
                json={
                    "request_id": request_id(),
                    "boundary": "at_entry",
                    "entry_id": parent_ids[0],
                },
            )
            assert anchor_refusal.status_code == 409, anchor_refusal.text
            anchor_detail = anchor_refusal.json()["detail"]
            assert anchor_detail["code"] == "fork_refused", anchor_detail
            assert anchor_detail["reason"] == "before_anchor", anchor_detail
            assert anchor_detail["text"] == (
                "that message sits before the conversation's last summary; "
                "fork from a message after the summary instead"
            ), anchor_detail
            assert parent_transcript.read_bytes() == anchored_bytes
            print(
                f"A cut before the newest anchor: 409 {anchor_detail['code']}/"
                f"{anchor_detail['reason']} — {anchor_detail['text']}"
            )

            # A MALFORMED INTERIOR refuses the cut too, with its own cause. The
            # strict pairing check (``session._paired_prefix``'s strict arm, the
            # only strict caller being this snapshot) used to raise a bare
            # ``ValueError``, so a broken tool pairing reached the operator as the
            # same owner-outage 503 — advice that cannot change a pairing, under a
            # status claiming the owner was never reached. Built on the live
            # transcript: an assistant row whose call never gets its result,
            # followed by another row, then a cut past them.
            malformed_call = Message.assistant(
                "",
                tool_calls=[ToolCall(id="parked-call", name="bash", arguments={"command": "true"})],
            )
            await session._transcript.append_messages(
                [malformed_call, Message.user("a row after the unanswered call")]
            )
            malformed_ids = _message_row_ids(parent_transcript)
            broken_bytes = parent_transcript.read_bytes()
            broken = await client.post(
                target + "/fork",
                json={
                    "request_id": request_id(),
                    "boundary": "at_entry",
                    "entry_id": malformed_ids[-1],
                },
            )
            assert broken.status_code == 409, broken.text
            broken_detail = broken.json()["detail"]
            assert broken_detail["code"] == "fork_refused", broken_detail
            assert broken_detail["reason"] == "incomplete_tool_calls", broken_detail
            assert broken_detail["text"] == (
                "history has incomplete tool calls before later messages"
            ), broken_detail
            assert parent_transcript.read_bytes() == broken_bytes
            print(
                f"A malformed interior: 409 {broken_detail['code']}/"
                f"{broken_detail['reason']} — {broken_detail['text']}"
            )

            # A SECOND BOUNDARY FORK WHILE ONE IS ALREADY WAITING refuses with its
            # own cause — the ordinary gesture (a double-click, or two windows),
            # which used to arrive as the same owner-outage 503. A PARKED real turn
            # is what makes the state reachable at all: the refusal lives inside
            # the runtime's streaming arm, and ``request_fork`` is the very call
            # the first request makes before it waits.
            stream.block = True
            parked = await client.post(
                target + "/messages", json={"request_id": request_id(), "text": "park me"}
            )
            assert parked.status_code == 200, parked.text
            await asyncio.wait_for(stream.started.wait(), 15)
            assert session.is_streaming, "the turn must be in flight for this refusal"
            assert session.request_fork(root, on_complete=lambda *_: None) is False
            assert session.has_pending_fork()
            second = await client.post(target + "/fork", json={"request_id": request_id()})
            assert second.status_code == 409, second.text
            pending_detail = second.json()["detail"]
            assert pending_detail["code"] == "fork_refused", pending_detail
            assert pending_detail["reason"] == "fork_pending", pending_detail
            assert pending_detail["text"] == "A fork is already waiting for a safe boundary"
            print(
                f"A second boundary fork: 409 {pending_detail['code']}/"
                f"{pending_detail['reason']} — {pending_detail['text']}"
            )
            # Release the parked turn before teardown: the pending fork then lands
            # at its boundary, which is exactly what the refusal protected.
            await client.post(target + "/interrupt", json={"request_id": request_id()})
            await until(lambda: not session.is_streaming)
            stream.block = False

            # A GENUINELY UNREACHABLE OWNER STILL READS AS ONE, and this is the
            # cell that says the classification did not swallow that answer: with
            # the runtime closed the route sees a dead owner rather than an
            # enumerated refusal, and answers the owner-outage 503 (retryable,
            # "reconnect and reconcile") exactly as it did before this seam existed.
            await runtime.aclose()
            runtime = None  # the finally must not close it twice
            orphaned = await client.post(target + "/fork", json={"request_id": request_id()})
            assert orphaned.status_code == 503, orphaned.text
            assert orphaned.json()["detail"]["code"] == "runtime_unreachable", orphaned.text
            print("A closed runtime: 503 runtime_unreachable, not a fork refusal")
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, 30)
        listener.close()
        if runtime is not None:
            await runtime.aclose()
        if handle is not None:
            await handle.dispose()
