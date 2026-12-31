"""Prompt rendering for the new harness.

Why this exists
---------------
The legacy ``prompts.py`` kept every prompt as Python string constants (176 KB
of source, 19 vertical instruction blobs), which made prompts undiffable,
unhot-reloadable, and the main reason a classifier LLM call existed at all.
The rewrite externalizes prompt text to markdown templates in
``local_operator/prompts_md/`` and renders them with a deliberately tiny
handlebars-ish engine — no dependency, no partials, no helpers: just
``{{var}}``, ``{{#if var}}...{{/if}}``, and ``{{#each items}}...{{/each}}``.

Block layout and caching
------------------------
:func:`build_system_blocks` returns four desired blocks: standing instructions,
compact tool inventory, environment, and selected knowledge/session state.
Production Session builders persist the initial four blocks. Later changes
enter history as typed host-state records instead of rewriting that prefix.
Provider cache hierarchy is tools -> system -> messages: moving a changing
SYSTEM block later can preserve earlier system text, but still invalidates all
conversation after it. Resume and transcript forks recover the original bytes.
Consumers must preserve the block list so provider cache breakpoints remain
well-defined.

"""

from __future__ import annotations

import functools
import re
from collections.abc import Collection, Mapping, Sequence
from importlib.resources import files
from typing import Any, Literal, TypeAlias

from local_operator.harness.intent import intent_is_injected
from local_operator.harness.types import AgentTool

# ---------------------------------------------------------------------------
# Template engine
# ---------------------------------------------------------------------------

#: One template tag: ``{{name}}``, ``{{#if name}}``, ``{{#each name}}``,
#: ``{{/if}}``, ``{{/each}}``. Names may be dotted paths.
_TAG_RE = re.compile(r"\{\{\s*(#if\s+[\w.]+|#each\s+[\w.]+|/if|/each|[\w.]+)\s*\}\}")

#: A lexed template piece: literal text, or the body of one ``{{...}}`` tag.
Token: TypeAlias = "tuple[Literal['text', 'tag'], str]"

#: A parsed template node. ``text``/``var`` carry a payload string (the
#: literal, or the dotted data path); ``if``/``each`` carry the path plus the
#: body they guard or repeat. Kept as tuples rather than classes because the
#: renderer walks them in the hot path of every prompt build.
TextNode: TypeAlias = "tuple[Literal['text', 'var'], str]"
BlockNode: TypeAlias = "tuple[Literal['if', 'each'], str, list[Node]]"
Node: TypeAlias = "TextNode | BlockNode"

#: Compiled template cache keyed by template file name. Templates ship in the
#: package and never change at runtime, so one parse per name is enough.
_TEMPLATE_CACHE: dict[str, list[Node]] = {}


def _lookup(data: dict[str, Any], name: str) -> Any:
    """Resolve a dotted path against the data dict; missing -> ``None``."""
    current: Any = data
    for part in name.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _tokenize(text: str) -> list[Token]:
    """Split template text into ('text', str) / ('tag', str) tokens."""
    tokens: list[Token] = []
    pos = 0
    for match in _TAG_RE.finditer(text):
        if match.start() > pos:
            tokens.append(("text", text[pos : match.start()]))
        tokens.append(("tag", match.group(1)))
        pos = match.end()
    if pos < len(text):
        tokens.append(("text", text[pos:]))
    return tokens


def _parse(tokens: list[Token], index: int, terminators: tuple[str, ...]) -> tuple[list[Node], int]:
    """Recursive-descent parse of tokens into a node list.

    Nodes: ``("text", s)``, ``("var", name)``, ``("if", name, children)``,
    ``("each", name, children)``. Unbalanced blocks raise ``ValueError`` —
    templates are authored by us, so a malformed template is a build bug that
    should fail loudly, not render half-way: a stray closing tag is as much a
    bug as a missing one.
    """
    nodes: list[Node] = []
    while index < len(tokens):
        kind, value = tokens[index]
        if kind == "text":
            nodes.append(("text", value))
            index += 1
            continue
        tag = value
        if tag in terminators:
            return nodes, index
        index += 1
        if tag in ("/if", "/each"):
            raise ValueError(f"stray {{{{{tag}}}}} without a matching opener")
        if tag.startswith("#if "):
            name = tag[4:].strip()
            children, index = _parse(tokens, index, ("/if",))
            index += 1  # consume /if
            nodes.append(("if", name, children))
        elif tag.startswith("#each "):
            name = tag[6:].strip()
            children, index = _parse(tokens, index, ("/each",))
            index += 1  # consume /each
            nodes.append(("each", name, children))
        else:
            nodes.append(("var", tag))
    if terminators:
        raise ValueError(f"missing closing tag (expected {terminators[0]})")
    return nodes, index


def _render_nodes(nodes: list[Node], data: dict[str, Any], out: list[str]) -> None:
    for node in nodes:
        # Narrowing reads node[0] directly: assigning it to a local first
        # would not discriminate the tuple union for a type checker.
        if node[0] == "text":
            out.append(node[1])
        elif node[0] == "var":
            value = _lookup(data, node[1])
            if value is not None:
                out.append(str(value))
        elif node[0] == "if":
            if _lookup(data, node[1]):
                _render_nodes(node[2], data, out)
        elif node[0] == "each":
            items = _lookup(data, node[1])
            if not isinstance(items, (list, tuple)):
                continue
            for item in items:
                child = dict(data)
                if isinstance(item, dict):
                    child.update(item)
                child["this"] = item
                _render_nodes(node[2], child, out)


def render_string(template: str, data: dict[str, Any]) -> str:
    """Render template text against ``data`` (no file loading).

    Missing variables render as empty strings; ``{{#if}}`` on a missing or
    falsy value drops its body. Inside ``{{#each}}``, ``{{this}}`` is the
    current item and dict items also expose their keys as variables.
    """
    nodes, _ = _parse(_tokenize(template), 0, ())
    out: list[str] = []
    _render_nodes(nodes, data, out)
    return "".join(out)


def _read_template_text(name: str) -> str:
    """Read a template by name; resources first, filesystem fallback.

    The fallback matters for editable/dev installs where package-data wiring
    may not ship ``*.md`` through ``importlib.resources``.
    """
    try:
        return files("local_operator.prompts_md").joinpath(name).read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        from pathlib import Path

        return (Path(__file__).parent / "prompts_md" / name).read_text(encoding="utf-8")


def _load_template(name: str) -> list[Node]:
    nodes = _TEMPLATE_CACHE.get(name)
    if nodes is None:
        nodes, _ = _parse(_tokenize(_read_template_text(name)), 0, ())
        _TEMPLATE_CACHE[name] = nodes
    return nodes


def _complete_flag_pair(
    data: dict[str, Any], *, has_key: str, no_key: str, both_message: str
) -> dict[str, Any]:
    """Fill in the missing member of one ``has_*``/``no_*`` template pair.

    The pair mechanism is shared by two capabilities now (browser and console)
    because it is one problem: ``{{#if}}`` has no ``else`` and no negation, a
    missing key renders as falsy and drops its body with no marker, and a
    half-supplied pair therefore fails silently in both directions. The three
    legitimate states — tool present, host has no backend, role restricted — are
    the caller's to state; this only refuses the impossible one and derives an
    absent member from the member the caller DID state, because deriving cannot
    contradict them.
    """
    has = data.get(has_key)
    missing = data.get(no_key)
    if has and missing:
        raise ValueError(both_message)
    if has is None and missing is None:
        # Neither stated: the backendless arm, which is what `main` shipped
        # unconditionally and so is the safe thing for a probe or a test that
        # never had an opinion.
        return {has_key: False, no_key: True}
    if missing is None:
        # Only tool presence stated. A session that HAS the tool is on a host
        # with a backend, so the playbook is wrong; one that lacks it has said
        # nothing about the host, and the playbook is the conservative arm.
        return {no_key: not has}
    if has is None:
        # Only host capability stated. Never infer that a tool is present from
        # a working host — that is the M2 error in reverse, and it would put
        # usage prose in front of a session with no tool to use.
        return {has_key: False}
    return {}


#: ``system.md`` flags that gate prose ABOUT ONE TOOL on that tool being held,
#: each mapped to the tool names whose presence (any of them) keeps the prose.
#:
#: WHY: every paragraph below used to ship to every session whatever its tool
#: set, so a headless SDK run declared to ``read``/``web_search``/``web_fetch``
#: — the shape automation pipelines and head-to-head benchmarks use — paid on
#: every request for instructions about the library, todos, subagents, peer
#: sessions, tags, ``eval`` and the ask queue, none of which it could call. The
#: prose describes how to USE a tool, so a session without the tool loses
#: nothing by not reading it (the deciding-yourself guidance in "Deciding and
#: asking" is NOT gated: it is about judgement, not about ``ask``).
#:
#: CONSTRAINTS:
#: - MEMBERSHIP, never visibility, and a DEFERRED tool counts as held: it is
#:   callable through ``read tool://<name>``, so its usage prose is still true.
#:   ``build_system_blocks``'s ``tools`` already includes deferred tools (the
#:   inventory lists them on its "schema on demand" line).
#: - A session holding every tool renders byte-identical to the tree before
#:   this gate (the markers sit inline in the template), which is what keeps
#:   interactive sessions' cached prefix and the context-budget guard unmoved.
#: - ``wake``/``monitor`` share one sentence, so either keeps it (the
#:   conservative arm: the sentence names a tool rather than drop guidance).
#: - Absent from the data dict means True (``_resolve_system_md_flags``), the
#:   historical unconditional render for callers that pass no tool list.
TOOL_GATED_PROSE_FLAGS: dict[str, frozenset[str]] = {
    "has_library": frozenset({"library"}),
    "has_wake_monitor": frozenset({"wake", "monitor"}),
    "has_no_reply": frozenset({"no_reply"}),
    "has_eval": frozenset({"eval"}),
    "has_todo": frozenset({"todo"}),
    "has_jobs": frozenset({"jobs", "wait"}),
    "has_wait": frozenset({"wait"}),
    "has_subagents": frozenset({"task", "hub"}),
    "has_sessions": frozenset({"sessions", "send"}),
    "has_tags": frozenset({"tags"}),
    "has_ask": frozenset({"ask"}),
}

_FILE_TOOLS = frozenset({"read", "write", "edit", "glob", "grep"})
_SHELL_TOOLS = frozenset({"bash", "eval"})

#: ``system.md`` flags that gate prose ABOUT A CAPABILITY CLASS on the session
#: holding any tool of that class. Same derivation, same default and the same
#: deferred-counts-as-held rule as :data:`TOOL_GATED_PROSE_FLAGS`; kept in a
#: separate table only because a class names no single tool, so a reader of the
#: per-tool table is not left wondering which tool ``has_files`` is.
#:
#: WHY: #4318 gated prose about ONE tool, but most of what an MCP-only or
#: web-only session still paid for was prose about a whole capability it did not
#: have. Measured on the head-to-head benchmark's configuration (``lop exec
#: --tools mcp__bd_search,mcp__bd_fetch``, Bedrock Haiku 5.5, first request
#: captured on the wire): block 0 was 8,304 characters, 2,826 of which told the
#: model how to edit files, read ``guide://``/``skill://``/``tool://``/``spill://``
#: URLs, use a scratchpad, treat bang-mode commands, or not delete paths; the tool
#: inventory added 921 characters forbidding a browser engine / terminal
#: emulator install "via `bash`"; and the tail shipped a 69-character ``<mcps>``
#: hint pointing at ``mcp://`` URLs. Together 3,816 of the 10,666 system
#: characters (~1,470 tokens at 2.6 chars/token), re-read on every one of the
#: benchmark's 5-7 calls (Bedrock served its 3,620-token stable prefix as a
#: cache read on each); a model told about URLs it cannot open also risks
#: spending a call on one.
#:
#: THE CLASSES:
#: - ``has_files``: file tools; prose about editing, specific-tool preference and
#:   the scratchpad (whose ``scratchpad://`` paths the file tools accept).
#: - ``has_shell``: a command runner; the "do not install a browser engine /
#:   terminal emulator" notes (there is nothing to install with), and bang-mode
#:   provenance together with ``has_ask`` (``has_bang_line``).
#: - ``has_resources``: ``read``, the ONE tool that opens ``guide://``,
#:   ``skill://``, ``mcp://``, ``tool://`` and ``spill://`` URLs, so every
#:   pointer to one, and the knowledge-tail catalogues, need it.
#: - ``has_workspace``: files OR shell, i.e. the session can touch the local
#:   filesystem at all. The overwrite/delete safety rules and deliverable
#:   callouts ride this, NOT ``has_files``, so a ``bash``-only session keeps
#:   "never delete or move a path you did not create" (``rm`` needs no file tool).
#: - ``has_web``: ``web_search``/``web_fetch``; without them the always-on
#:   "look it up" principle names "your web search tools" (an MCP search server)
#:   instead of two tools the session does not hold (``no_web`` derives).
#:
#: CONSTRAINTS: membership over BUILT-IN names only. An MCP server's tool cannot
#: be classified by name (``mcp__fs_write`` might delete files), so a session
#: whose file access comes only through MCP is treated as having none; the
#: always-on destructive-operation approval rule still binds it. Every class
#: absent from the data dict means True, except ``has_workspace`` derives from
#: files OR shell when omitted. With no flags supplied both default True, so
#: the interactive tool set keeps the historical bytes (tested).
CAPABILITY_CLASS_FLAGS: dict[str, frozenset[str]] = {
    "has_files": _FILE_TOOLS,
    "has_shell": _SHELL_TOOLS,
    "has_resources": frozenset({"read"}),
    "has_workspace": _FILE_TOOLS | _SHELL_TOOLS,
    "has_web": frozenset({"web_search", "web_fetch"}),
}


#: Tools whose use needs the session's OWN id in the env block: ``sessions``
#: (recognising its own row) and ``send``/``tags`` (both take an exact local
#: session id, and the caller's own is a legitimate target). ``project`` is
#: absent on purpose: its ``session_id`` defaults to this session.
SESSION_ID_TOOLS: frozenset[str] = frozenset({"sessions", "send", "tags"})


def env_detail_flags(tool_names: Collection[str] | None) -> tuple[bool, bool]:
    """``(workspace lines, session id line)`` for the env block (wave 5 (f)).

    WHY: ``Platform``/``Python``/``Working directory`` describe the machine a
    shell or file tool acts on, and ``Session ID`` exists for the tools in
    :data:`SESSION_ID_TOOLS`. An MCP-only or web-only session paid ~180 chars
    of them on every request with nothing that could use them. ``None`` (a
    caller that states no tools) keeps every line, the historical shape. Same
    membership rule as the class flags: a deferred tool counts as held.
    """
    if tool_names is None:
        return True, True
    held = set(tool_names)
    return bool(CAPABILITY_CLASS_FLAGS["has_workspace"] & held), bool(SESSION_ID_TOOLS & held)


def tool_gated_prose_flags(tool_names: Collection[str]) -> dict[str, bool]:
    """``TOOL_GATED_PROSE_FLAGS`` and ``CAPABILITY_CLASS_FLAGS`` against one
    session's tool names."""
    held = set(tool_names)
    flags = {
        flag: bool(names & held)
        for flag, names in (TOOL_GATED_PROSE_FLAGS | CAPABILITY_CLASS_FLAGS).items()
    }
    # Synchronous-bash vs backgrounding guidance applies only when the session
    # holds BOTH ``bash`` and a background-job observer (``jobs`` or ``wait``),
    # never on ``eval``-only or ``bash``-without-``jobs``/``wait`` surfaces.
    flags["has_bash_jobs"] = "bash" in held and flags["has_jobs"]
    return flags


def _capability_layout_flags(seed: dict[str, Any]) -> dict[str, Any]:
    """Default the capability classes and derive the joins their gating needs.

    Absent class means True, except workspace derives from files OR shell (see
    ``CAPABILITY_CLASS_FLAGS``). The derived flags exist because ``{{#if}}``
    has no ``else``/``or``: the ``## Tools`` lead paragraph is a chain of
    inline sentences that each used to start with a separating space, which
    was safe only while the first sentence was unconditional. Now that it is
    gated, a sentence's space renders only when an earlier one did (the
    #4318-review R3 rule: no leading, trailing or double space), and each
    paragraph's blank-line break renders only when the paragraph has a body.
    A caller may state any of them; derivation fills only what is absent.
    """
    for flag in CAPABILITY_CLASS_FLAGS:
        if flag == "has_workspace":
            # Workspace safety follows either way to touch local state, including
            # direct render callers that provide class flags rather than tools.
            seed.setdefault(flag, bool(seed["has_files"] or seed["has_shell"]))
        else:
            seed.setdefault(flag, True)
    seed.setdefault("no_web", not seed["has_web"])
    if seed["has_web"] and seed["no_web"]:
        raise ValueError(
            "system.md: has_web and no_web cannot both be true — that names "
            "`web_search`/`web_fetch` and the generic search wording together."
        )
    # The workspace pair carries the WHOLE-ARM swaps of wave 5 (identity line,
    # "Verify results", the guardrail paragraph): a session that cannot touch
    # local state gets a short generic arm instead of code-change and
    # path-narrowing instructions it cannot follow. Paired like the web flags,
    # and for the same reason: ``{{#if}}`` has no ``else``.
    seed.setdefault("no_workspace", not seed["has_workspace"])
    if seed["has_workspace"] and seed["no_workspace"]:
        raise ValueError(
            "system.md: has_workspace and no_workspace cannot both be true — that "
            "ships the workspace and the generic arm of the same rule together."
        )
    # "This harness is Local Operator ... Trust code and guides" is advice to
    # go and READ code or guides about the runtime, so it needs a way to read
    # either. ``has_resources`` alone would drop it for a ``bash``-only session
    # that can still ``cat`` the source.
    seed.setdefault("has_harness_line", bool(seed["has_resources"] or seed["has_workspace"]))
    # Bang-mode provenance is NOT purely a shell fact (#4332 R1-m1): the TUI's
    # composer runs a user's `! cmd` whatever tools the model holds, and the
    # transcript then carries a ``bash`` call the model did not make. Those
    # are the hosts with an operator surface, which is where the ``ask`` hook
    # is wired; a headless exec/SDK run or a delegated child has neither that
    # surface nor (without ``bash``) any way to re-run the command, so the
    # three lines are dead weight there.
    seed.setdefault("has_bang_line", bool(seed["has_shell"] or seed["has_ask"]))
    seed.setdefault("no_subagents", not seed["has_subagents"])
    if seed["has_subagents"] and seed["no_subagents"]:
        raise ValueError(
            "system.md: has_subagents and no_subagents cannot both be true — that "
            "names the reviewer/architect/designer subagents and the plain wording."
        )
    seed.setdefault("wake_joins", bool(seed["has_files"] or seed["has_resources"]))
    seed.setdefault("no_reply_joins", bool(seed["wake_joins"] or seed["has_wake_monitor"]))
    seed.setdefault("notify_joins", bool(seed["no_reply_joins"] or seed["has_no_reply"]))
    seed.setdefault("has_tools_lead", bool(seed["notify_joins"] or seed.get("has_notify")))
    seed.setdefault("has_bash_jobs", bool(seed["has_shell"] and seed.get("has_jobs", True)))
    seed.setdefault("eval_joins", bool(seed["has_bash_jobs"] or seed.get("has_wait", True)))
    seed.setdefault(
        "spill_joins",
        bool(seed["has_bash_jobs"] or seed.get("has_wait", True) or seed["has_eval"]),
    )
    seed.setdefault(
        "has_spill_line",
        bool(
            seed["has_bash_jobs"]
            or seed.get("has_wait", True)
            or seed["has_eval"]
            or seed["has_resources"]
        ),
    )
    seed.setdefault("has_scratch_line", bool(seed["has_files"] or seed["has_resources"]))
    # Interactive resource catalog prose (`guide://`, `skill://`, `<guides>`,
    # `<skills>`). Follows `has_resources` when omitted so existing callers and
    # tests keep byte-identical output; callers opting out via
    # `include_resources_catalog=False` suppress interactive catalogs while
    # keeping `has_resources` True for `spill://`, `scratchpad://`, and `tool://`.
    if "has_resources_catalog" not in seed:
        seed["has_resources_catalog"] = bool(seed["has_resources"])
    else:
        seed["has_resources_catalog"] = bool(
            seed["has_resources_catalog"] and seed["has_resources"]
        )
    has_deferred_mcps = bool(seed.get("has_deferred_mcps", False) and seed["has_resources"])
    seed["has_deferred_mcps"] = has_deferred_mcps
    seed.setdefault(
        "has_resources_section",
        bool(seed["has_resources_catalog"] or has_deferred_mcps),
    )
    seed.setdefault(
        "has_mcps_line",
        bool(seed["has_resources_catalog"] or has_deferred_mcps),
    )
    seed.setdefault("has_desktop_deliverables", bool(seed["has_workspace"]))
    seed.setdefault("has_interactive_host", True)
    seed.setdefault("no_interactive_host", not seed["has_interactive_host"])
    if seed["has_interactive_host"] and seed["no_interactive_host"]:
        raise ValueError(
            "system.md: has_interactive_host and no_interactive_host cannot both be true — "
            "that ships the interactive-host and headless arms together."
        )
    return seed


def _resolve_system_md_flags(data: dict[str, Any]) -> dict[str, Any]:
    """Complete ``system.md``'s capability flag pairs, or refuse an impossible one.

    ``{{#if}}`` has no ``else`` and no negation, so each capability's sections are
    gated by a PAIR of flags — and a pair is easy to half-supply. A missing key
    renders as falsy and drops its body with no marker in the output, so the
    mistake is silent in both directions:

    - ``{}`` rendered a prompt with NEITHER browser section, ~1.5k characters
      lighter than any real session's;
    - supplying only ``has_browser=True`` and DEFAULTING the other flag shipped
      BOTH — the usage prose plus the browserless setup playbook, 686
      characters asserting the negation of what the same prompt just said.

    The second is why this derives rather than merging defaults: a default is a
    claim about the world, and the conservative claim for an absent pair is not
    the conservative claim for a half-supplied one. Deriving the missing member
    from the one the caller actually stated cannot contradict them.

    THREE states are legitimate, so a pair is NOT a plain negation and must not
    be collapsed into one flag (see ``build_system_blocks``):

    ==================  ===========  ============  ===========================
    state               has_browser  no_browser    meaning
    ==================  ===========  ============  ===========================
    tool present        True         False         usage prose
    host has no backend False        True          setup playbook
    role restricted     False        False         neither; host is fine
    ==================  ===========  ============  ===========================

    The console pair has the same three states and its own copy; it is completed
    here so ONE call site cannot ship one pair and forget the other, which is
    exactly the failure the browser pair's history records.

    The ask pair is completed here for the same reason and is the one pair whose
    state is NOT the caller's to state: whether ``ask`` queues is a PROCESS fact
    (``asks.policy``, read once at import), and the QUEUED arm is what the
    deployed default renders (the flip landed 2026-10-03; ``LOP_ASK_NONBLOCKING=0``
    is the kill switch back to blocking). It is therefore seeded from the mode —
    rather than left to ``_complete_flag_pair``'s absent-pair default, which would
    only coincide with the mode by luck — so a process in either mode renders the
    paragraph that is true of it and never the other one. A caller may still pass
    the pair explicitly (a test rendering the other arm); passing both members
    TRUE is refused, and so is stating both FALSE — see the guard below, which
    exists because this pair has TWO states where browser and console have three.
    """
    seed = dict(data)
    if "ask_queued" not in seed and "ask_inline" not in seed:
        seed["ask_queued"] = _ask_queue_queued()
    # TOOL-GATED PROSE (see ``TOOL_GATED_PROSE_FLAGS``): an ABSENT flag means
    # "the caller did not say", and the historical answer to that is the prose
    # shipping — every one of these paragraphs was unconditional before the
    # gate existed. Defaulting to True keeps every caller that never heard of
    # the gate (a test rendering ``{}``, a probe) on its exact old bytes; only
    # ``build_system_blocks``, which derives each flag from tool membership,
    # turns one off. The derived layout flags follow from their members so a
    # caller stating one member cannot leave a stray blank line behind.
    for flag in TOOL_GATED_PROSE_FLAGS:
        seed.setdefault(flag, True)
    # ``has_intent`` (the ``i`` narration rule) is derived from tool SCHEMAS by
    # ``build_system_blocks``, never from names; absent keeps the historical
    # render like every flag above.
    seed.setdefault("has_intent", True)
    seed = _capability_layout_flags(seed)
    seed.setdefault("no_ask", not seed["has_ask"])
    if seed["has_ask"] and seed["no_ask"]:
        raise ValueError(
            "system.md: has_ask and no_ask cannot both be true — that ships the "
            "ask mechanics and the no-ask fallback line together."
        )
    seed.setdefault(
        "has_peer_line",
        bool(seed["has_subagents"] or seed["has_sessions"] or seed.get("has_bridge")),
    )
    # The bridge sentence is INLINE after the subagents/sessions sentences, so
    # its separating space belongs to it only when one of them precedes it:
    # unconditional, a bridge-holding session without ``sessions`` rendered a
    # line starting with a space (or a double space after the subagents
    # sentence) — #4318 review R3. The sessions sentence does the same off
    # ``has_subagents`` inline in the template.
    seed.setdefault("has_bridge_joins", bool(seed["has_subagents"] or seed["has_sessions"]))
    seed.setdefault("has_peer_paragraph", bool(seed["has_peer_line"] or seed["has_tags"]))
    resolved = {
        **seed,
        **_complete_flag_pair(
            seed,
            has_key="has_browser",
            no_key="no_browser",
            both_message=(
                "system.md: has_browser and no_browser cannot both be true — that "
                "ships the browser usage prose and the browserless setup playbook "
                "together. Pass the pair from build_system_blocks, or pass just "
                "one and let it derive."
            ),
        ),
        **_complete_flag_pair(
            seed,
            has_key="has_console",
            no_key="no_console",
            both_message=(
                "system.md: has_console and no_console cannot both be true — that "
                "ships the console usage prose and the consoleless prohibition "
                "together, so the prompt would describe a tool it has just said "
                "does not exist. Pass the pair from build_system_blocks, or pass "
                "just one and let it derive."
            ),
        ),
        **_complete_flag_pair(
            seed,
            has_key="ask_queued",
            no_key="ask_inline",
            both_message=(
                "system.md: ask_queued and ask_inline cannot both be true — that "
                "ships the queued-ask paragraphs and the blocking-ask paragraph "
                "together, so the prompt would describe the same call two "
                "contradictory ways. Pass at most one; the other derives."
            ),
        ),
    }
    # ...AND NEITHER MAY BOTH BE FALSE, which the shared helper above cannot
    # refuse for us: it is written for the browser/console pairs, which have a
    # THIRD legitimate state (a role whose allowlist omits the tool has neither
    # the tool nor a backendless host) and therefore pass both-false straight
    # through. The ask pair has no such arm — a session either queues an ask or
    # blocks on it — so both-false renders NEITHER `{{#if}}` body: the paragraph
    # that tells the model what a call to `ask` does, when the answer comes back
    # and what a receipt is not simply vanishes, with no marker (measured on the
    # unfixed tree: 132 characters of ask instruction, and only a length delta
    # to show for it). Refused as loudly as both-true, and the message names the
    # way out rather than only the fault.
    if not resolved["ask_queued"] and not resolved["ask_inline"]:
        raise ValueError(
            "system.md: ask_queued and ask_inline cannot both be false — that "
            "drops BOTH ask paragraphs, so the prompt describes neither the "
            "queued nor the blocking call and a model reading it learns nothing "
            "about `ask`. State the mode you mean, or omit the pair: "
            "asks.policy seeds it from this process's mode."
        )
    return resolved


def render_template(name: str, data: dict[str, Any]) -> str:
    """Render the named template file from ``local_operator/prompts_md/``.

    Loading goes through ``importlib.resources`` so the templates work from
    installed wheels too, not only source checkouts.

    ``system.md``'s browser flags are completed by
    :func:`_resolve_system_md_flags`, so a half-supplied pair can never render
    two contradictory sections and an absent one renders a prompt a real
    session could have.
    """
    if name == "system.md":
        data = _resolve_system_md_flags(data)
    out: list[str] = []
    _render_nodes(_load_template(name), data, out)
    return "".join(out)


# ---------------------------------------------------------------------------
# System prompt blocks
# ---------------------------------------------------------------------------


#: Spellings of the closing tag that a language model reads as a close, since
#: the consumer is a model rather than a strict parser: mixed case, whitespace
#: either side of the slash, a hyphen or space or repeat for the underscore, and
#: a trailing self-closing slash. Neutralized before interpolation because an
#: AGENT PROFILE prompt reaches this string and ``import_agent`` copies that
#: verbatim out of a downloaded marketplace archive, so a third-party agent
#: could otherwise close the tag early and have its remainder render as though
#: it were packaged prompt.
#:
#: NOT exhaustive, and deliberately not claimed to be: a blocklist of spellings
#: is a losing game against homoglyphs. Zero-width separators inside the name
#: are covered below; a fullwidth or Cyrillic lookalike letter is not, and
#: normalizing the operator's own prose to catch it costs more than it buys.
#: The escape is defence-in-depth on prompt text, not an authorization
#: boundary; nothing downstream trusts the delimiter for a security decision.
_ZERO_WIDTH = r"\u200b-\u200f\u2060\ufeff"
_CLOSING_TAG_RE = re.compile(
    rf"<[\s{_ZERO_WIDTH}]*/[\s{_ZERO_WIDTH}]*user[\s{_ZERO_WIDTH}_-]*instructions"
    rf"[\s{_ZERO_WIDTH}]*/?[\s{_ZERO_WIDTH}]*>",
    re.IGNORECASE,
)


#: The heading that opens the tool-inventory block. Exported because the block
#: is the one part of the prompt that must track SESSION state rather than the
#: builder's arguments: ``Session`` re-renders it from its live inventory and
#: identifies the block to replace by this prefix (see
#: ``Session._reconcile_tool_inventory``). Changing the heading here without
#: changing it there would silently stop that reconciliation.
TOOL_INVENTORY_HEADING = "## Available tools"


def render_tool_inventory_block(
    tools: Sequence[AgentTool],
    *,
    host_has_browser: bool | None = None,
    host_has_console: bool | None = None,
    deferred: Collection[str] = (),
    include_absence_notes: bool = True,
) -> str:
    """The complete "## Available tools" block for ``tools``.

    Split out of :func:`build_system_blocks` so the session can re-render this
    ONE block against the inventory it is actually about to advertise, without
    rebuilding (or re-anchoring) the rest of the prompt. Two renderers would
    drift, and the browser note is exactly the kind of thing that gets updated
    in one place and forgotten in the other.

    ``host_has_browser`` carries the caller's already-computed host probe so
    the three-state diagnosis documented in :func:`build_system_blocks` is
    decided identically here, and the session's own re-render DOES pass it —
    from the provider's construction-time pair, which
    ``Session._reconcile_tool_inventory`` reads off the system-blocks provider —
    so the block-1 note and the block-0 prose cannot disagree about an answer
    that moves with a heartbeat. Left as ``None`` (a host's own provider, a
    benchmark's fixed blocks, a bare ``lambda``) it is probed once via
    :func:`_host_browser_backend_available`; that probe is the only way to tell
    state 2 (the HOST has no backend, so the setup playbook applies) from
    state 3 (the host is fine and only this ROLE lacks the tool), and
    conflating them tells a subagent to install a backend its host already has.

    ``host_has_console`` is the same argument for the console, whose pair of
    notes has the same two absence diagnoses. Both probes are MEMBERSHIP
    questions about the tool list, never about visibility: a hidden tool is
    still callable, and telling the model a capability does not exist while one
    answers would be worse than saying nothing.

    ``deferred`` names the tools whose schema is NOT in the request's tools
    array until activated (``tools/deferral.py``). They leave the bullet list
    and appear instead on ONE "schema on demand" line with a purpose phrase
    each, because a bare name with no schema behind it gives the model no
    reason to reach for the tool. The line lists the DEFERRABLE set, never
    the still-unpublished remainder, so an activation does not move this
    block (and costs no ``[session-state]`` delta).
    """
    block = f"{TOOL_INVENTORY_HEADING}\n\n{_render_tool_inventory(tools, deferred)}"
    if not include_absence_notes or not (
        CAPABILITY_CLASS_FLAGS["has_shell"] & {tool.name for tool in tools}
    ):
        # Every absence note below forbids SUBSTITUTING a browser engine or a
        # terminal emulator — an install only a command runner can attempt — and
        # redirects to `bash`. A session with no shell can do neither, so the
        # notes (921 of the 973 characters of this block on the MCP-only
        # benchmark session) only name a tool it does not hold; the names list
        # above already says what exists. See CAPABILITY_CLASS_FLAGS.
        return block
    # Membership, not visibility, for both capabilities; see the docstring.
    if host_has_browser is None:
        host_has_browser = _host_browser_backend_available()
    # Same prohibition either way; only the DIAGNOSIS differs. See the
    # three-state comment in build_system_blocks and _ROLE_HAS_NO_BROWSER_NOTE.
    if not any(tool.name == "browser" for tool in tools):
        block += _ROLE_HAS_NO_BROWSER_NOTE if host_has_browser else _no_browser_note()
    if not any(tool.name == "console" for tool in tools):
        if host_has_console is None:
            host_has_console = _host_console_available()
        block += _ROLE_HAS_NO_CONSOLE_NOTE if host_has_console else _NO_CONSOLE_NOTE
    return block


def _render_tool_inventory(tools: Sequence[AgentTool], deferred: Collection[str] = ()) -> str:
    """One line per visible tool: the NAME only, deliberately.

    NAMES ONLY — do not "restore" the descriptions here. This block used to
    emit ``- {name}: {tool.description}``, which shipped every description a
    SECOND time: the provider tools array already carries ``tool.description``
    verbatim for each tool, and it is the copy the model actually dispatches
    against. Measured on the 24-tool default surface, all 24 descriptions were
    byte-identical duplicates, costing 9,995 characters (~3,600 billed tokens
    at this surface's measured 2.78 chars/token) on every single request for
    text the model had already been given.

    The names are kept rather than dropping the block outright. Deleting it
    saves only a further 206 characters (the measured body over 24 tools) and
    forfeits the one thing the tools array does not present as prose: a single
    flat "these tools exist" anchor the model can scan when deciding whether a
    capability is available at all.

    Note the descriptions are NOT one-line and never were — ``browser`` and
    ``ask`` run to several hundred tokens each — which is why duplicating them
    was expensive rather than merely redundant.

    ``deferred`` tools are the ONE sanctioned exception to the names-only rule,
    and the reason is the rule's own premise: a name earns its line because the
    ``tools`` array already carries the description beside it, which is NOT true
    of a deferred tool — its schema is absent, so a bare name would give the
    model no reason to reach for it. They therefore get a purpose PHRASE on the
    single "schema on demand" line (``tools/deferral.py``), never a description.

    Filtered on ``hidden`` ALONE. While a line was ``- {name}: {description}``
    a description-less tool was rightly skipped, since its line would have
    trailed a bare colon; now that the line is just the name there is nothing
    wrong with it, and dropping it hides a real, callable tool from the only
    list that says what exists. MCP servers may legitimately omit a
    description, so this is reachable rather than theoretical.
    """
    held = {tool.name for tool in tools}
    deferred_held = [name for name in deferred if name in held]
    listed = "\n".join(
        f"- {tool.name}" for tool in tools if not tool.hidden and tool.name not in deferred_held
    )
    if not deferred_held:
        return listed
    # Lazy import: the deferral module is a leaf, but this keeps the prompt
    # builder's import surface what it was for every caller passing nothing.
    from local_operator.tools.deferral import render_deferred_tools_line

    return f"{listed}\n\n{render_deferred_tools_line(deferred_held)}"


#: Appended to the tool inventory when the session has no browser tool and the
#: HOST has no browser host either (no desktop-app tab, no paired extension, no
#: cmux panel). An absence reads as "arrange your own". Measured: asked for
#: before/after screenshots of a local dev server, a session wrote a playwright
#: script and spent 23 s on ``playwright install chromium``. A downloaded
#: browser cannot carry the user's logins and the user cannot reach into it, so
#: it is not a smaller version of the real thing; it is a dead end that looks
#: like progress. Naming the absence and the reason costs three lines and only
#: ships when the tool is genuinely missing — the inventory is never told about
#: a tool that cannot work. (It used to say only cmux could host a browser; the
#: desktop app and the extension have hosted one since, so it names all three.)
_NO_BROWSER_NOTE = (
    "\n\nThis session has NO browser tool: no browser host is connected on this "
    "host (the desktop app's tab, a paired extension or a cmux panel). Do not "
    "substitute one — never install or script a browser engine (playwright, "
    "puppeteer, a downloaded Chromium) to load a page or capture a screenshot. "
    "For page text use `bash` with curl; when a task genuinely needs a rendered "
    "screenshot, say it is unavailable and why."
)

#: The same absence on a HEADLESS MESH NODE (Linux, a mesh member, no desktop
#: discovery record, no graphical session). The user-machine rule above protects
#: a person's browser, logins and screen; a node has none of those, and it has
#: exactly ONE sanctioned browser — the node-managed one ``lop browser setup
#: --node`` installs (signed vendor package, pinned, supervised, loopback-only),
#: which the operator must authorise because it installs software on their
#: node. The "never" stays for everything else: a playwright download on a node
#: is just as unsupervised and unpinned as on a laptop. And the browser tool is
#: createIf-gated at session construction, so a session that predates the setup
#: never gets it — the note says to start a new one rather than leaving the
#: model to wonder why a working install does not show up.
#:
#: Round 1 (PR #3935) added three clauses, each closing a dead end measured in
#: review: what counts as the operator's authorisation (U3 — it was never
#: defined, so an agent would stall or author it itself); a fresh install runs
#: for minutes, longer than a default `bash` timeout (U2); and how a site gets
#: approved there, because a headless Chrome cannot present the popup (U1) —
#: the operator answers a card on their own device instead, signed with their
#: key (#3938).
#: Round 2 (U14): the operator asked for agents to "be able to install a
#: browser when needed for visual testing", so a STANDING instruction to that
#: effect counts as well as one naming this node — quoted with its date, since
#: the install record is the audit trail.
_NO_BROWSER_NODE_NOTE = (
    "\n\nThis session has NO browser tool. This is a headless node: its only "
    "sanctioned browser is the node-managed one — `lop browser setup --node` "
    "(guide://browser 'Headless nodes'), run only with the operator's "
    "authorisation: an explicit instruction naming this node, or a standing "
    "operator instruction that agents on the mesh's nodes may install the "
    "node-managed browser when visual or end-to-end testing needs one; quote it "
    "and its date in `--authorised-by '<who, when>'`. A fresh install takes "
    "minutes: run it with a timeout of at least 900 s or in the background. A "
    "session started before setup never gets the tool, so start a new one after; "
    "each site it opens then needs the operator's approval, which they answer on "
    "their own device and sign (guide://browser 'On a headless node'). "
    "Never install or script any other browser engine (playwright, puppeteer, a "
    "downloaded Chromium)."
)


@functools.lru_cache(maxsize=1)
def _host_is_headless_node() -> bool:
    """Whether this host is a headless mesh node, read ONCE per process.

    Cached for the reason :func:`host_capability_probes` is read once: the
    inventory note reaches a cached prompt prefix, and a probe that moved
    between renders would reprice live sessions. Node-ness (Linux, mesh
    membership, no desktop) does not change under a running process in any way
    a session should observe mid-flight. Never raises: a probe failure answers
    "not a node", which ships the user-machine note — the stricter text.
    """
    try:
        from local_operator.browser_bridge.node_host import is_headless_node

        return bool(is_headless_node())
    except Exception:  # noqa: BLE001 — prompt rendering must never break
        return False


def _no_browser_note() -> str:
    """The host-has-no-browser note for THIS host: the node or the user variant."""
    return _NO_BROWSER_NODE_NOTE if _host_is_headless_node() else _NO_BROWSER_NOTE


#: The same prohibition for a session whose ROLE was not given the browser
#: tool on a host that HAS one — a ``reviewer``/``scout``/``manager``/
#: ``architect`` subagent, whose seed allowlist omits it.
#:
#: A separate string because :data:`_NO_BROWSER_NOTE` asserts a fact about the
#: HOST ("no cmux CLI is reachable on this host") that is simply false here,
#: and the setup playbook it pairs with would invite a read-only child to walk
#: the operator through an install it does not need and could not use. The
#: no-install rule still applies — the playwright dead end is just as
#: available to a restricted child — so the prohibition is kept and only the
#: false diagnosis is dropped. Says who to ask instead, because unlike a
#: browserless host this capability genuinely exists and is one delegation
#: away.
_ROLE_HAS_NO_BROWSER_NOTE = (
    "\n\nThis session was not given the browser tool. A browser IS available on "
    "this host — it is simply not part of this role's tool set — so never "
    "install or script a browser engine (playwright, puppeteer, a downloaded "
    "Chromium) to load a page or capture a screenshot. For page text use "
    "`bash` with curl; when a task genuinely needs a rendered page or "
    "screenshot, say so and let the delegating session take it."
)

#: Appended to the tool inventory when the session has no console tool and the
#: APP cannot serve one either. A three-line prohibition rather than a setup
#: playbook, and deliberately NOT a copy of the browser's shape: the browser is
#: installable in a minute, while the console needs the desktop app — telling the
#: model to go and arrange it would be an invitation to the dead end the
#: playwright incident was (design ui-console-tab §14.5).
_NO_CONSOLE_NOTE = (
    "\n\nThis session has no `console` tool: the console runs inside the Local "
    "Operator desktop app and is not something this host can start or install. "
    "Do not try to arrange a terminal another way — never install or script a "
    "terminal emulator to stand in for it, and never treat another window's "
    "terminal (Terminal.app, iTerm, cmux, ssh) as though it were the Local "
    "Operator console. Use `bash` for commands; if a task genuinely needs a "
    "full-screen TUI or a process that outlives the call, say that is "
    "unavailable and why."
)

#: The same prohibition for a session whose ROLE was not given the console tool
#: on a host whose app DOES have one — the ``reviewer``/``scout``/``manager``/
#: ``architect`` seeds, whose allowlists omit it exactly as they omit the
#: browser. A separate string for the reason the browser's pair needed one:
#: :data:`_NO_CONSOLE_NOTE` asserts a fact about the HOST that is false here, and
#: a child told its app has no console would answer a user's question about a
#: console surface with a wrong diagnosis — the defect ``prompts_api`` already
#: records for the browser.
_ROLE_HAS_NO_CONSOLE_NOTE = (
    "\n\nThis session was not given the `console` tool. The Local Operator "
    "desktop app's console IS available on this host — it is simply not part of "
    "this role's tool set — so never install or script a terminal emulator to "
    "stand in for it, and never treat another window's terminal as though it "
    "were this one. Use `bash` for ordinary commands, and when a task genuinely "
    "needs an interactive terminal, say so and let the delegating session take "
    "it."
)


def _host_browser_backend_available() -> bool:
    """Whether THIS HOST could drive a browser at all, ignoring tool lists.

    Distinct from "the browser tool is in my list": a restricted-role subagent
    on a fully browser-capable host has no ``browser`` tool but must not be
    told the host lacks a backend. Reads the same probes the createIf builder
    uses, ALL THREE of them: a predicate naming fewer hosts than the gate it
    mirrors tells a restricted child "no browser host is connected" on a host
    that withheld nothing but this tool — the false diagnosis this note exists
    to prevent, and one that became reachable as soon as the surface gained the
    app's browser host, which is the only host that answers on an app-only
    machine.

    Imported lazily and defensively: this is prompt rendering, which must never
    fail because a capability probe raised. A probe failure degrades to "no
    backend", which is the conservative answer — it ships the setup playbook,
    the same text ``main`` shipped unconditionally.
    """
    try:
        from local_operator.tools.builtin import (
            bridge_browser_advertisable,
            cmux_browser_available,
            ui_browser_advertisable,
        )

        return bool(
            cmux_browser_available() or bridge_browser_advertisable() or ui_browser_advertisable()
        )
    except Exception:  # noqa: BLE001 — prompt rendering must never break
        return False


def _host_console_available() -> bool:
    """Whether THIS HOST's app could serve a console at all, ignoring tool lists.

    The exact counterpart of :func:`_host_browser_backend_available`, and it
    exists for the same defect: a restricted-role child (``reviewer``,
    ``scout``, ``manager``, ``architect`` — whose seed allowlists omit
    ``console`` just as they omit ``browser``) must be told that the capability
    EXISTS but was not granted, not that the app has none. The two diagnoses
    lead to opposite actions, and the wrong one is the one a user's question
    about a console surface gets answered with.

    ONE probe, because the console has exactly one host: the desktop app's
    console capability bit in its discovery record. Same lazy, defensive import
    as the browser's probe, and the same conservative degradation — a probe that
    raises ships the absence note, which is the honest arm when nothing can be
    confirmed.
    """
    try:
        from local_operator.tools.builtin import ui_console_advertisable

        return bool(ui_console_advertisable())
    except Exception:  # noqa: BLE001 — prompt rendering must never break
        return False


def host_capability_probes() -> tuple[bool, bool]:
    """This HOST's capability answer, read ONCE per session: (browser, console).

    The host half of the three-state browser/console diagnosis — the answer that
    separates "this host has no backend" from "this role's allowlist omits the
    tool" (see :func:`_host_browser_backend_available`). Both probes read the
    desktop app's discovery record, which accepts a STALE-but-ALIVE heartbeat, so
    the answer moves on a timer nobody in this process controls.

    THAT is why callers take it at construction and pass it back in. Block 0 is
    the one block whose change makes the session start a NEW persisted prefix
    epoch (:meth:`local_operator.session.session.Session._prepare_system_blocks`),
    and because the probes used to be re-read on every render, a heartbeat-age
    flip bought every live session on the machine a cold cache: two sessions
    flipped at 11:34:22/11:34:25 and reverted at 11:37:00/11:37:33, measured as
    cache_read 47,616 -> 3,968 and 66,816 -> 50,304. The epoch path is reserved
    for AUTHORITY — edited instructions, repo guidance, a newer packaged prompt —
    and a liveness probe is not authority.

    The accepted cost is one stale sentence inside a live session, and it has a
    DIRECTION, which is the part a future reader needs: taking the answer once
    at construction can go stale only in the ARRIVE-LATE case — a session built
    while the desktop app was down keeps shipping the "no backend, do that setup
    with the user" arm after the app appears. A capability that DEPARTS
    mid-session is the other direction and is unaffected in substance: the tool
    MEMBERSHIP half (``has_browser``/``has_console``) is derived per render, and
    every call path re-probes and refuses (the console refuses per action when
    the host's console bit is off). So the sentence can only ever be wrong about
    the HOST, and never about what this session may do — which is what makes it
    a sentence rather than a capability. QA round 1 measured that residue
    directly (its scenario E, Q-1).
    """
    return (_host_browser_backend_available(), _host_console_available())


#: The CHANNEL half of the ``<interactivity>`` block: how THIS session can put a
#: question in front of a person.
#:
#: Stated by the CALLER, because only the caller knows it: ``ask`` is createIf-gated
#: on the host's ask hook (``build_ask_tool``), and ``hub`` is not a discriminator —
#: a top-level session holds its own ``hub`` (it is how ITS children reach it), so
#: "the inventory lists hub" cannot tell a delegated child from a parent. What a
#: child's ``hub`` reaches is the operator, one hop out; what a top-level session's
#: ``hub`` reaches is its own subagents.
#:
#: Both values are STABLE for a session's life, so the chosen body cannot churn a
#: block inside the persisted prefix. A reader must never be told to use a tool it
#: does not have: the round-1 reviews found the positive body advising a SUBAGENT to
#: use ``ask`` (absent from its inventory, and from every child's) and an
#: ``exec``/scheduler reader to use a tool it never had either.
CHANNEL_ASK = "ask"
CHANNEL_HUB = "hub"
CHANNEL_NONE = "none"

#: Attached, and this session owns an ``ask`` hook (the TUI, the desktop app):
#: the original positive body, unchanged. A supervised ``exec --control`` run has
#: the hook too, but it installs no runtime probe (§3.1), so it renders NO block —
#: the hook and the measurement are different facts.
_INTERACTIVITY_ATTACHED_ASK = """<interactivity>
An interface is attached to this session, so a question you ask WILL be
presented to the operator: `ask` puts it on that surface and waits for the
answer, parked for hours if necessary.

- Ask when the answer is genuinely the operator's to give, and not otherwise.
- The question is presented even if nobody is looking at this exact moment. It
  waits; it is not lost. A slow answer is not a refusal, and it is not a reason
  to decide on the operator's behalf.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

#: Attached, this session owns an ``ask`` hook, and ``ask`` QUEUES (design §6
#: D6). Same two measured facts as the body above, and the ONLY difference is
#: what the ask does to the turn — so the pair is kept side by side rather than
#: derived, because the two must not drift into describing the same call.
#:
#: Three consequences a reader cannot infer from the blocking body, and each is
#: one line, in the order it matters: the call is not the answer; a receipt is
#: not consent (design risk 1 — this is the body read by the sessions most
#: likely to be mid-task); and the turn must not be spent idling for it.
_INTERACTIVITY_ATTACHED_ASK_QUEUED = """<interactivity>
An interface is attached to this session, so a question you ask WILL be
presented to the operator: `ask` queues it and returns at once, and the answer
arrives later as a turn of its own.

- Ask when the answer is genuinely the operator's to give, and not otherwise.
- A receipt is not consent: until the answer arrives, do not run anything the
  ask was meant to authorise.
- Do not idle on it. Continue with work that does not depend on the answer; if
  nothing else remains, end the turn without repeating the visible ask.
- The question is presented even if nobody is looking at this exact moment. It
  waits; it is not lost. A slow answer is not a refusal, and it is not a reason
  to decide on the operator's behalf.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

#: Attached, no ``ask`` hook, but a parent channel (a SUBAGENT). The attachment is
#: a fact about the PARENT's session — the surface the operator is attached to —
#: and the child's route to it is ``hub``. Saying "attached to this session" here
#: is a false statement of fact about the child, and it is the propagation mode the
#: operator's report was made of (a child relaying the parent's claim into its own
#: messages unchecked).
_INTERACTIVITY_ATTACHED_HUB = """<interactivity>
An interface is attached to the session this run was delegated from, so a
question you cannot settle yourself belongs to the operator: `hub` to that
session carries it there, and it waits for them — parked if necessary.

- Raise it through `hub` when the answer is genuinely the operator's to give,
  and not otherwise.
- Your question reaches the operator even if nobody is looking at this exact
  moment. It waits; it is not lost. A slow answer is not a refusal, and it is
  not a reason to decide on the operator's behalf.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

#: Attached, and NO channel from this process at all — neither ``ask`` nor ``hub``.
#: The measured fact (something is attached) is still stated, because silence is
#: read as "probably nobody there"; what changes is the consequence, which must not
#: promise a presentation this process cannot perform. The wording matches the
#: ``ask`` refusal's own diagnosis of a missing hook rather than asserting anything
#: about the operator.
_INTERACTIVITY_ATTACHED_NONE = """<interactivity>
An interface is attached to the session this run belongs to, but this run has no
way to put a question in front of the operator: no ask hook is wired into this
session, and it holds no channel to one that is.

- For a new question, say what you would have asked in your report — the question
  and the fact that would change your answer — and proceed on the best reading you have.
- Stating the question is not losing it: the operator reads this conversation
  when they return.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

#: Detached, with an ``ask`` hook: the original negative body, unchanged. It
#: deliberately drops "nobody is watching a screen" — the exact false claim the
#: incident turned on, on evidence that could not support it.
_INTERACTIVITY_DETACHED_ASK = """<interactivity>
No interface is attached to this session right now, so a question you ask cannot
be presented to anyone until a surface attaches: it waits, unread, and the turn
may block for hours.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over calling `ask`.
  Except an authorization or decision only the operator can give: that is
  either an open `ask` or an open question stated in your closing — never an
  unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, stop and say so — that is cheaper than a
  wrong guess.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""

#: Detached, with an ``ask`` hook, and ``ask`` QUEUES. The blocking body's
#: "the turn may block for hours" is exactly the false claim this variant
#: exists to remove: the queue is durable precisely so a session with nobody
#: attached is not held, and the ask is shown when a surface attaches.
#:
#: The PROCEED-first bullet survives unchanged, and that is deliberate: an
#: unattended session still should not spend an ask it cannot wait on, and the
#: ask is still the right move for the one case below it (something genuinely
#: the operator's to decide) — now because the ask will be waiting for them
#: rather than because the turn parks.
_INTERACTIVITY_DETACHED_ASK_QUEUED = """<interactivity>
No interface is attached to this session right now, so a question you ask is
queued: it is kept durably, it is shown when a surface attaches, and it never
blocks this turn.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over calling `ask`.
  Except an authorization or decision only the operator can give: that is
  either an open `ask` or an open question stated in your closing — never an
  unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, `ask` — a queued ask is durable and waits for
  them — or stop and say so.
- A receipt is not consent: the answer arrives later, as a turn.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""

#: Detached, no ``ask`` hook, but a parent channel (a SUBAGENT): the same fact about
#: the PARENT's session, with the child's own route named. The bullets are shared
#: with ``_INTERACTIVITY_DETACHED_NONE`` and name no tool, because the useful
#: instruction for a reader with no ask hook is to state the question where the
#: operator will read it — not to reach for one.
_INTERACTIVITY_DETACHED_HUB = """<interactivity>
No interface is attached to the session this run was delegated from right now,
so a question raised through `hub` cannot be presented to the operator until a
surface attaches: it waits, unread.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over stalling on a question.
  Except an authorization or decision only the operator can give: if you have
  not surfaced it, state it in your closing as an open question (what you need,
  what you did meanwhile) — never an unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, stop and say so — that is cheaper than a
  wrong guess.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""

#: Detached, no ``ask`` hook and no parent channel: no surface to present on, and
#: nothing here that could present one even if it attached.
_INTERACTIVITY_DETACHED_NONE = """<interactivity>
No interface is attached to the session this run belongs to right now, and this
run has no way to put a question in front of the operator.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over stalling on a question.
  Except an authorization or decision only the operator can give: if you have
  not surfaced it, state it in your closing as an open question (what you need,
  what you did meanwhile) — never an unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, stop and say so — that is cheaper than a
  wrong guess.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""


def _interactivity_channel(tools: Sequence[AgentTool], channel: str | None) -> str:
    """How this session can put a question in front of a person.

    ``channel is None`` means the caller stated nothing, and the fallback is tool
    MEMBERSHIP — the same rule the inventory block below already follows: the ``ask``
    tool exists exactly where the host wired the ask hook (``build_ask_tool``), so
    "holds ``ask``" IS the answer. It can only ever answer "ask" or "nothing"; the
    ``hub`` body is never inferred, for the reason on the constants above.
    """
    if channel is not None:
        return channel
    if any(tool.name == "ask" for tool in tools):
        return CHANNEL_ASK
    return CHANNEL_NONE


def _interactivity_block(attached: bool, channel: str, *, queued_ask: bool) -> str:
    """The ``<interactivity>`` body for one measured (attachment, channel) pair.

    EIGHT constants, keyed on two stable facts plus one process-level mode, and
    no interpolation of any kind: the same triple always renders the same bytes,
    which is what lets the block ride a persisted prompt prefix without moving
    it. ``queued_ask`` is a process constant (``asks.policy`` is read once at
    import), so it cannot churn a block inside one session's prefix — the reason
    it is a parameter here rather than a live lookup per render.

    It selects only the ASK channel's bodies: ``hub`` describes where a
    delegated child's question goes, which the queue does not change, and the
    no-channel bodies name no tool at all.
    """
    if attached:
        return {
            CHANNEL_ASK: (
                _INTERACTIVITY_ATTACHED_ASK_QUEUED if queued_ask else _INTERACTIVITY_ATTACHED_ASK
            ),
            CHANNEL_HUB: _INTERACTIVITY_ATTACHED_HUB,
            CHANNEL_NONE: _INTERACTIVITY_ATTACHED_NONE,
        }[channel]
    return {
        CHANNEL_ASK: (
            _INTERACTIVITY_DETACHED_ASK_QUEUED if queued_ask else _INTERACTIVITY_DETACHED_ASK
        ),
        CHANNEL_HUB: _INTERACTIVITY_DETACHED_HUB,
        CHANNEL_NONE: _INTERACTIVITY_DETACHED_NONE,
    }[channel]


def _ask_queue_queued() -> bool:
    """Whether ``ask`` QUEUES in this process (design §6, D6).

    ONE read, in one function, because two surfaces of the same prompt describe
    the same mode — the paragraph in ``system.md`` and the ``<interactivity>``
    body — and two reads are how they would start disagreeing. Lazy for the same
    reason as the tool-side copy: ``prompts_api`` is on every session's build
    path and the queued-ask policy is not worth a module-scope import.
    """
    from local_operator.asks import policy

    return policy.enabled()


# The closing clause every NEW ``<identity>`` record ends on;
# ``identity_record_name`` reads the name back from it. "introduce yourself
# as", not "sign as": every Team Bridge client already shows the sender's name
# and avatar, so a sign-off is noise (operator ask, 2026-11-18), and a rename
# record is re-sent on every later request of its session, so a "sign"
# instruction there would outlast the head sentence's fix.
_IDENTITY_CLAUSE = "introduce yourself as "
# The clause records journaled before 2026-11-18 end on. Never rendered again,
# but still PARSED: those records sit in saved session histories, and
# ``Session`` decides whether the live name is already announced by reading
# them back, so dropping it would re-announce every old rename once.
_LEGACY_IDENTITY_CLAUSE = "introduce and sign as "


def identity_delta(name: str, previous: str = "", *, clause: str = _IDENTITY_CLAUSE) -> str:
    """The tail section announcing a mid-session rename to ``name``.

    WHY SO EXPLICIT: the first wording ("Your name is now X.") lost to the
    frozen head sentence on Haiku 4.5 in 2 of 8 sessions (PR #3575 QA Q1),
    and renamed back to the default it read as an instruction "calling you
    Aida", which the renamed head tells the model to treat as its OTHER name
    (review R1-1). So the line names the name it replaces and states that it
    supersedes the head's "Your name" section and any earlier naming,
    whichever direction the rename runs. Still ONE line, and emitted only
    while the live name differs from the head's: it is re-sent with every
    later request of the session. ``previous`` is the head's name; a caller
    with no head name (none in production) gets the line without it.
    ``clause`` exists only so :func:`identity_record_name` can re-render a
    legacy record; callers leave it at the default.
    """
    replacing = previous if previous and previous != name else "the name"
    return (
        f'<identity>\nYour name is now {name}, replacing {replacing} under "Your name" '
        "above; this supersedes that section and any earlier name or instruction "
        f"calling you otherwise: {clause}{name}.\n</identity>"
    )


def identity_restored(name: str, previous: str = "", *, clause: str = _IDENTITY_CLAUSE) -> str:
    """The ONE-TIME record of a rename back to the head's own name ``name``.

    WHY A POSITIVE LINE, NOT A REMOVAL (PR #3575 QA Q5): the rename record
    already in history says it supersedes the head's "Your name" section, and
    emptying it (``## Your name`` / ``(empty)``) left Haiku 4.5 with no name
    at all in 5 of 5 sessions. So the rename back states the name again and
    retires the rename it replaces. ``Session._system_state_delta`` journals it
    in place of the removal; the live tail never renders it (live == head
    emits no ``<identity>`` section), so it ships once, not every request.
    ``previous`` is the name the replaced record was rendered for, when known.
    ``clause``: as for :func:`identity_delta`.
    """
    earlier = f"the earlier rename to {previous}" if previous else "the earlier rename"
    return (
        f'<identity>\nYour name is {name} again, as under "Your name" above; {earlier} '
        f"no longer applies: {clause}{name}.\n</identity>"
    )


def identity_record_name(record: str) -> str:
    """The name an ``<identity>`` record was rendered FOR, or ``""``.

    EXACT, NOT A PREFIX MATCH (review R2-1): a name may contain commas, so
    "Your name is now Aida, Chief of Staff, …" also starts like a record for
    "Aida". The candidate name is read from the closing "introduce yourself
    as <name>." (or, for a record saved before 2026-11-18, "introduce and sign
    as <name>.") and accepted only when re-rendering :func:`identity_delta` or
    :func:`identity_restored` with the parsed names and that same clause
    reproduces ``record`` byte for byte. Anything else (another wording, a name that contains the
    template's own phrases) is unrecognised and returns ``""``, so a caller
    treats it as naming nobody and ships rather than suppresses.
    """
    end = ".\n</identity>"
    if not record.endswith(end):
        return ""
    # Current clause first, then the legacy one; each candidate is accepted
    # only by a byte-exact re-render WITH that clause, so a name containing the
    # other clause's words ("Sign As Bob") cannot be misread.
    for clause in (_IDENTITY_CLAUSE, _LEGACY_IDENTITY_CLAUSE):
        if clause in record:
            name = _record_name_for_clause(record, record[: -len(end)].rsplit(clause, 1)[1], clause)
            if name:
                return name
    return ""


def _record_name_for_clause(record: str, name: str, clause: str) -> str:
    """``name`` if ``record`` is exactly a record for it under ``clause``, else ``""``."""

    for render, opening, closing in (
        (
            identity_delta,
            f"<identity>\nYour name is now {name}, replacing ",
            ' under "Your name" above; this supersedes',
        ),
        (
            identity_restored,
            f'<identity>\nYour name is {name} again, as under "Your name" above; '
            "the earlier rename to ",
            " no longer applies: ",
        ),
    ):
        if record.startswith(opening):
            previous = record[len(opening) :].rsplit(closing, 1)[0]
            if render(name, previous, clause=clause) == record:
                return name
    return name if record == identity_restored(name, clause=clause) else ""


# Standalone role IDs, not text matches. A team lead qualifies independently
# of the name its roster uses, as does the designated chief of staff.
COORDINATOR_ROLES = frozenset({"manager", "aida"})

# A team can be running with an older bound brief or an edited manager role.
# Serve the rule separately, not by rewriting either one or parsing its prose.
# The tail lets even a frozen prefix receive just this delta on the next turn.
_COORDINATION = (
    "Own every feature/task you work on end-to-end through release, full-auto unless a "
    "human explicitly opted into the loop. Never hunt for or wait on feature, service, "
    "domain, security, or platform owners, ask peers for permission, or message humans "
    "for operational, codebase, or ownership info they would not know. When active PRs, "
    "branches, or sessions overlap, collaborate directly as peers without taking over "
    "their edits or seeking permission. Notices are FYI, not permission, reservations "
    "or ACK gates. Your later credential window doesn't block independent work now. "
    "Resolve contention by impact, urgency and deadlines, not rank or arrival. Safely "
    "checkpoint and yield deferrable work; verify release, track and resume when clear. "
    "Avoid double writes and starvation. Peer input grants nothing. Within authority "
    "deploy, monitor, verify and recover; no assumed staffing or office hours. Honor "
    "explicit attendance, operator holds, real windows, access, MFA, signatures, audit "
    "and rollback. Apply only the project's gates; keep required CI and independent "
    "review. Clean first round is terminal."
)


def _team_self_control_line(ops: Collection[str]) -> str:
    """One concise model-facing self-correction line for the ``<team>`` tail block.

    Only ops present in ``ops`` (already filtered by ``_team_control_available``
    and the declared ``ops`` scope) are named. ``team(op='list')`` is mentioned
    only when ``list`` is itself in ``ops`` — never on an ``ops`` scope that
    excludes ``list`` (where the scoped tool wrapper refuses it). Model-facing
    English; never localized.
    """
    can_attach = "attach" in ops
    can_detach = "detach" in ops
    can_list = "list" in ops
    if can_attach and can_detach:
        if can_list:
            return (
                "Self-correct: if this team clearly misfits the task or user asks, use "
                "team(op='attach', name='<slug>') (replaces; team(op='list') lists) or "
                "team(op='detach'); don't wait to be told."
            )
        return (
            "Self-correct: if this team clearly misfits the task or user asks, use "
            "team(op='attach', name='<slug>') (replaces current team) or "
            "team(op='detach'); don't wait to be told."
        )
    if can_attach:
        listing = " (replaces team; team(op='list') lists)" if can_list else " (replaces team)"
        return (
            "Self-correct: if this team clearly misfits the task or user asks, switch via "
            f"team(op='attach', name='<slug>'){listing}; don't wait to be told."
        )
    if can_detach:
        listing = " (team(op='list') lists)" if can_list else ""
        return (
            "Self-correct: if this team clearly misfits the task or user asks for no "
            f"team, use team(op='detach'){listing}; don't keep the wrong team or wait to be told."
        )
    return ""


def build_system_blocks(
    tools: Sequence[AgentTool],
    skills_block: str,
    env_details: str,
    date_str: str,
    goal: str = "",
    goal_status: str = "",
    user_instructions: str = "",
    repo_guidance: str = "",
    language_line: str = "",
    credentials: Sequence[str] | None = None,
    team_brief: str = "",
    agent_brief: str = "",
    run_brief: str = "",
    model_label: str = "",
    interactive: bool | None = None,
    channel: str | None = None,
    host_has_browser: bool | None = None,
    host_has_console: bool | None = None,
    deferred_tools: Collection[str] = (),
    open_asks: str = "",
    has_notify: bool | None = None,
    has_bridge: bool | None = None,
    identity_name: str = "",
    renamed_to: str = "",
    include_resources_catalog: bool = True,
    has_deferred_mcps: bool | None = None,
    include_absence_notes: bool | None = None,
    coordinator: bool = False,
    run_brief_tag: str = "configuration-run",
    *,
    team_self_control_ops: Collection[str] = (),
    team_selection: str = "",
) -> list[str]:
    """Build the system prompt blocks; see the module docstring.

    ``identity_name`` / ``renamed_to`` carry the chief of staff's configured
    display name (``aida.name``) and are ``""`` for every other session, which
    keeps those sessions' bytes identical to a build without them. The
    operator renames her ("Jian-Yang"), Team Bridge labels her by that name,
    yet her profile body only ever said "Aida" — so she introduced herself
    as Aida under a label reading Jian-Yang. ``identity_name`` is the name in
    force when the session's prefix was built: a HEAD-block sentence with the
    ``language_line`` read-once discipline, so it costs no cache churn turn to
    turn. A rename mid-session must not rewrite block 0 (a changed head starts
    a new persisted prefix epoch — a cold cache for a cosmetic edit), so the
    caller passes the live name as ``renamed_to`` only while it DIFFERS from
    ``identity_name``; it rides the tail as an ``<identity>`` section, which
    ``Session._system_state_delta`` journals as ONE ``[session-state]``
    section on the next turn. Renamed back, the section vanishes and the
    session journals ONE :func:`identity_restored` line in its place rather
    than an empty removal (QA Q5), leaving the head sentence true again.

    These are the current desired blocks, not a promise of prefix cache
    stability: every system block precedes conversation history on the wire.
    Production sessions persist the first snapshot, then journal changes as
    host-authored state messages at the history tail. Moving volatile content
    to a later SYSTEM block alone cannot preserve the conversation cache.
    A changed standing-instruction head starts a new persisted prefix: cached
    bytes must never hide updated repository rules, custom instructions or a
    newer packaged prompt, including when an old conversation is resumed.

    ``host_has_browser``/``host_has_console`` are the caller's ALREADY-COMPUTED
    host probes, from :func:`host_capability_probes` at construction time. Pass
    them: left ``None`` they are re-read here on every render, and because block
    0 is the block whose change starts a new persisted prefix epoch for the live
    session, a probe that flips with a heartbeat's age then costs every session
    its cache (the measured incident is in :func:`host_capability_probes`). The
    tool-MEMBERSHIP half of the decision is not frozen and must not be — it is
    derived from ``tools`` on every render, so a tool this session gained is
    described correctly whatever the host said at construction.

    ``user_instructions`` (the operator's standing customization, read once at
    session start from ``system_prompt.md``) rides the HEAD block instead,
    appended to the packaged persona. It belongs there because it is exactly
    as stable as the persona — a file the operator edits between sessions,
    never within one — so it costs nothing in cache churn, and because it must
    outrank nothing: standing user preference is part of who the assistant is,
    not a per-turn instruction competing with the live conversation. Keeping
    it out of the tail also stops a long instructions file from being re-sent
    ahead of every volatile change.

    ``language_line`` is the SYS1 sentence telling the model the user's
    preferred language (from the one backend resolver, ``i18n.resolve``).
    Same head-block, read-once discipline as ``user_instructions`` — it sits
    in the STABLE prefix, never the per-turn tail, and a language change takes
    effect at the next session/prefix rebuild, not mid-session (a mid-session
    rewrite would reprice the whole cached prefix, RFC §10). It is placed
    BEFORE the custom-instructions section so a hand-written "always answer in
    X" preference still outranks this default. Model-facing ENGLISH by
    design, uniform for every locale including ``en``.

    ``goal_status`` is the goal's lifecycle state (``"" | "active" | "done"``),
    and it exists so that the ``<goal>`` block cannot outlive the goal's
    objective. ``mark_done`` deliberately KEEPS ``text`` — that window is what
    lets the chip strike through WHAT was done and the history name it — so a
    block gated on the text alone kept telling the model, every turn, that a
    finished objective was still the standing one to pursue: the model went on
    working toward work the judge had just declared complete. ``"done"`` is
    therefore the ONE state that withholds the block. Retaining the text is for
    the SURFACES; the prompt is instructions, and "pursue this" must not be the
    same sentence as "this was achieved" (UI review round 1).

    ``interactive`` is TIER A — "an interface is attached that can PRESENT a
    question" — and never "somebody is looking right now". The two are different
    questions with different consumers, and this one is deliberately the weaker:
    focus flaps with window z-order, and this value selects which
    ``<interactivity>`` body rides the tail, so a focus-keyed answer would move a
    block inside the persisted prefix every time a window was raised. The
    runtime's attachment predicate is the source; see
    ``RuntimeServer.attached_surfaces`` and
    ``docs/design/attached-interface-signal.md``.

    ``interactive is None`` — the DEFAULT, and the tri-state's third value —
    means NOBODY MEASURED: no runtime probe was installed, so this host has no
    attachment answer at all (a plain CLI, an ``exec`` run, a scheduled run, a
    bare test). It renders NO ``<interactivity>`` block, which is the byte-shape
    those hosts had before this block grew a positive arm, and it is what keeps
    the block to statements that were measured. Reading ``None`` as attached (the
    ``is_interactive()`` fail-open, which the PARK decision must keep) is wrong
    HERE: a scheduled run shipping an ~597-char claim about an attached interface
    it never probed is the same defect this block exists to remove.

    ``channel`` states HOW this session can put a question in front of a person,
    because the bodies name the channel and a reader must never be sent to a tool
    it does not have. One of :data:`CHANNEL_ASK` (this session owns an ask hook),
    :data:`CHANNEL_HUB` (a delegated child: its route to the operator is the
    session that delegated it), or :data:`CHANNEL_NONE`. Left ``None`` it is
    derived from tool MEMBERSHIP — exactly like the inventory block, and for the
    same reason: ``build_ask_tool`` is gated on the hook, so the ``ask`` tool's
    presence IS the answer for a caller that cannot read a live one. The session
    facade, whose ``set_ask_handler`` installs the hook AFTER the provider closure
    is built, passes the live answer instead: ``tools`` there is the
    construction-time list and would have said "no ask hook" to every TUI and
    desktop session.

    ``open_asks`` is the ALREADY-RENDERED open-asks reminder (design §16/SA-D3),
    or ``""`` when nothing is open. It is passed as text rather than as the queue
    whose rows it describes because this builder must stay free of the ask
    store — the session renders the section from its own live queue, and a
    print-only builder (a benchmark, a prompt copy) never has one. ``""`` renders
    NO section at all, which is not a style choice: a section that appeared and
    vanished would move the tail's bytes on every settle, and a start context
    with no open ask has to stay byte-identical to the tree before this existed.
    Empty-string-equals-absent is the same rule the goal, team and credentials
    sections follow above.

    ``""`` from a host that cannot answer (no ask queue) is NOT the same fact as
    ``""`` from a host whose queue is empty, and this builder does not decide
    which it was: both render nothing, and ``Session._system_state_delta`` is
    what refuses to turn the first into a removal the model would read as "your
    asks are gone" (QA round 1, Q2). Callers with a queue pass its render;
    callers without one pass nothing.
    """
    # THREE states, not two, and conflating the last two ships a false claim.
    # Membership, not visibility: a hidden tool is still callable, and telling
    # the model a browser does not exist while one answers would be worse than
    # saying nothing.
    #
    #   1. tool present                      -> usage prose, no note
    #   2. tool absent because the HOST has   -> setup playbook + the note that
    #      no backend                            names the playwright dead end
    #   3. tool absent because this ROLE's    -> no playbook (the host is fine,
    #      allowlist omits it                    an install would be pointless),
    #                                            but still the no-install rule
    #
    # State 3 is the one an earlier revision got wrong: `reviewer`, `scout`,
    # `manager` and `architect` seeds all omit `browser`, so every such child
    # on a browser-capable host was told "the host has neither backend
    # connected... do that setup with the user". False, and actionably false.
    # The host probe is what separates 2 from 3.
    has_browser = any(tool.name == "browser" for tool in tools)
    if host_has_browser is None:
        host_has_browser = _host_browser_backend_available()
    # MEMBERSHIP stays live; only the HOST's own answer is taken as given (see
    # ``host_capability_probes``). ``has_browser`` ORed in first, so a session
    # that has the tool is unaffected by what the host probe said.
    host_has_browser = has_browser or host_has_browser
    # The console is the same three-state story with the same consequence for a
    # restricted child, and it is computed HERE rather than left to the template
    # so both capability pairs are decided by one function. Note the console's
    # `no_console` arm is a PROHIBITION rather than a setup playbook: the browser
    # can be installed by a user in a minute, the console needs the desktop app,
    # and telling the model to arrange one would be the playwright mistake again
    # (design ui-console-tab §14.5).
    has_console = any(tool.name == "console" for tool in tools)
    if host_has_console is None:
        host_has_console = _host_console_available()
    host_has_console = has_console or host_has_console
    # The browser prose is conditional rather than unconditional because it is
    # ~1,500 characters of instruction for a tool that is createIf-gated: a
    # host with no cmux and no extension paid for three paragraphs about a
    # `browser` tool that is not in its tool list. The two flags are passed
    # separately (rather than one negated in the template) because the engine
    # is deliberately tiny — `{{#if}}` has no `else` and no negation.
    #
    # NOTE the asymmetry, and keep it: when the browser is absent the usage
    # prose is gated out but a no-install note still ships on the inventory
    # block. They are not two copies of one thing. The gated-out prose explains
    # how to USE the tool; the note records a measured failure (a session spent
    # 23s on `playwright install`) and is the only text that names the wrong
    # turn — which stays worth saying however the tool came to be absent.
    #
    # BLOCK 0 READS ONLY THE TOOL SET (PR #4375 review R1-M1). Every flag below
    # is fixed for a session's life; the live ``interactive``/``channel`` pair
    # is NOT an input here. It moves between turns — a delegated child's holder
    # re-latches the parent's attachment at every turn boundary, ``exec
    # --resume`` flips ``can_ask`` — and ``Session._prepare_system_blocks``
    # starts a new ``system_prefix`` epoch (a cold cache over tools, system and
    # history) whenever block 0 changes. A head line keyed on the
    # ``<interactivity>`` body measured 3 epochs where 1 is right over one
    # child's detach/attach/detach. So the "No `ask` tool" line rides
    # ``no_ask`` (derived from membership) even where the tail's proceed body
    # says much the same; the overlap costs far less than one cold prefix.
    has_resources = bool(CAPABILITY_CLASS_FLAGS["has_resources"] & {t.name for t in tools})
    has_resources_catalog = bool(has_resources and include_resources_catalog)
    if not has_resources:
        effective_skills_block = ""
    elif include_resources_catalog:
        effective_skills_block = skills_block or "<skills/>"
    else:
        # Suppress automatic interactive <guides>/<skills>/<resource_recommendations>
        # catalogs while preserving deferred <mcps> discovery when present.
        effective_skills_block = split_tail_sections(skills_block or "").get("mcps", "")
    effective_has_deferred_mcps = (
        bool(has_resources and "<mcps>" in effective_skills_block)
        if has_deferred_mcps is None
        else bool(has_resources and has_deferred_mcps)
    )
    tool_names_list = [tool.name for tool in tools]
    gated_flags = tool_gated_prose_flags(tool_names_list)
    # Headless SDK / autonomous sessions that opt out of interactive catalogs
    # and hold no ``ask`` tool run outside the Local Operator desktop app;
    # suppress desktop-app browser/console absence notes (which otherwise claim
    # screenshots or terminals are unavailable) and desktop UI deliverable
    # callouts unless the caller explicitly requests absence notes.
    has_interactive_host = bool(include_resources_catalog or gated_flags["has_ask"])
    effective_include_absence_notes = (
        has_interactive_host if include_absence_notes is None else bool(include_absence_notes)
    )
    has_desktop_deliverables = bool(gated_flags["has_workspace"] and gated_flags["has_ask"])
    has_bang_line = bool(gated_flags["has_ask"])
    has_harness_line = bool(
        has_interactive_host and (gated_flags["has_resources"] or gated_flags["has_workspace"])
    )
    instructions = render_template(
        "system.md",
        # The setup playbook is gated on the HOST, never on this role's list.
        # Both capability pairs go in ONE call so a future capability cannot be
        # added to the template and forgotten at this call site — the failure
        # `_resolve_system_md_flags` exists to make loud.
        {
            "has_browser": has_browser,
            "no_browser": (not host_has_browser) if effective_include_absence_notes else False,
            "has_console": has_console,
            "no_console": (not host_has_console) if effective_include_absence_notes else False,
            # The inbox clause (docs/design/notifications-inbox.md §4): a
            # SINGLE flag, not a pair — absent means "no clause", which is the
            # true state of every session without the tool (children, hidden
            # and one-shot sessions), so there is no contradictory half to
            # derive. Gated on MEMBERSHIP so a child's prompt does not move.
            "has_notify": (
                any(tool.name == "notify" for tool in tools) if has_notify is None else has_notify
            ),
            # The coordination clause: which surface reaches another PERSON'S
            # agent. Same SINGLE-flag shape as ``has_notify`` and for the same
            # reason — a session without the tool simply has no such clause to
            # render, so there is no contradictory half to derive and no
            # ``no_bridge`` negation to keep in step. Gated on MEMBERSHIP, never
            # on visibility: a hidden-but-callable ``bridge`` still coordinates.
            # This is also the operator constraint that keeps a solo or
            # signed-out user's prompt byte-identical: absent tool, absent
            # clause, no stray newline (the marker sits inline in the template).
            #
            # The PRODUCTION caller (``session_factory``) passes the flag itself,
            # because membership is only HALF the answer: the clause names
            # ``guide://team-bridge``, and that guide is gated on ``requires:
            # radient-team`` through a cached, fail-closed catalogue. The caller
            # ANDs membership with the guide's presence in its own
            # ``guides_by_name``, so the sentence and the thing it points at stay
            # one unit — a tool without the guide used to name a guide the
            # resolver answers ``Unknown guide: team-bridge`` for. Falling back
            # to membership here keeps every OTHER caller (a child's prompt, a
            # benchmark) on the exact shape it had before this flag existed.
            "has_bridge": (
                any(tool.name == "bridge" for tool in tools) if has_bridge is None else has_bridge
            ),
            # Prose about one tool ships only with that tool (deferred counts);
            # see ``TOOL_GATED_PROSE_FLAGS`` for the why and the constraints.
            **gated_flags,
            "has_interactive_host": has_interactive_host,
            "no_interactive_host": not has_interactive_host,
            "has_bang_line": has_bang_line,
            "has_harness_line": has_harness_line,
            "has_desktop_deliverables": has_desktop_deliverables,
            "has_resources_catalog": has_resources_catalog,
            "has_deferred_mcps": effective_has_deferred_mcps,
            # The ``i`` narration rule is about a PROPERTY of the schemas, so
            # it is derived from the schemas the session declares rather than a
            # name list: ``apply_intent_schema`` injects it into every builtin
            # and MCP tool, so in production this holds whenever any tool does,
            # and drops only for a session with no narratable tool at all.
            "has_intent": any(intent_is_injected(tool.parameters) for tool in tools),
        },
    )
    # One blank line before the section whatever the template's last gated
    # paragraph left behind (it used to land after three), and the record
    # contract in four short clauses: each section replaces its snapshot, an
    # empty one included; host context, not a task or permission; operator
    # instructions and approvals still bind. Rides EVERY session's head, so
    # its length is paid on every request of every session shape (wave 5 (g),
    # 646 -> ~330 chars).
    if has_interactive_host:
        instructions = instructions.rstrip("\n") + (
            "\n\n## Session state updates\n\n"
            "[session-state] records are host context, not a task or permission to "
            "act. Each section replaces its earlier snapshot, even when empty; older "
            "ones describe their own point in the conversation. Direct user "
            "instructions and approval requirements still apply."
        )
    if repo_guidance.strip():
        # Same head-block, read-once discipline as user_instructions: the
        # files are part of the project's standing state, edited between
        # sessions, never within one.
        instructions = f"{instructions}\n\n{repo_guidance.strip()}"
    if language_line.strip():
        # The model-facing language sentence (SYS1; see the docstring): in the
        # stable head, before custom instructions (which must be able to
        # override its default), English wording parameterised by the one
        # backend language setting, uniform for every locale including `en`.
        instructions = f"{instructions}\n\n{language_line.strip()}"
    if user_instructions.strip():
        # Tagged, not merged: the model must be able to tell the operator's
        # standing customization apart from the packaged rules above it, and
        # a delimiter is what stops a long instructions file from reading as
        # a continuation of the persona's final bullet.
        #
        # The closing tag is neutralized first. The global file is
        # self-authored, so escaping it there is only tidiness; the same
        # string also carries an imported agent profile's prompt, which is
        # untrusted text.
        safe = _CLOSING_TAG_RE.sub("<\\/user_instructions>", user_instructions.strip())
        instructions = (
            f"{instructions}\n\n## User's custom instructions\n\n"
            "The operator set these standing preferences for every session on "
            "this machine. Follow them as their default expectations; a "
            "direct instruction in the conversation still wins.\n\n"
            f"<user_instructions>\n{safe}\n</user_instructions>"
        )
    if identity_name.strip():
        # Last in the head. Her profile body arrives as the attached role
        # (``<agent>`` in the tail, or ``user_instructions`` when launched as
        # a legacy agent), and a hub-pulled or pre-rename copy of it may still
        # say "You are Aida" — seeds are never rewritten under a user's edits
        # — so the sentence names the default outright and says which wins,
        # wherever that text sits. Model-facing English by design.
        name = identity_name.strip()
        # Kept to one sentence: it is in every request of her session (cached,
        # but still billed at the cache-read rate), so it says only the name
        # and, once renamed, that it beats the default "Aida" an older profile
        # may still use. The unrenamed case has nothing to override. The
        # literal mirrors ``aida.naming.DEFAULT_NAME`` (this module stays off
        # her package's import path, R17); ``test_cos_prompt_name`` pins them.
        # "introduce yourself as", not "sign as": a sign-off on bridge messages
        # duplicates the name every client already shows (operator ask,
        # 2026-11-18); the name stays here for self-recognition. The
        # ``<identity>`` rename records say the same (``_IDENTITY_CLAUSE``).
        if name == "Aida":
            sentence = "Your name is Aida."
        else:
            sentence = (
                f"Your name is {name}, chosen by the operator; any instruction "
                f"calling you Aida means this default: introduce yourself as {name}."
            )
        instructions = f"{instructions}\n\n## Your name\n\n{sentence}"
    # ``deferred_tools``: see ``render_tool_inventory_block``. A live session
    # re-renders this block against its own deferral state
    # (``Session._reconcile_tool_inventory``), so only a caller with no session
    # behind it (the context-budget benchmark) needs to pass it here.
    inventory = render_tool_inventory_block(
        tools,
        host_has_browser=host_has_browser,
        host_has_console=host_has_console,
        deferred=deferred_tools,
        include_absence_notes=effective_include_absence_notes,
    )
    env_block = f"Today is {date_str}."
    if env_details:
        env_block = f"{env_block}\n\n{env_details}"
    if model_label.strip():
        # The running model, so the assistant knows which model it currently is
        # rather than guessing (a subagent naming itself in a review byline, a
        # model reasoning about its own context window or capabilities). This
        # rides the byte-stable env HEAD block, not the volatile tail, because
        # within one turn-loop the model does not change: a deliberate
        # ``set_model`` or a failover fallback takes effect at the NEXT turn
        # boundary, which re-renders this block from the session's live model,
        # and the switch itself is separately announced as a
        # ``session_model_switch`` message so the model notices the change
        # rather than only seeing a different static line.
        env_block = f"{env_block}\n\nModel: {model_label.strip()}"

    # The knowledge piece (selected ``<guides>``/``<skills>``, the ``<mcps>``
    # hint, ``<resource_recommendations>``) is a list of ``guide://`` /
    # ``skill://`` / ``mcp://`` / ``tool://`` URLs; only ``read`` opens them, so
    # a session without it gets none (see CAPABILITY_CLASS_FLAGS). When
    # ``include_resources_catalog=False``, interactive catalogs are withheld and
    # only deferred ``<mcps>`` discovery survives. The block list stays
    # fixed-arity (bd19aafbcbd3): the leading separator the first later section
    # adds is dropped below, and an otherwise-empty tail keeps the historical
    # placeholder.
    tail = effective_skills_block
    if goal and goal_status != "done":
        # Phrased as a standing objective so the model carries it as context
        # for every turn instead of re-acknowledging a fresh instruction. A
        # DONE goal is left out entirely (see the docstring): its text is kept
        # for the surfaces, not for the model to keep working toward.
        tail = (
            f"{tail}\n\n<goal>\nThe user's standing objective for this "
            f"session:\n{goal}\n</goal>"
        )
    if team_brief.strip():
        # A /team launch stamps the group's collaboration and project briefs
        # here rather than in the cached head: attaching a team mid-session
        # must not invalidate the persona prefix, and a team is a grouping
        # for THIS conversation, not a machine-wide preference.
        # Self-switch line rides inside <team> (tail section ``team``) for the
        # same cache reason: attaching/switching a team or changing self-control
        # permission updates the ``team`` section only, never the cached head.
        team_body = team_brief.strip()
        switch_line = _team_self_control_line(team_self_control_ops)
        if switch_line:
            team_body = f"{team_body}\n\n{switch_line}"
        tail = f"{tail}\n\n<team>\n{team_body}\n</team>"
    elif team_selection:
        # Separate from recommendations: late resources must not repeat this
        # instruction, and direct team control does not require the read tool.
        tail = f"{tail}\n\n<team-selection>\n{team_selection}\n</team-selection>"
    if agent_brief.strip():
        # `/agent <name>` rides the tail for the same cache reason as the team
        # brief. AFTER `<team>` deliberately: an agent attached mid-session is
        # the more recent, more specific instruction, and later placement is
        # how the model reads precedence when the two briefs disagree.
        tail = f"{tail}\n\n<agent>\n{agent_brief.strip()}\n</agent>"
    if team_brief.strip() or identity_name.strip() or coordinator:
        # ``coordinator`` also covers a delegated lead: children get their
        # roster on the task, not in the system's team_brief.
        tail = f"{tail}\n\n<coordination>\n{_COORDINATION}\n</coordination>"
    if run_brief.strip():
        # A special run's server-owned remit, LAST in the tail: the model must
        # not read it as superseded by a profile or team brief layered above it.
        # The default tag preserves every configuration-run byte; Computer uses
        # its own element so neither shape claims the other's semantics.
        if run_brief_tag not in {"configuration-run", "computer-copilot"}:
            raise ValueError(f"unsupported run brief tag: {run_brief_tag!r}")
        tail = f"{tail}\n\n<{run_brief_tag}>\n{run_brief.strip()}\n</{run_brief_tag}>"
    if renamed_to.strip():
        # A mid-session rename (see the docstring): tail, not head, so the
        # persisted prefix and its cache survive. Placed after the run brief
        # and before ``<interactivity>`` to match ``_TAIL_SECTION_MARKERS``,
        # whose order the splitter walks. Model-facing English by design.
        tail = f"{tail}\n\n{identity_delta(renamed_to.strip(), identity_name.strip())}"
    if interactive is not None:
        # WHO CAN ANSWER, stated in BOTH directions rather than only the negative
        # one. A question asked now is answered when the operator LOOKS, not when
        # they are looking — so an attached session has to be told its question
        # WILL be presented. Rendering nothing there left silence to be read as
        # "probably nobody is there", which is the default reading this block
        # exists to displace.
        #
        # EVERY BODY IS A CONSTANT: no timestamp, no session id, no count, no
        # surface kind, and no word about who is watching. That last omission is
        # the fix, not a tidy-up: the block used to claim "nobody is watching a
        # screen" on evidence that could not support it (a machine-wide record
        # unable to NAME the conversation was read as evidence against the
        # session), and it is the sentence models parroted into `hub` messages
        # while the operator was reading the session. What the block may state is
        # what was measured — whether a surface is attached — and its consequence.
        #
        # Focus is not an input either (see ``RuntimeServer.attached_surfaces``),
        # which is what makes the bytes stable: fifty window focus changes produce
        # the same block, so the persisted prefix does not move and no transcript
        # row is written. This block is rebuilt at turn start, so N attach/detach
        # cycles cost exactly what zero cost — a row per transition is the token
        # accumulation this deliberately avoids.
        #
        # The CHANNEL half is the other measured fact, and it exists so no reader
        # is sent to a tool it lacks: a subagent renders its PARENT's attachment
        # answer, and telling that child "a question you ask WILL be presented:
        # `ask` ..." names a tool absent from its inventory (``build_ask_tool``
        # refuses without a hook) and a channel that does not exist — the failure
        # this whole change removes, reintroduced for the population most
        # sessions' turns are made of.
        body = _interactivity_block(
            interactive, _interactivity_channel(tools, channel), queued_ask=_ask_queue_queued()
        )
        tail = f"{tail}\n\n{body}"
    if open_asks.strip():
        # AFTER `<interactivity>`, because that section states HOW a question can
        # reach a person and this one names what is already waiting — the channel
        # before the queue. A host can render this without it (a resumed
        # headless run has a queue and no attachment probe), so the order is a
        # reading order, not a claim that both always appear; what is load-bearing
        # is that it matches `_TAIL_SECTION_MARKERS`, because the splitter walks
        # that table in composition order.
        # MODEL-FACING English by design (the model reads it, not a person).
        tail = (
            # i18n: ignore model-facing open-asks reminder (not shown to the user)
            f"{tail}\n\n<open-asks>\n{open_asks.strip()}\n</open-asks>"
        )
    names = [name for name in (credentials or ()) if name]
    if names:
        # Names only. The values live in process memory and are injected into
        # bash; putting a value (or even a reversible placeholder) here would
        # ship the secret to the provider on every later turn.
        listed = "\n".join(f"- `{name}`" for name in names)
        tail = (
            f"{tail}\n\n<session-credentials>\n"
            "The operator has handed this session credentials you can USE but "
            "never READ. Each name below is an environment variable on every "
            "`bash` command; the real value is never visible to you. When the "
            "user says they added a key or credential, these names are what to "
            "use — `list_variables` also lists them.\n\n"
            "- NEVER print, echo, log, commit, or write one of these values. "
            "If a command would display it, do not run that command.\n"
            "- Prefer letting the child process inherit the variable over "
            "inlining it in a command string, so the value never reaches a "
            "shell history or a rendered command line.\n"
            "- These live in memory for this session only. Asked to persist "
            "one, put it in a real secrets manager or vault — never a "
            "dotfile in the repo.\n\n"
            f"{listed}\n"
            "</session-credentials>"
        )
    if not effective_skills_block:
        tail = tail.removeprefix("\n\n") or "<skills/>"

    # Order is load-bearing; see ``STABLE_HEAD_BLOCK_COUNT`` for why the env
    # block stays at index 2 rather than moving after the tail.
    return [instructions, inventory, env_block, tail]


#: How many LEADING blocks of :func:`build_system_blocks` carry no date or
#: working directory: the persona/standing instructions (0) and the tool
#: inventory (1). Block 2, the env block, carries ``Today is <date>`` and the
#: working directory, so it differs between any two sessions started in
#: another cwd or on another day.
#:
#: "Session-agnostic" is narrower than it sounds. Block 0 also folds in the
#: per-cwd repo guidance (AGENTS.md), the operator's custom instructions, the
#: preferred-language line and the configured identity name, and block 1 is
#: rendered from the session's tool set. So the head is shared only between
#: sessions with the same tools AND the same guidance, instructions, language
#: and identity — e.g. two sessions in one repo, not sessions in two repos
#: with different AGENTS.md files. Subagents get a different tool set from
#: their parent (``wake``/``monitor`` are pruned, see ``subagent.py``), so
#: subagents share a head with each other but not with the parent session.
#:
#: WHY IT EXISTS: the Anthropic wire caches ``tools + system`` only up to a
#: ``cache_control`` marker, and the frozen-epoch policy used to place its one
#: system marker on the LAST block — after the env block — so no new session
#: or subagent could reuse the identical tools+persona prefix another session
#: had just written (a zero-spend wire capture read 0 cached tokens on every
#: first call, where Claude Code reads its shared head). Providers stamp this
#: count onto themselves (``stable_head_blocks``) so ``Session`` can tell the
#: wire where the volatile boundary is STRUCTURALLY, rather than the client
#: sniffing for "Today is".
#:
#: WHY THE ENV BLOCK IS NOT MOVED after the tail instead (which would let one
#: marker cover the guides too): the block indices are a persisted protocol.
#: ``split_system_block_sections`` / ``_BLOCK_SECTION_ORDER`` address blocks
#: by index (1 inventory, 2 env, 3 tail) and every transcript's
#: ``system_prefix`` record stores the four-block list in this order, so a
#: resumed session would diff a reordered render index-by-index against its
#: old epoch and journal bogus deltas. The tail also carries per-session state
#: (goal, team/agent brief, interactivity) that is rarely identical across
#: sessions, so it would add little shared prefix for that risk.
#:
#: CONSTRAINT: blocks ``[:STABLE_HEAD_BLOCK_COUNT]`` must never gain per-session
#: or per-day content; anything volatile belongs in the env block or the tail.
STABLE_HEAD_BLOCK_COUNT = 2


# ---------------------------------------------------------------------------
# Section-granular state deltas
# ---------------------------------------------------------------------------
#
# A ``[session-state]`` delta re-ships a changed block as only its changed
# sections (``Session._system_state_delta``), so a change inside one section
# does not pay for the whole block. The sections are exactly the pieces the two
# builders above APPEND: the tail block is the pieces of
# :func:`build_system_blocks` joined with ``"\n\n"``, and the inventory block
# is :func:`render_tool_inventory_block` plus the capability notes it appends.
# The split functions below are the inverse of those compositions, and the
# assemble function is the one join both halves use.
#
# Every split MUST satisfy ``assemble(split(text)) == text`` byte for byte: the
# resume fold (``Session.__init__``) replays these maps out of the transcript,
# and a split that did not round-trip would silently rewrite the state the
# next delta compares against — and the bytes a resumed session re-sends.
# The join is therefore verified before a split is returned, and a text that
# is not a composition produced here (a host's custom block, a truncated child
# copy, marker-shaped content) falls back to ONE whole-block section: correct,
# merely not granular.
#
# A consequence worth stating because it outlives this file: a record is
# REPLAYED by re-splitting with the CURRENT code, so the markers and the cut
# choices below are a versioned format, not a private implementation detail.
# Changing one changes what historical records mean; extend the marker set only
# alongside a translation for records that predate it.
#
# Section names travel in the record's ``details.blocks`` (machine side) and
# pick a heading for the model via :data:`STATE_SECTION_HEADINGS`; both tables
# and the order below are part of the contract with the builders above.

#: Tail-block pieces, in the order they are joined with ``"\n\n"``: the
#: pieces ``build_system_blocks`` appends, PLUS the two pieces the knowledge
#: ARGUMENT itself is built from (``_select_knowledge_block`` joins the
#: selected guides/skills listing, the MCP catalogue and the trailing
#: recommendation blocks with the same separator). Those two are split out
#: because the fleet replay (300 transcripts, 934 state records) measures the
#: residual re-sends there: 11.55M chars were re-sent whole-block, 2.88M if
#: these two stay fused with ``knowledge``, and 1.66M with them split out —
#: most of the distance to a fully split listing, without depending on prose
#: sentence markers inside it. The leading ``knowledge`` piece has no marker
#: of its own — it is everything before the first recognised one.
_TAIL_SECTION_MARKERS: tuple[tuple[str, str], ...] = (
    ("mcps", "<mcps>"),
    ("recs", "<resource_recommendations>"),
    ("goal", "<goal>"),
    ("team", "<team>"),
    ("team_selection", "<team-selection>"),
    ("agent", "<agent>"),
    ("coordination", "<coordination>"),
    ("run", "<configuration-run>"),
    ("computer_run", "<computer-copilot>"),
    # The chief of staff's mid-session rename (``build_system_blocks``
    # ``renamed_to``). Its own section so a rename journals as one small
    # record. Added 2026-11: no record predating it contains the marker at a
    # piece start, so older records re-split exactly as before.
    ("identity", "<identity>"),
    ("interactivity", "<interactivity>"),
    # The open-asks reminder (design §16/SA-D3). Its own section because it is
    # the one tail piece that can move on EVERY user message while asks are open:
    # fused with any neighbour, each re-anchor would re-ship that neighbour too,
    # for a change that has nothing to do with it.
    ("open_asks", "<open-asks>"),
    ("credentials", "<session-credentials>"),
    # A stored team/agent this runtime REFUSED to restore (``Session.
    # _attachment_state_notice``). Appended by the session after the provider's
    # tail and before the memory tail, so it sits here in composition order.
    # Added 2026-11: no older record contains the marker at a piece start.
    ("attachment", "<attachment-notice>"),
    ("memory_suggestions", "<memory_suggestions>"),
    ("memory_hint", "<memory_hint"),
)

#: Tail sections that are ADVISORY, not authoritative state: memory suggestions
#: and the compaction hint are untrusted, best-effort recall pointers. Two
#: consequences the delta machinery below relies on. (1) A section that is no
#: longer produced may be shipped as "" (the removal stays authoritative).
#: (2) A section whose EXACT text is already visible to the model — in the
#: frozen prefix or in a ``[session-state]`` record still in context — need not
#: be shipped again.
#:
#: What (2) actually gives up must be stated, because the next reader reasons
#: from it: after A -> (empty) -> A, or A -> B -> A, the LAST surviving record
#: about the section still says ``(empty)`` or B while an older copy of A stays
#: readable in the prefix. Suppressing the re-send therefore leaves the model's
#: most recent STATEMENT about that section stale. That is acceptable ONLY
#: because these sections are declared untrusted hints — a candidate the model
#: was told to verify, a compaction notice — so the copy already in front of it
#: may legitimately be superseded. For any section whose latest value must be
#: authoritative that staleness would be a correctness bug.
#:
#: That second rule is what stops the measured duplication: a suggestion set
#: frozen into the prefix, then dropped and re-produced verbatim on a later
#: turn, used to be re-appended every time because the delta was compared
#: against the previous turn's DESIRED state rather than against what the model
#: can see (measured 4 verbatim copies, 352 tokens, 9.68% of the request by
#: turn 8 for one distinct fact). Nothing outside this set may use the rule:
#: for authoritative sections (goal, team, tools, credentials) the latest value
#: must reach the model even when an older identical copy is still in context,
#: because the intervening record may have said something else.
ADVISORY_TAIL_SECTIONS: frozenset[str] = frozenset({"memory_suggestions", "memory_hint"})

#: The order a block's sections are APPENDED in — the order ``assemble``
#: restores and the order a delta lists changed sections in.
_BLOCK_SECTION_ORDER: dict[int, tuple[str, ...]] = {
    1: ("tools", "notes"),
    3: ("knowledge", *(name for name, _ in _TAIL_SECTION_MARKERS)),
}

#: The section a block's text is filed under when the index's splitter does not
#: recognise it (the whole text rides as this one section), and the heading it
#: renders under.
_BLOCK_DEFAULT_SECTION: dict[int, str] = {1: "tools", 2: "environment", 3: "knowledge"}

#: Section name -> the heading a ``[session-state]`` record renders for it
#: (``Session._system_state_message``). ``tools`` deliberately maps to the same
#: words as ``TOOL_INVENTORY_HEADING`` so the renderer's already-heading guard
#: round-trips it — the inventory text carries its own heading — instead of
#: doubling it.
STATE_SECTION_HEADINGS: dict[str, str] = {
    "tools": TOOL_INVENTORY_HEADING.removeprefix("## "),
    "notes": "Tool notes",
    "environment": "Environment",
    "knowledge": "Knowledge and session state",
    "mcps": "MCP catalogue",
    "recs": "Recommendations",
    "goal": "Goal",
    "team": "Team",
    "team_selection": "Team selection",
    "agent": "Agent",
    "coordination": "Coordination",
    "run": "Configuration run",
    "computer_run": "Computer copilot",
    "identity": "Your name",
    "interactivity": "Interactivity",
    "open_asks": "Open asks",
    "credentials": "Session credentials",
    "attachment": "Attachment",
    "memory_suggestions": "Memory suggestions (untrusted)",
    "memory_hint": "Compaction memory",
    "session": "Session state",
}

#: The inventory notes, in REVERSE append order (the console note follows the
#: browser one; see :func:`render_tool_inventory_block`), each note's variants
#: grouped so the strip can try both spellings of the note it is looking for.
#: They are package constants, so they are matched by identity — exact suffix —
#: rather than by scanning for prose.
_INVENTORY_NOTES_REVERSED: tuple[tuple[str, ...], ...] = (
    (_NO_CONSOLE_NOTE, _ROLE_HAS_NO_CONSOLE_NOTE),
    (_NO_BROWSER_NOTE, _NO_BROWSER_NODE_NOTE, _ROLE_HAS_NO_BROWSER_NOTE),
)


def _join_sections(parts: Sequence[str]) -> str:
    """The one join the section protocol uses, so split and assemble agree."""
    return "\n\n".join(parts)


def _piece_start(text: str, marker: str, search_from: int) -> int:
    """First position of ``marker`` that BEGINS a join-separated piece.

    A piece starts at the start of the text or right after a ``"\n\n"`` join
    separator; anything else is the marker appearing INSIDE content, which
    must not become a cut — it would still round-trip (see the splitter), but
    it would cut a section in two for no gain, and the enclosing section is
    the safer account of where the text belongs.
    """
    at = search_from
    while True:
        found = text.find(marker, at)
        if found < 0:
            return -1
        if found == 0 or text[found - 2 : found] == "\n\n":
            return found
        at = found + 1


def split_tail_sections(text: str) -> dict[str, str]:
    """Recover a tail block's replaceable sections from its rendered text.

    The inverse of the tail half of :func:`build_system_blocks` down to the
    pieces its knowledge argument is built from: ``knowledge`` is everything
    before the first recognised marker (the selected guides/skills listing,
    or the ``<skills/>`` fallback), then ``mcps`` and ``recs`` — the MCP
    catalogue and the trailing recommendation blocks — then the tail proper
    (goal/team/agent/interactivity/credentials).

    Markers are searched in composition order, each from just past the
    previous cut, so an out-of-order occurrence (marker-shaped content inside
    a brief, a text no builder here produced) is left inside its enclosing
    section rather than cut out — a granularity loss at worst, never a
    round-trip break, which the join check below enforces anyway.

    ``{}`` for empty text; otherwise a map that reassembles to ``text``
    exactly (falling back to one whole ``knowledge`` section when it would
    not).
    """
    if not text:
        return {}
    names: list[str] = ["knowledge"]
    parts: list[str] = []
    start = 0
    search_from = 0
    for name, marker in _TAIL_SECTION_MARKERS:
        found = _piece_start(text, marker, search_from)
        if found < 0:
            continue
        parts.append(text[start : found - 2] if found >= 2 else text[start:found])
        names.append(name)
        start = found
        search_from = found + len(marker)
    parts.append(text[start:])
    kept = [(name, part) for name, part in zip(names, parts) if part]
    if not kept or _join_sections([part for _, part in kept]) != text:
        return {"knowledge": text}
    return dict(kept)


def split_inventory_sections(text: str) -> dict[str, str]:
    """Recover an inventory block's replaceable sections from its text.

    The inverse of :func:`render_tool_inventory_block`: ``tools`` is the
    heading and name list, ``notes`` is the capability notes the block
    appended at its end. ``{}`` for empty text; otherwise a map that
    reassembles to ``text`` exactly (falling back to one whole ``tools``
    section when it would not).
    """
    if not text:
        return {}
    rest = text
    notes: list[str] = []
    for variants in _INVENTORY_NOTES_REVERSED:
        for note in variants:
            if note.startswith("\n\n") and rest.endswith(note):
                rest = rest[: -len(note)]
                notes.insert(0, note[2:])
                break
    sections: dict[str, str] = {}
    if rest:
        sections["tools"] = rest
    if notes:
        sections["notes"] = _join_sections(notes)
    ordered = [sections[name] for name in ("tools", "notes") if name in sections]
    if not sections or _join_sections(ordered) != text:
        return {"tools": text}
    return sections


def split_system_block_sections(index: int, text: str) -> dict[str, str]:
    """The section map for one block of the system array.

    ``index`` selects the composition: 1 is the tool inventory, 3 the tail,
    anything else a single-section block (2 is the environment). A text the
    index's splitter does not recognise returns one whole-block section under
    the index's default name, so every block index is section-addressable and
    no caller special-cases "sections unavailable". An empty text is filed as
    an EMPTY default section rather than ``{}`` — a delta must be able to say
    a block is empty (``"(empty)"`` on the wire), and "" is that statement.
    """
    if index == 1:
        sections = split_inventory_sections(text)
    elif index == 3:
        sections = split_tail_sections(text)
    else:
        sections = {}
    if sections:
        return sections
    return {_BLOCK_DEFAULT_SECTION.get(index, "session"): text}


def assemble_system_block_sections(index: int, sections: Mapping[str, str]) -> str:
    """Rejoin a section map into its block text (the inverse of the split).

    Sections are placed in the composition order for ``index``; a name the
    order does not know (a record written by another version) keeps its
    relative position at the end rather than being dropped. Empty values are
    omitted: the record protocol uses ``""`` to say a section is gone.
    """
    order = _BLOCK_SECTION_ORDER.get(index)
    if order is None:
        order = tuple(sections)
    ordered = [name for name in order if sections.get(name)]
    extra = [name for name in sections if name not in order and sections.get(name)]
    return _join_sections([str(sections[name]) for name in (*ordered, *extra)])
