"""The analytics data model: component attribution and the aggregate math.

Two things are proven here because they are the two easy things to get wrong:
the estimated component split must SUM to the authoritative context total (no
tokens invented, none lost to rounding), and the derived rates on
``UsageAggregate`` (thinking/generation, cache hit) must read straight off the
provider counts rather than off the estimate.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import pytest

from local_operator.analytics.model import (
    COMPONENT_KEYS,
    SESSION_LABEL_CHARS,
    CallSnapshot,
    UsageAggregate,
    apportion_components,
    condense_label,
    price_snapshot,
    request_fingerprint,
    session_table_labels,
    snapshot_component_chars,
    split_system_prompt,
)
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    TextContent,
    ToolResult,
)


async def _noop(tool_call_id: str, *_args: object) -> ToolResult:
    return ToolResult(tool_call_id=tool_call_id, tool_name="stub", content=[])


def test_split_system_prompt_no_custom_section():
    # A block with no custom-instructions header is all packaged persona.
    block = "You are the assistant.\n\nAGENTS.md guidance here."
    system, custom = split_system_prompt(block)
    assert system == len(block)
    assert custom == 0


def test_split_system_prompt_with_custom_section():
    persona = "You are the assistant.\n\n"
    custom = "## User's custom instructions\n\n<user_instructions>be terse</user_instructions>"
    block = persona + custom
    system_chars, custom_chars = split_system_prompt(block)
    assert system_chars == len(persona)
    assert custom_chars == len(custom)
    assert system_chars + custom_chars == len(block)


def test_apportion_sums_to_context_total():
    # An awkward ratio that does not divide evenly: the largest-remainder
    # rounding must still hand out exactly ``context_tokens`` with no drift.
    chars = {
        "system_prompt": 333,
        "custom_instructions": 111,
        "tool_schemas": 777,
        "conversation": 1234,
        "tool_results": 555,
    }
    for total in (1, 7, 100, 9999, 1_000_003):
        split = apportion_components(chars, total)
        assert sum(split.values()) == total, total
        # Every component key is present, even the zero ones.
        assert set(split) == set(COMPONENT_KEYS)


def test_apportion_zero_context_is_all_zero():
    chars = {"conversation": 500, "system_prompt": 500}
    split = apportion_components(chars, 0)
    assert set(split) == set(COMPONENT_KEYS)
    assert all(v == 0 for v in split.values())


def test_apportion_is_deterministic():
    chars = {"system_prompt": 500, "conversation": 500, "tool_results": 500}
    a = apportion_components(chars, 1000)
    b = apportion_components(chars, 1000)
    assert a == b


def test_snapshot_component_chars_separates_regions():
    persona = "You are the assistant. " * 5
    custom = "## User's custom instructions\n\nbe terse"
    # The whole custom section starts at its header; everything before the
    # header (persona + the blank-line separator) is system_prompt.
    separator = "\n\n"
    block0 = persona + separator + custom
    tools = [
        AgentTool(
            name="bash",
            description="run a shell command",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            execute=_noop,
        )
    ]
    request = ChatRequest(
        model=ModelSpec(provider="anthropic", model_id="m"),
        system_blocks=[
            block0,
            "## Available tools\ninventory prose",
            "env facts",
            "<skills>k</skills>",
        ],
        messages=[
            Message(role="user", content=[TextContent(text="hello there")]),
            Message(
                role="tool",
                tool_call_id="t1",
                tool_name="bash",
                content=[TextContent(text="command output")],
            ),
        ],
        tools=tools,
    )
    chars = snapshot_component_chars(request)
    # system_prompt is persona + separator (everything up to the header).
    assert chars["system_prompt"] == len(persona) + len(separator)
    assert chars["custom_instructions"] == len(custom)
    assert chars["system_prompt"] + chars["custom_instructions"] == len(block0)
    assert chars["tool_inventory"] == len("## Available tools\ninventory prose")
    assert chars["environment"] == len("env facts")
    assert chars["knowledge"] == len("<skills>k</skills>")
    assert chars["conversation"] == len("hello there")
    assert chars["tool_results"] == len("command output")
    # Tool schema is name + description + compact params JSON, and is nonzero.
    assert chars["tool_schemas"] > len("bash") + len("run a shell command")
    # No image blocks here, so the images bucket is empty.
    assert chars["images"] == 0


def test_snapshot_component_chars_splits_images_from_text():
    # An image block in a message must attribute to ``images``, NOT to the text
    # bucket the message sits in — and the text chars beside it must stay in
    # that text bucket. This is the double-counting guard: apportionment splits
    # a fixed total by chars, so an image counted in both would over-weight its
    # text bucket. Images come from BOTH conversation and tool messages.
    request = ChatRequest(
        model=ModelSpec(provider="anthropic", model_id="m"),
        system_blocks=["", "", "", ""],
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="look at this"),
                    ImageContent(data="deadbeef", mime_type="image/png"),
                ],
            ),
            Message(
                role="tool",
                tool_call_id="t1",
                tool_name="screenshot",
                content=[
                    TextContent(text="captured"),
                    ImageContent(data="cafe", mime_type="image/png"),
                ],
            ),
        ],
        tools=[],
    )
    chars = snapshot_component_chars(request)
    # Text chars stay in their own buckets, unaffected by the images beside them.
    assert chars["conversation"] == len("look at this")
    assert chars["tool_results"] == len("captured")
    # Two image blocks (one conversation, one tool) sum into ``images`` and
    # nowhere else — the flat char proxy per image, so a positive multiple of 2.
    assert chars["images"] > 0
    assert chars["images"] % 2 == 0
    # The image chars are NOT also folded into the text buckets (the guard).
    assert chars["conversation"] + chars["tool_results"] == len("look at this") + len("captured")


def test_aggregate_generation_and_cache_rate():
    agg = UsageAggregate(
        calls=3,
        ok_calls=3,
        input_tokens=1000,
        output_tokens=500,
        cache_read_tokens=8000,
        cache_write_tokens=200,
        reasoning_tokens=120,
        context_tokens=9200,
    )
    # generation = output - reasoning (thinking is a subset of output).
    assert agg.generation_tokens == 380
    # total billed = full input context (incl. cache) + output. context_tokens
    # is the normalised full input, so 9200 + 500 = 9700 — NOT input+output,
    # which would drop the cache volume on a cache-exclusive provider (A1).
    assert agg.total_tokens == 9700
    # cache hit rate = cache_read / context, capped at 1.0.
    assert agg.cache_hit_rate is not None
    assert round(agg.cache_hit_rate, 4) == round(8000 / 9200, 4)


def test_total_tokens_includes_cache_on_cache_exclusive_provider():
    # Anthropic reports input_tokens EXCLUDING cache; context_tokens normalises
    # to the full input. total_tokens must use context (A1 regression): a 100k
    # cached turn must not report ~7k.
    agg = UsageAggregate(
        input_tokens=5000,  # fresh input only (Anthropic shape)
        cache_read_tokens=90_000,
        cache_write_tokens=5000,
        output_tokens=2000,
        context_tokens=100_000,  # input + cache_read + cache_write
    )
    assert agg.total_tokens == 102_000  # context + output, not input + output


def test_cost_usd_from_micro():
    agg = UsageAggregate(calls=2, cost_micro=8_340_000, cost_known_calls=2)
    assert agg.cost_usd == 8.34
    assert agg.cost_is_known is True
    assert agg.cost_is_partial is False


def test_cost_partial_when_some_calls_unpriced():
    # 10 calls, only 7 priceable -> the dollar figure is a lower bound.
    agg = UsageAggregate(calls=10, cost_micro=1_500_000, cost_known_calls=7)
    assert agg.cost_is_partial is True
    assert agg.cost_is_known is True


def test_cost_unknown_when_nothing_priced():
    # A local-model-only run: no call had a price.
    agg = UsageAggregate(calls=5, cost_micro=0, cost_known_calls=0)
    assert agg.cost_is_known is False
    assert agg.cost_is_partial is True  # 0 < 5
    assert agg.cost_usd == 0.0


def test_callsnapshot_carries_cost():
    snap = CallSnapshot(
        ts_ms=1,
        session_id="s",
        provider="anthropic",
        model_id="m",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        context_tokens=2,
        component_chars={},
        cost_micro=12345,
        cost_known=True,
    )
    assert snap.cost_micro == 12345
    assert snap.cost_known is True


def test_aggregate_cache_rate_none_without_context():
    agg = UsageAggregate(calls=1, context_tokens=0, cache_read_tokens=0)
    assert agg.cache_hit_rate is None


def test_aggregate_generation_never_negative():
    # A provider that reports reasoning >= output (shouldn't happen, but the
    # math must stay non-negative rather than showing a negative generation).
    agg = UsageAggregate(output_tokens=100, reasoning_tokens=150)
    assert agg.generation_tokens == 0


def test_fresh_tokens_independent_of_provider_input_shape():
    # Anthropic: input already excludes cache, so fresh == input.
    anthropic = UsageAggregate(
        input_tokens=5_000,
        cache_read_tokens=90_000,
        cache_write_tokens=5_000,
        context_tokens=100_000,
    )
    assert anthropic.fresh_tokens == 5_000
    # OpenAI: input already includes cache, so fresh is the remainder.
    openai = UsageAggregate(
        input_tokens=100_000,
        cache_read_tokens=80_000,
        cache_write_tokens=0,
        context_tokens=100_000,
    )
    assert openai.fresh_tokens == 20_000
    # Never negative even if a provider over-reports cache against context.
    over = UsageAggregate(
        input_tokens=10,
        cache_read_tokens=80,
        cache_write_tokens=30,
        context_tokens=100,
    )
    assert over.fresh_tokens == 0


def test_callsnapshot_is_frozen_scalars():
    # The snapshot is handed to a background thread; it must be a plain value.
    snap = CallSnapshot(
        ts_ms=1,
        session_id="s",
        provider="p",
        model_id="m",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        context_tokens=2,
        component_chars={"conversation": 4},
        ok=True,
    )
    assert snap.session_id == "s"
    # frozen dataclass: attribute assignment raises.
    try:
        snap.session_id = "x"  # type: ignore[misc]
        raised = False
    except Exception:
        raised = True
    assert raised


def test_price_snapshot_prefers_provider_reported_usd_cost():
    """A snapshot with ``usd_cost`` stores that figure even when the table differs.

    OpenRouter (and any compat provider that reports ``usage.cost``) used to be
    silently re-estimated because ``CallSnapshot`` had no field for the reported
    dollar and ``price_snapshot`` only consulted the registry. $0.0075 must
    become 7500 micro-USD, not Opus-or-whatever list math on 2M tokens.
    """
    snap = CallSnapshot(
        ts_ms=1,
        session_id="s",
        provider="openrouter",
        model_id="anthropic/claude-opus-4-8",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        context_tokens=1_000_000,
        usd_cost=0.0075,
    )
    cost_micro, known = price_snapshot(snap)
    assert known is True
    assert cost_micro == 7500


def test_price_snapshot_reported_zero_is_known_free():
    """A real billed-as-free ``0.0`` must not collapse into ``$—``."""
    snap = CallSnapshot(
        ts_ms=1,
        session_id="s",
        provider="openrouter",
        model_id="free/sku",
        input_tokens=10,
        output_tokens=10,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        context_tokens=10,
        usd_cost=0.0,
    )
    cost_micro, known = price_snapshot(snap)
    assert known is True
    assert cost_micro == 0


def test_session_table_labels_leaves_unique_labels_untouched():
    labels = session_table_labels({"aa11": "Fix the rollup", "bb22": "Rename sessions"})
    assert labels == {"aa11": "Fix the rollup", "bb22": "Rename sessions"}


def test_session_table_labels_disambiguates_identical_names():
    """Siblings compose byte-identical names; the table must still address them."""
    names = {f"{i}f3a9c2e1b7d": "reviewer · Article-search-svc schema review" for i in range(4)}
    labels = session_table_labels(names)
    assert len(set(labels.values())) == 4
    assert all(len(v) <= SESSION_LABEL_CHARS for v in labels.values())
    # The suffix survives truncation — a disambiguator that is cut off is not one.
    for sid, label in labels.items():
        assert label.endswith(sid[:4])


def test_session_table_labels_widens_the_fragment_until_it_separates():
    """A 4-char fragment that still collides grows rather than giving up."""
    names = {f"abcdefgh{i}": "coder · one shared parent task" for i in range(3)}
    labels = session_table_labels(names)
    assert len(set(labels.values())) == 3


def test_session_table_labels_widens_an_unnamed_row_instead_of_repeating_its_id():
    """An unnamed row already renders an id prefix; it must not get a second copy."""
    names = {"lop-eval-ep-0a52bce248bd": "", "lop-eval-ep-0ce67ac2d3a1": ""}
    labels = session_table_labels(names)
    assert len(set(labels.values())) == 2
    for sid, label in labels.items():
        assert sid.startswith(label)
        assert "·" not in label


def test_session_table_labels_never_exceeds_the_table_width():
    names = {f"{i:012x}": "x" * 80 for i in range(5)}
    assert all(len(v) <= SESSION_LABEL_CHARS for v in session_table_labels(names).values())


def test_a_truncated_label_is_marked_with_an_ellipsis():
    """Design D1/D5: a cut name must SAY it was cut.

    A bare mid-token cut renders ``Apply config.`` for ``Apply configuration
    changes to the runner`` — a trailing period that reads as a complete
    sentence — so the reader cannot tell a full title from a fragment. The
    sibling ``/resume`` picker settled this the other way and its docstring
    states why: a prefix of a sentence is still recognisable, but only when the
    reader can see it IS a prefix.
    """
    labels = session_table_labels({"aa11": "Apply configuration changes to the runner"}, 32)
    assert labels["aa11"].endswith("…")
    assert "Apply config" in labels["aa11"]
    # Trailing punctuation goes with the cut word rather than sitting in front
    # of the marker, the same rule ``resume._condense`` applies.
    assert "…" not in labels["aa11"][:-1]


def test_a_label_that_fits_is_left_exactly_alone():
    """The marker is a cost paid only where something was actually removed."""
    labels = session_table_labels({"aa11": "Fix the rollup"}, 32)
    assert labels == {"aa11": "Fix the rollup"}


def test_condense_label_matches_the_resume_pickers_rule():
    """The two sibling surfaces must cut the same way.

    ``condense_label`` is a deliberate duplicate of ``resume._condense`` (the
    dependency may only point one way — analytics may read resume, never the
    reverse), so this pins them together: a divergence here means the analytics
    table and the ``/resume`` picker start rendering the same session name
    differently, which is exactly the inconsistency D1 reported.

    The ONE sanctioned difference is the trailing ``·``, which only analytics
    composes into a label — asserted separately below so an accidental
    divergence still fails here.
    """
    from local_operator.resume import _condense

    samples = [
        "Apply configuration changes to the runner",
        "Fix subagent effort levels per model",
        "one",
        "",
        "   spaced   out   words   here   ",
        "trailing punctuation, here it is;",
    ]
    for text in samples:
        for cap in (2, 8, 12, 25, 30, 32, 48, 200):
            assert condense_label(text, cap) == _condense(text, cap), (text, cap)


def test_a_composed_label_never_ends_on_a_dangling_separator():
    """A subagent label is ``<role> · <parent title>``.

    A budget narrow enough to condense the title away otherwise leaves
    ``architect ·… · 1aae`` — a separator with nothing either side, which reads
    as a rendering fault rather than a shortened title. 20 such rows on the
    operator's backfilled ledger at a 30-cell budget.
    """
    names = {f"{i:012x}": "architect · Auto-update inactive session names" for i in range(5)}
    for budget in (12, 16, 20, 24, 30, 32, 48):
        for label in session_table_labels(names, budget).values():
            head = label.rpartition(" · ")[0] or label
            assert not head.rstrip("…").rstrip().endswith("·"), (budget, label)


def test_the_label_budget_follows_the_frame_not_a_constant():
    """Design D2: a wide frame must spend its width on the name.

    ``SESSION_LABEL_CHARS`` is a FALLBACK for callers with no frame, not the
    rendered budget. The panel offers 48 cells at 140 columns and 30 at 71, so
    composing everything against a fixed 32 both mutilated wide rows that had
    room to spare and overran the narrow column.
    """
    name = "coder · Fix subagent effort levels per model"
    wide = session_table_labels({"aa11": name}, 48)["aa11"]
    narrow = session_table_labels({"aa11": name}, 30)["aa11"]
    assert wide == name, "a 43-char title fits 48 cells and must not be cut"
    assert len(narrow) <= 30 and narrow.endswith("…")


def test_a_label_never_exceeds_the_budget_it_was_given():
    """The invariant every width depends on, checked across widths and shapes.

    The old ``<= 32`` assertion used 12-char ids only, so it could not see the
    case review F8 found: an unbounded fragment growing past the budget.
    """
    shapes = {
        "hex": [f"{i:012x}" for i in range(40)],
        "long-eval": [f"lop-eval-ep-{i:020x}" for i in range(5)],
        "shared-prefix": ["a" * 34 + str(i) for i in range(4)],
    }
    for budget in (12, 20, 30, 32, 48, 60):
        for ids in shapes.values():
            for name in ("reviewer · Article-search-svc schema review", "x" * 80, "ab", ""):
                labels = session_table_labels({sid: name for sid in ids}, budget)
                assert all(len(v) <= budget for v in labels.values()), (budget, labels)


def test_a_suffixed_label_always_keeps_some_of_its_name():
    """Review F8/F9: the fragment may not consume the name it qualifies.

    With the fragment unbounded, an id long enough drove ``room`` to 0 and the
    row rendered as a bare ``· <id>`` — a leading separator and no name, which
    reads as an UNNAMED row and is a worse lie than an ambiguous one.
    """
    ids = ["a" * 40 + str(i) for i in range(3)]
    labels = session_table_labels({sid: "coder · shared parent title" for sid in ids}, 32)
    for label in labels.values():
        assert not label.lstrip().startswith("·"), label
        assert label.split(" · ")[0].strip(), label
        assert label.startswith("coder"), label


def test_two_groups_that_condense_to_one_stem_are_still_told_apart():
    """Review F7: grouping must be on what is RENDERED, not on the raw name.

    Two different names that condense to the same stem are the same string on
    screen. Grouped on the pre-cut name, each group chose its fragment believing
    itself resolved, and two rows could still render identically.
    """
    names = {
        "1a2b00000001": "reviewer - Article-search service schema review alpha",
        "1a2b00000002": "reviewer - Article-search service schema review beta",
        "1a2b00000003": "reviewer - Article-search service schema review alpha",
        "1a2b00000004": "reviewer - Article-search service schema review beta",
    }
    labels = session_table_labels(names, 32)
    assert len(set(labels.values())) == len(names), labels


def _cost(micro: int, *, calls: int = 1, known: int | None = None) -> UsageAggregate:
    """A minimal priced scope: cost is what these tests are about."""
    return UsageAggregate(
        calls=calls,
        ok_calls=calls,
        context_tokens=micro,
        cost_micro=micro,
        cost_known_calls=calls if known is None else known,
    )


def test_sum_aggregates_sums_counters_so_the_marks_stay_right():
    """The lower-bound and unknown marks are DERIVED from counters. Summing the
    counters composes them correctly for a mixed subtree; OR-ing the booleans
    would render a real spend as ``$—``."""
    from local_operator.analytics.model import sum_aggregates

    priced = _cost(1_000_000, calls=2, known=2)
    partly = _cost(500_000, calls=4, known=1)
    unpriced = _cost(0, calls=3, known=0)

    # Priced parent + partly-unpriced child: the tree total IS a lower bound.
    mixed = sum_aggregates([priced, partly])
    assert mixed.cost_micro == 1_500_000
    assert mixed.cost_is_known is True
    assert mixed.cost_is_partial is True

    # Unpriced parent + priced child: a real figure with a ``+``, NOT ``$—``.
    # This is the case boolean-OR gets wrong.
    rescued = sum_aggregates([unpriced, priced])
    assert rescued.cost_is_known is True
    assert rescued.cost_micro == 1_000_000

    # Nothing priceable anywhere stays unknown.
    nothing = sum_aggregates([unpriced, _cost(0, calls=1, known=0)])
    assert nothing.cost_is_known is False


def test_forest_roots_sum_to_the_table_total():
    """THE invariant. A per-session table whose rows do not add to the total
    printed above them is a worse defect than the one being fixed, so rolling
    children up REQUIRES removing them from the top level."""
    from local_operator.analytics.model import build_session_forest

    by_session = {
        "root": _cost(1_000_000),
        "kid1": _cost(2_000_000),
        "kid2": _cost(3_000_000),
        "grandkid": _cost(4_000_000),
        "solo": _cost(5_000_000),
    }
    parents = {"kid1": "root", "kid2": "root", "grandkid": "kid1"}
    forest = build_session_forest(by_session, parents)

    grand_total = sum(a.cost_micro for a in by_session.values())
    assert sum(node.total.cost_micro for node in forest) == grand_total == 15_000_000

    # The naive fix — roll up AND keep listing children — double-counts.
    def every(nodes):
        for node in nodes:
            yield node
            yield from every(node.children)

    assert sum(n.total.cost_micro for n in every(forest)) > grand_total

    roots = {node.session_id for node in forest}
    assert roots == {"root", "solo"}
    root = next(n for n in forest if n.session_id == "root")
    assert root.own.cost_micro == 1_000_000
    assert root.total.cost_micro == 10_000_000  # own + both kids + the grandkid
    # And every session is placed exactly once, which is what the sum rests on.
    assert sorted(n.session_id for n in every(forest)) == sorted(by_session)


def test_forest_keeps_an_orphaned_child_as_a_root():
    """A parent pruned by retention must not take its child's dollars off the
    table: an edge to a session with no row in scope is not an edge here."""
    from local_operator.analytics.model import build_session_forest

    by_session = {"kid": _cost(2_000_000)}
    forest = build_session_forest(by_session, {"kid": "pruned-parent"})
    assert [n.session_id for n in forest] == ["kid"]
    assert forest[0].total.cost_micro == 2_000_000


def test_forest_breaks_a_cycle_without_losing_a_session():
    """A cyclic edge set claims every member has a parent, so nothing looks like
    a root. Dropping them would be money missing from the column."""
    from local_operator.analytics.model import build_session_forest

    by_session = {"a": _cost(1_000_000), "b": _cost(2_000_000)}
    forest = build_session_forest(by_session, {"a": "b", "b": "a"})

    def every(nodes):
        for node in nodes:
            yield node
            yield from every(node.children)

    placed = sorted(n.session_id for n in every(forest))
    assert placed == ["a", "b"]
    assert sum(n.total.cost_micro for n in forest) == 3_000_000


def test_forest_ignores_a_self_parent_edge():
    """The real ledger carries 224 self-parent rows."""
    from local_operator.analytics.model import build_session_forest

    forest = build_session_forest({"s": _cost(7)}, {"s": "s"})
    assert [n.session_id for n in forest] == ["s"]
    assert forest[0].total.cost_micro == 7


# --- The durable ledger's clock independence ----------------------------------
#
# The defect these cover: the ledger's row is FINAL (priced once on the writer
# thread and never recomputed), so a time-of-use window applied at READ time
# would move a stored figure under the reader's feet. The window that belongs on
# a row is the one its own call ran in, which is exactly what `CallSnapshot.ts_ms`
# records — and what `tariff.moment_for` reads off it.

#: 2026-09-14 (a Monday) 07:00 UTC is peak; 12:00 UTC is off-peak.
_PEAK_MS = int(datetime(2026, 9, 14, 7, 0, tzinfo=timezone.utc).timestamp() * 1000)
_OFF_PEAK_MS = int(datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _peak_priced_snapshot(ts_ms: int) -> CallSnapshot:
    """One DeepSeek call of 1M input tokens, stamped at ``ts_ms``."""
    return CallSnapshot(
        ts_ms=ts_ms,
        session_id="s1",
        provider="deepseek",
        model_id="deepseek-flash",
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        context_tokens=1_000_000,
    )


@pytest.mark.parametrize(
    ("call_ms", "stored_micro"),
    [
        (_PEAK_MS, 300_000),  # 1M tokens × $0.30/MTok at full price
        (_OFF_PEAK_MS, 150_000),  # the same call at the published half
    ],
)
def test_the_ledger_prices_at_the_calls_own_moment_not_the_readers(
    call_ms: int, stored_micro: int, monkeypatch
) -> None:
    """The ledger's stored figure follows ``ts_ms``, whatever the clock says.

    Both directions are exercised against a clock deliberately parked in the
    OTHER window: a row priced at "now" would come out 2x wrong here, and the
    error would be invisible on read because the row is never repriced.
    """
    from local_operator.model import tariff

    for clock_ms in (_PEAK_MS, _OFF_PEAK_MS):
        monkeypatch.setattr(
            tariff, "now_utc", lambda ms=clock_ms: datetime.fromtimestamp(ms / 1000, timezone.utc)
        )
        cost_micro, known = price_snapshot(_peak_priced_snapshot(call_ms))
        assert known, "the DeepSeek row must resolve for this test to mean anything"
        assert cost_micro == stored_micro, f"clock={clock_ms}"


def test_a_provider_reported_dollar_is_stored_unscaled_by_any_schedule(monkeypatch) -> None:
    """A receipt reaches the ledger verbatim: no 0.5 and no 2.0 anywhere."""
    from local_operator.model import tariff

    monkeypatch.setattr(
        tariff, "now_utc", lambda: datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc)
    )
    snapshot = dataclasses.replace(_peak_priced_snapshot(_PEAK_MS), usd_cost=0.0075)
    assert price_snapshot(snapshot) == (7500, True)


# -- the request fingerprint -------------------------------------------------
#
# ``prompt_hash`` exists because nothing else retained after a call says what
# the model was actually given. These tests pin its three load-bearing
# properties: same context -> same digest, changed context -> changed digest,
# and every non-context input ignored so two calls over the same prefix stay
# comparable.


def _fingerprint_request(**overrides):
    base = ChatRequest(
        model=ModelSpec(provider="radient", model_id="auto"),
        system_blocks=["persona", "## Available tools\ntools", "env", "<skills/>"],
        messages=[Message(role="user", content=[TextContent(text="hello")])],
        tools=[
            AgentTool(
                name="bash",
                description="run",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                execute=_noop,
            )
        ],
    )
    return base.model_copy(update=overrides) if overrides else base


def test_request_fingerprint_is_stable_for_the_same_request() -> None:
    """Recomputable from the same request, which is the whole point: a stored
    digest is only evidence if a later replay of the request reproduces it."""
    first = request_fingerprint(_fingerprint_request())
    second = request_fingerprint(_fingerprint_request())
    assert first == second
    assert len(first[0]) == 64


def test_request_fingerprint_hashes_one_message_at_a_time(monkeypatch) -> None:
    """The digest is of the whole canonical document, but the document is never built.

    Both halves matter: the digest must equal the one-string form (stored
    ``prompt_hash`` values are compared across builds), and no single encode may
    span two messages, because that string is a copy of the entire context on
    every model call.
    """
    from local_operator.analytics import model as model_mod

    texts = ["caf\u00e9 \U0001f389 " + "a" * 500, "b" * 500, 'quote " and \\ slash']
    request = _fingerprint_request(
        messages=[Message(role="user", content=[TextContent(text=text)]) for text in texts]
    )
    canonical = {
        "v": model_mod._PROMPT_FINGERPRINT_VERSION,
        "system_blocks": list(request.system_blocks),
        "messages": [model_mod._fingerprint_message(message) for message in request.messages],
        "tools": [[tool.name, tool.description, tool.parameters] for tool in request.tools],
    }
    document = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    pieces: list[str] = []
    dumps = json.dumps

    def recording_dumps(*args: Any, **kwargs: Any) -> str:
        pieces.append(dumps(*args, **kwargs))
        return pieces[-1]

    monkeypatch.setattr(model_mod.json, "dumps", recording_dumps)
    digest, count = request_fingerprint(request)

    assert digest == hashlib.sha256(document.encode("utf-8")).hexdigest()
    assert count == len(request.system_blocks) + len(texts)
    assert not [piece for piece in pieces if "a" * 500 in piece and "b" * 500 in piece]


def test_request_fingerprint_changes_when_a_message_is_appended() -> None:
    request = _fingerprint_request()
    grown = request.model_copy(
        update={
            "messages": [
                *request.messages,
                Message(role="assistant", content=[TextContent(text="hi")]),
            ]
        }
    )
    assert request_fingerprint(grown)[0] != request_fingerprint(request)[0]


def test_request_fingerprint_changes_when_prompt_context_changes() -> None:
    """Every covered input moves the digest: a swapped system block, a renamed
    tool, an edited tool result. A digest that survives a changed block would be
    unable to answer "was this the right context?"."""
    base = _fingerprint_request()
    for changed in (
        {"system_blocks": ["persona EDITED", "## Available tools\ntools", "env", "<skills/>"]},
        {"messages": [Message(role="user", content=[TextContent(text="goodbye")])]},
        {"tools": []},
        # The route is NOT on this list any more: as of form version 2 the digest
        # means "this context", not "this context on this route" (round-1 review
        # R1-2), so a different ``ModelSpec`` must NOT move it. That direction is
        # pinned by ``test_request_fingerprint_is_blind_to_the_route_that_serves_it``.
    ):
        assert request_fingerprint(base.model_copy(update=changed))[0] != (
            request_fingerprint(base)[0]
        ), changed


def test_request_fingerprint_ignores_routing_and_sampling_knobs() -> None:
    """``prompt_cache_key``, the host pin, sampling and effort choose HOW the
    same context is served. Folding them in would make two calls over identical
    context hash differently and defeat the comparison."""
    base = _fingerprint_request()
    variant = base.model_copy(
        update={
            "prompt_cache_key": "session-abc",
            "provider_affinity": "AtlasCloud",
            "provider_avoid": ["Novita"],
            "temperature": 0.9,
            "max_tokens": 1234,
            "effort_ceiling": "low",
            "purpose": "compaction",
        }
    )
    assert request_fingerprint(variant) == request_fingerprint(_fingerprint_request())


def test_request_fingerprint_counts_the_composed_messages() -> None:
    """``message_count`` is the composed count (system blocks + messages), taken
    before any per-dialect adaptation, so it means one thing on every wire and
    matches what the hash covers."""
    request = _fingerprint_request()
    assert request_fingerprint(request)[1] == len(request.system_blocks) + len(request.messages)


def test_request_fingerprint_summarises_media_without_hashing_bytes() -> None:
    """An image counts as PRESENCE, never as bytes: digesting media on the turn's
    own path would copy megabytes per call, and counts already answer the
    question. Adding a second image must still move the digest."""
    one = _fingerprint_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="look"),
                    ImageContent(data="aGVsbG8=", mime_type="image/png"),
                ],
            )
        ]
    )
    two = _fingerprint_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="look"),
                    ImageContent(data="aGVsbG8=", mime_type="image/png"),
                    ImageContent(data="d29ybGQ=", mime_type="image/png"),
                ],
            )
        ]
    )
    assert request_fingerprint(one)[0] != request_fingerprint(two)[0]
    # Different BYTES for the same single image deliberately share a digest:
    # bytes are excluded, presence is what is covered.
    other_bytes = _fingerprint_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="look"),
                    ImageContent(data="d29ybGQ=", mime_type="image/png"),
                ],
            )
        ]
    )
    assert request_fingerprint(other_bytes)[0] == request_fingerprint(one)[0]


def test_request_fingerprint_is_blind_to_the_route_that_serves_it() -> None:
    """Round-1 review R1-2: the digest means "this context", never "this context
    on this route".

    ``provider`` / ``model_id`` left the canonical form at version 2 because the
    comparison this column exists for IS the failover one: identical context
    served from a different provider must compare equal, with the route left
    legible in the row's own ``provider`` / ``model_id`` / ``served_model``
    columns. Before the change these two requests hashed differently.
    """
    base = _fingerprint_request()
    failover = base.model_copy(
        update={"model": ModelSpec(provider="openrouter", model_id="deepseek/deepseek-v4.1")}
    )
    assert request_fingerprint(failover) == request_fingerprint(base)


def test_request_fingerprint_sees_a_tool_error_flag() -> None:
    """Round-1 review R1-1: ``is_error`` reaches the wire -- the Anthropic client
    sends ``is_error: true`` on the ``tool_result`` block -- so it changes what
    the model reads. The record omitted it while the docstring claimed it was
    covered; the two now agree."""
    ok = _fingerprint_request(
        messages=[Message(role="tool", tool_call_id="c1", content=[TextContent(text="boom")])]
    )
    failed = _fingerprint_request(
        messages=[
            Message(
                role="tool",
                tool_call_id="c1",
                is_error=True,
                content=[TextContent(text="boom")],
            )
        ]
    )
    assert request_fingerprint(failed)[0] != request_fingerprint(ok)[0]


def test_request_fingerprint_sees_where_media_sits_among_text() -> None:
    """R1-1: ORDER matters, not just membership. The old record collected the
    texts and collapsed media into a sorted count, so these two messages -- the
    same two text blocks and the same single image, interleaved differently --
    hashed alike."""
    media_between = _fingerprint_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="before"),
                    ImageContent(data="aGVsbG8=", mime_type="image/png"),
                    TextContent(text="after"),
                ],
            )
        ]
    )
    media_last = _fingerprint_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="before"),
                    TextContent(text="after"),
                    ImageContent(data="aGVsbG8=", mime_type="image/png"),
                ],
            )
        ]
    )
    assert request_fingerprint(media_between)[0] != request_fingerprint(media_last)[0]


def test_request_fingerprint_covers_the_native_replay_substrate() -> None:
    """R1-1: replayed native items ARE request context -- all four wire builders
    splice them back into the outgoing body -- so a rebuild that drops the
    payload changes what the model is given and must move the digest.

    It must stay BOUNDED while doing so: the items are the response's own bytes
    (one reasoning block can outweigh the whole visible turn) and this runs on
    the event loop, so the summary covers item type/id and the true count, never
    the content. The collisions that trade accepts are pinned below.
    """

    def _with_items(items: list[dict[str, Any]]) -> Any:
        return _fingerprint_request(
            messages=[
                Message(
                    role="assistant",
                    content=[TextContent(text="done")],
                    provider_payload={"native_replay": {"items": items}},
                )
            ]
        )

    carried = _with_items(
        [
            {"type": "reasoning", "id": "rs_1", "content": "x" * 100_000},
            {"type": "message", "id": "msg_1"},
        ]
    )
    dropped = _fingerprint_request(
        messages=[Message(role="assistant", content=[TextContent(text="done")])]
    )
    assert request_fingerprint(carried)[0] != request_fingerprint(dropped)[0]
    # Stable across a recomposition of the same context -- the one property the
    # column is worth anything for.
    assert request_fingerprint(carried) == request_fingerprint(
        _with_items(
            [
                {"type": "reasoning", "id": "rs_1", "content": "x" * 100_000},
                {"type": "message", "id": "msg_1"},
            ]
        )
    )
    # Content is NOT covered (a different reasoning body under the same item
    # types/ids collides). Stated here so nobody reads that as a bug later.
    assert (
        request_fingerprint(
            _with_items(
                [
                    {"type": "reasoning", "id": "rs_1", "content": "y" * 100_000},
                    {"type": "message", "id": "msg_1"},
                ]
            )
        )[0]
        == request_fingerprint(carried)[0]
    )
    # Truncation cannot collide with a genuinely shorter list: the true count is
    # recorded beside the capped marker prefix.
    assert (
        request_fingerprint(
            _with_items([{"type": "message", "id": f"m{index}"} for index in range(32)])
        )[0]
        != request_fingerprint(
            _with_items([{"type": "message", "id": f"m{index}"} for index in range(33)])
        )[0]
    )


def test_request_fingerprint_never_raises_on_a_hostile_tool_schema() -> None:
    """A diagnostic must not be the thing that breaks a turn. A non-JSON value is
    rendered as its type name — stable across calls, content-blind by design."""
    hostile = _fingerprint_request(
        tools=[
            AgentTool(
                name="weird",
                description="",
                parameters={"type": "object", "properties": {"x": object()}},
                execute=_noop,
            )
        ]
    )
    digest = request_fingerprint(hostile)
    assert len(digest[0]) == 64
    assert digest == request_fingerprint(hostile)
