"""The highlight benchmark's scorer reads fences the way the parser does."""

from __future__ import annotations

import json

from scripts import bench_inline_ui_highlights as bench


def _scatter_block(opener: str, closer: str, highlight: list[object]) -> str:
    payload = {
        "type": "scatter",
        "title": "Pareto",
        "xLabel": "Cost",
        "yLabel": "Score",
        "data": [[1.2, 44], [1.0, 42]],
        "labels": ["Kimi K3.2 Flash", "Kimi K3.1 Pro"],
        "highlight": highlight,
    }
    return f"Prose\n{opener}lop-ui\n{json.dumps(payload)}\n{closer}\n"


def test_a_tilde_fence_scores_like_a_backtick_fence() -> None:
    spec = bench.SCENARIOS["pareto_scatter"]
    coerced = bench.score(_scatter_block("~~~", "~~~", ["Kimi K3.2 Flash"]), [], spec)
    assert coerced["fences"] == 1
    assert coerced["dropped_fences"] == 0
    assert coerced["types"] == ["scatter"]
    assert coerced["highlight_target_hit"] is True
    assert coerced["scatter_point_names"] == ["Kimi K3.2 Flash"]
    assert coerced["ok"] is True
    # A longer backtick run is one fence too, not zero and not three.
    assert bench.score(_scatter_block("````", "````", ["Kimi K3.2 Flash"]), [], spec)["ok"] is True


def test_the_target_must_be_named_by_one_highlight_at_a_word_boundary() -> None:
    spec = bench.SCENARIOS["pareto_scatter"]
    assert (
        bench.score(_scatter_block("~~~", "~~~", ["Kimi K3.1 Pro"]), [], spec)[
            "highlight_target_hit"
        ]
        is False
    )
    assert bench.names_target("Kimiko Pro", "Kimi") is False
    assert bench.names_target("Kimi K3.2 Flash", "Kimi") is True
    assert bench.names_target("W90", "W9") is False
    assert bench.names_target("W9", "W9") is True


def test_a_schema_rejected_fence_is_reported_as_dropped() -> None:
    broken = json.dumps({"type": "table", "title": "T", "columns": ["a", "b"], "rows": [["x"]]})
    result = bench.score(f"~~~lop-ui\n{broken}\n~~~\n", [], bench.SCENARIOS["table_row"])
    assert result["fences"] == 1
    assert result["dropped_fences"] == 1
    assert result["types"] == []
    assert result["ok"] is False


def test_fence_count_ignores_quoted_and_other_language_samples() -> None:
    assert bench.fence_count_of("> ```lop-ui\n> {}\n> ```\n") == 0
    assert bench.fence_count_of("```json\n{}\n```\n") == 0
    assert bench.fence_count_of("plain prose") == 0
    assert bench.fence_count_of("~~~lop-ui\n{}\n~~~\n") == 1


def test_case_payload_keeps_attempt_out_of_the_scenario_id(tmp_path) -> None:
    repeat_two = bench.case_payload("kimi/k3.2-flash", "pareto_scatter", {}, tmp_path, 30.0, 2, 2)
    assert repeat_two["scenario_id"] == "pareto_scatter"
    assert repeat_two["attempt"] == 2
    assert repeat_two["result"].endswith("kimi_k3.2-flash--pareto_scatter-r2.json")
    single = bench.case_payload("kimi/k3.2-flash", "pareto_scatter", {}, tmp_path, 30.0, 1, 1)
    assert single["result"].endswith("kimi_k3.2-flash--pareto_scatter.json")
