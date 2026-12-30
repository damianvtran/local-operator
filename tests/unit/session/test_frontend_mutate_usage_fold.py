"""Fold-on-the-model summary path and fast receipt folding for live job deltas.

WHY. A live child accumulates hundreds of ``usage.cost_components`` receipts, so
one ``site=mutate`` roster tick serialized all of them into the job summary and
then re-validated them back into ``Usage`` rows to fold them down to the one or
two serving identities (~10 ms of reducer work per changed row). These tests
pin that the model-side fold is byte-identical to the generic
``_job_summary`` + ``bound_delta_rows_in_place`` reference route, that the
canonical state still keeps every receipt, and that the per-fold provider cache
does not change the answer.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.harness.types import Usage
from local_operator.model import configure as configure_module
from local_operator.session import frontend_state as module
from local_operator.session.frontend_state import (
    FrontendSessionState,
    FrontendStateStore,
    FrontendUpdate,
    JobState,
    _folded_components,
)


def _components() -> list[Usage]:
    rows: list[Usage] = []
    for i in range(120):
        anthropic = i % 3 != 0
        rows.append(
            Usage(
                provider="anthropic" if anthropic else "openai",
                model_id="claude-opus-4-6" if anthropic else "gpt-5",
                input_tokens=100 + i,
                output_tokens=20 + (i % 7),
                cache_read_tokens=i % 11,
                cache_write_tokens=i % 5,
                cache_write_5m_tokens=i % 5,
                cache_write_1h_tokens=(i % 5) if i % 2 else 0,
                context_tokens=1000 + i,
                reasoning_tokens=i % 13,
                reasoning_tokens_reported=bool(i % 2),
                usd_cost=None if i % 4 == 0 else 0.001 * (i + 1),
                estimated_usd_cost=0.002 * (i + 1),
                at_ms=1_700_000_000_000 + i,
                billing_basis="billed" if i % 2 else None,
                funding="api_key" if i % 3 else None,
                account_ref="acc-a" if i % 2 else None,
                openai_long_context=bool(i % 6 == 0),
                openai_service_tier="fast" if i % 5 == 0 else None,
            )
        )
    # One identity-less receipt must pass through untouched.
    rows.append(Usage(input_tokens=7, output_tokens=1))
    return rows


def _job(components: list[Usage], descendants: list[Usage] | None = None) -> JobState:
    return JobState(
        id="child-1",
        type="task",
        status="running",
        label="child",
        result_text="before",
        usage=Usage(
            provider="anthropic",
            model_id="claude-opus-4-6",
            input_tokens=12345,
            output_tokens=678,
            context_tokens=9000,
            usd_cost=1.25,
            cost_components=list(components),
        ),
        descendant_usage=[
            module.FrontendUsage.model_validate(u.model_dump(mode="json"))
            for u in (descendants or [])
        ],
    )


def _store(job: JobState) -> FrontendStateStore:
    return FrontendStateStore(FrontendSessionState(session_id="sess-fold", epoch="e1", jobs=[job]))


def test_mutate_delta_row_matches_reference_fold_byte_for_byte() -> None:
    components = _components()
    descendants = components[:30]
    store = _store(_job(components, descendants))
    canonical = store._state.jobs[0]
    assert canonical.usage is not None
    assert len(canonical.usage.cost_components) == len(components)
    assert len(canonical.descendant_usage) == len(descendants)

    moved = canonical.model_copy(update={"result_text": "after"})
    update = store.mutate(jobs=[moved])
    assert update is not None
    assert update.changes == {}, "a jobs-only tick must not add scalar fields"
    assert len(update.job_deltas["upserted"]) == 1
    row = update.job_deltas["upserted"][0]

    # Reference route: serialize the full row, then run the generic wire
    # bounds (including the old dict-round-trip usage fold).
    reference = module._job_summary(moved)
    module.bound_delta_rows_in_place([reference], roster_size=1)
    assert row == reference

    # The model-side fold collapsed the receipts into far fewer buckets.
    assert 0 < len(row["usage"]["cost_components"]) < len(components)
    assert 0 < len(row["descendant_usage"]) < len(descendants)
    assert row["usage"]["input_tokens"] == 12345
    # Canonical state still holds every receipt; only the wire row is folded.
    stored = store._state.jobs[0]
    assert stored.usage is not None
    assert len(stored.usage.cost_components) == len(components)
    assert len(store._state.jobs[0].descendant_usage) == len(descendants)


def test_mutate_usage_fold_preserves_state_frames_and_versions() -> None:
    components = _components()
    store = _store(_job(components))
    before = store._state
    received: list[FrontendUpdate] = []
    store.subscribe(received.append)
    store.subscribe(received.append)

    moved = before.jobs[0].model_copy(update={"result_text": "after"})
    update = store.mutate(jobs=[moved])
    assert update is not None
    assert len(received) == 2
    assert all(frame == update for frame in received)
    assert update.epoch == before.epoch
    assert update.sequence == before.sequence + 1
    assert store._state.sequence == before.sequence + 1
    assert update.job_deltas["roster_size"] == 1
    assert update.job_trajectory_appends == {}
    assert update.job_trajectory_replacements == []
    assert store._state.jobs[0].result_text == "after"
    stored = store._state.jobs[0]
    assert stored.usage is not None
    assert len(stored.usage.cost_components) == len(components)

    # Same candidate again is a proven no-op: no sequence move, no frame.
    assert store.mutate(jobs=[store._state.jobs[0]]) is None
    assert store._state.sequence == before.sequence + 1
    assert len(received) == 2


def test_folded_components_frozen_and_plain_inputs_agree() -> None:
    plain = _components()
    frozen = [module._freeze_usage(component) for component in plain]
    plain_json = [item.model_dump(mode="json") for item in _folded_components(plain)]
    frozen_json = [item.model_dump(mode="json") for item in _folded_components(frozen)]
    assert plain_json == frozen_json
    # The identity-less receipt is preserved (passthrough), not dropped.
    assert any(
        item.model_dump(mode="json") == plain[-1].model_dump(mode="json")
        for item in _folded_components(plain)
    )


def test_folded_components_rule_parity_fields() -> None:
    rows = [
        Usage(
            provider="anthropic",
            model_id="m",
            input_tokens=100,
            output_tokens=10,
            cache_read_tokens=5,
            cache_write_tokens=4,
            cache_write_1h_tokens=3,
            reasoning_tokens=2,
            reasoning_tokens_reported=True,
            usd_cost=None,
            estimated_usd_cost=0.1,
            context_tokens=500,
            account_ref="a",
            at_ms=1,
        ),
        Usage(
            provider="anthropic",
            model_id="m",
            input_tokens=-7,  # floored to 0
            output_tokens=20,
            cache_read_tokens=1,
            cache_write_tokens=2,
            cache_write_1h_tokens=9,  # clamped to cache_write_tokens=2
            reasoning_tokens=3,
            reasoning_tokens_reported=False,
            usd_cost=-1,  # rejected as a dollar figure
            estimated_usd_cost=0.2,
            context_tokens=600,
            account_ref="b",  # mismatch -> None
            at_ms=2,
        ),
    ]
    [folded] = _folded_components(rows)
    dump = folded.model_dump(mode="json")
    # Anthropic input excludes cache buckets, so no subtraction applies here;
    # the malformed -7 receipt is floored to 0 before summing: 100 + 0.
    assert dump["input_tokens"] == 100
    assert dump["output_tokens"] == 30
    assert dump["cache_read_tokens"] == 6
    assert dump["cache_write_tokens"] == 6
    assert dump["cache_write_1h_tokens"] == 5
    assert dump["reasoning_tokens"] == 5
    assert dump.get("reasoning_tokens_reported", False) is False
    assert dump["context_tokens"] == 600
    assert dump.get("account_ref") is None
    assert dump["cost_components"] == []
    assert dump["usd_cost"] is None
    assert dump["estimated_usd_cost"] == pytest.approx(0.30000000000000004)


def test_folded_components_caches_provider_wire_shape_per_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original = configure_module._cache_tokens_are_inside_input

    def spy(provider: str) -> bool:
        calls.append(provider)
        return original(provider)

    monkeypatch.setattr(configure_module, "_cache_tokens_are_inside_input", spy)
    components = _components()
    _folded_components(components)
    providers: set[str] = {component.provider for component in components if component.provider}
    assert sorted(calls) == sorted(providers), "one pure lookup per provider per fold"


def test_usage_cost_acceptance_rules_are_unchanged() -> None:
    def cost(value: Any) -> float | None:
        return configure_module._usage_cost({"usd_cost": value})

    assert cost(None) is None
    assert cost(True) is None
    assert cost(False) is None
    assert cost(-1) is None
    assert cost(float("inf")) is None
    assert cost(float("nan")) is None
    assert cost("nope") is None
    assert cost(2.5) == 2.5
    assert cost("3") == 3.0
    assert configure_module._usage_cost(Usage(usd_cost=1.25)) == 1.25
    assert configure_module._usage_cost(Usage(usd_cost=-2)) is None


def test_fold_usage_summary_strips_frontend_usage_extras_like_reference() -> None:
    """Follower-usage receipts carry extra metadata; the wire fold drops it."""
    components = [
        module.FrontendUsage.model_validate(
            {
                "provider": "anthropic",
                "model_id": "m",
                "input_tokens": 10 + i,
                "extra_meta": {"index": i},
            }
        )
        for i in range(5)
    ]
    job = JobState(
        id="child-extra",
        type="task",
        status="running",
        usage=Usage(
            provider="anthropic",
            model_id="m",
            input_tokens=5,
            cost_components=[
                Usage(provider="anthropic", model_id="m", input_tokens=10 + i) for i in range(3)
            ],
        ),
        descendant_usage=components,
    )
    store = FrontendStateStore(FrontendSessionState(session_id="s", epoch="e1", jobs=[job]))
    canonical = store._state.jobs[0]
    moved = canonical.model_copy(update={"result_text": "changed"})
    update = store.mutate(jobs=[moved])
    assert update is not None
    row = update.job_deltas["upserted"][0]

    reference = module._job_summary(moved)
    module.bound_delta_rows_in_place([reference], roster_size=1)
    assert row == reference
    assert all("extra_meta" not in entry for entry in row["descendant_usage"])


def test_single_receipt_list_is_left_unfolded() -> None:
    job = JobState(
        id="child-one",
        type="task",
        status="running",
        usage=Usage(
            provider="anthropic",
            model_id="m",
            input_tokens=5,
            cost_components=[Usage(provider="anthropic", model_id="m", input_tokens=4)],
        ),
        descendant_usage=[
            module.FrontendUsage.model_validate(
                {
                    "provider": "anthropic",
                    "model_id": "m",
                    "input_tokens": 1,
                    "extra_meta": 1,
                }
            )
        ],
    )
    store = FrontendStateStore(FrontendSessionState(session_id="s", epoch="e1", jobs=[job]))
    canonical = store._state.jobs[0]
    moved = canonical.model_copy(update={"result_text": "changed"})
    update = store.mutate(jobs=[moved])
    assert update is not None
    row = update.job_deltas["upserted"][0]
    reference = module._job_summary(moved)
    module.bound_delta_rows_in_place([reference], roster_size=1)
    assert row == reference
    assert len(row["usage"]["cost_components"]) == 1
    assert row["descendant_usage"][0]["extra_meta"] == 1


def test_wire_fold_stays_the_single_seam_on_mutate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(_job(_components()))
    monkeypatch.setattr(module, "_fold_job_usage_in_place", lambda _job: None)
    moved = store._state.jobs[0].model_copy(update={"result_text": "changed"})
    update = store.mutate(jobs=[moved])
    assert update is not None
    row = update.job_deltas["upserted"][0]
    # Neutralising the wire bound leaves the model-side summary unfolded, so
    # the seam cannot be bypassed by the pre-serialization fold.
    assert len(row["usage"]["cost_components"]) == len(_components())
