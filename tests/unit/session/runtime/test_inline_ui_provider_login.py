"""Synthetic provider-login viewer filtering and side-effect contracts."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from local_operator.providers import auth_store
from local_operator.session.inline_ui import inline_ui_provider_login_opt_in
from local_operator.session.inline_ui_text import (
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    project_inline_ui,
    terminal_inline_ui,
)
from local_operator.session.runtime.inline_ui_egress import (
    filter_desktop_provider_login,
    filter_live_provider_login,
    filter_provider_carrier,
    filter_provider_login,
    filter_sync_provider_login,
    fit_provider_carrier,
)

_PROVIDER = {
    "offset": 5,
    "payload": {
        "type": "provider-login",
        "target": {"kind": "mcp_plugin", "id": "notion"},
    },
}
_SIBLING = {
    "offset": 11,
    "payload": {"type": "bar", "title": "Counts", "data": [["A", 1]]},
}


def _payload() -> dict[str, Any]:
    return {
        "type": "message_update",
        "delta": "Open Settings → Integrations to log in.",
        "inline_ui": {
            "version": 1,
            "messages": {
                "provider-only": {
                    "version": 1,
                    "text": "guidance",
                    "widgets": [copy.deepcopy(_PROVIDER)],
                },
                "mixed": {
                    "version": 1,
                    "text": "guidance",
                    "widgets": [copy.deepcopy(_PROVIDER), copy.deepcopy(_SIBLING)],
                },
                "sibling": {
                    "version": 1,
                    "text": "prose",
                    "widgets": [{**copy.deepcopy(_SIBLING), "offset": 13}],
                },
                "already-null": None,
            },
        },
    }


def _rows(value: Any, message_id: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, dict):
        messages = value.get("messages")
        if isinstance(messages, dict) and message_id in messages:
            found.append(messages[message_id])
        for child in value.values():
            found.extend(_rows(child, message_id))
    elif isinstance(value, list):
        for child in value:
            found.extend(_rows(child, message_id))
    return found


def _placements(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        payload = value.get("payload")
        if isinstance(payload, dict) and "offset" in value:
            found.append(value)
        for child in value.values():
            found.extend(_placements(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_placements(child))
    return found


def _carrier(kind: str) -> Any:
    if kind == "event":
        return _payload()
    if kind == "live":
        return {"live_events": [_payload()]}
    if kind == "sync":
        return {
            "snapshot": {"live_events": [_payload()]},
            "display_history": _payload(),
            "live_events": [_payload()],
        }
    payload = _payload()
    if kind == "desktop-event":
        return {"type": "event", "payload": payload}
    if kind == "desktop-update":
        return {
            "type": "frontend.update",
            "payload": {"changes": {"live_events": [payload]}},
        }
    if kind == "desktop-snapshot":
        return {
            "type": "frontend.replace",
            "payload": {"frontend": {"snapshot": {"live_events": [payload]}}},
        }
    if kind == "desktop-display-history":
        return {"type": "snapshot", "payload": {"display_history": payload}}
    if kind == "desktop-history":
        return {"type": "snapshot", "payload": {"history": payload}}
    raise AssertionError(kind)


def _filter_carrier(kind: str, carrier: Any, *, capable: bool) -> Any:
    if kind == "event":
        return filter_provider_login(carrier, capable=capable)
    if kind == "live":
        return filter_live_provider_login(carrier, capable=capable)
    if kind == "sync":
        return filter_sync_provider_login(carrier, capable=capable)
    return filter_desktop_provider_login(carrier, capable=capable)


def test_provider_opt_in_omits_false_fields() -> None:
    assert inline_ui_provider_login_opt_in(False) == {}
    assert inline_ui_provider_login_opt_in(0) == {}
    assert inline_ui_provider_login_opt_in(True) == {"inline_ui_provider_login": True}


def test_non_provider_payload_is_byte_identical() -> None:
    payload = {
        "inline_ui": {
            "version": 1,
            "messages": {
                "row": {
                    "version": 1,
                    "widgets": [
                        _SIBLING,
                        {"offset": 17, "payload": {"type": "future-widget", "value": 1}},
                    ],
                }
            },
        },
        "unrelated": True,
    }
    encoded = json.dumps(payload, separators=(",", ":"))
    for capable in (False, True):
        assert filter_provider_login(payload, capable=capable) is payload
        assert json.dumps(payload, separators=(",", ":")) == encoded


def test_old_filter_nulls_empty_rows_and_preserves_sibling_offsets() -> None:
    payload = _payload()
    original = copy.deepcopy(payload)
    filtered = filter_provider_login(payload, capable=False)
    assert payload == original  # The shared source was not mutated.
    assert _rows(filtered, "provider-only") == [None]
    assert _rows(filtered, "already-null") == [None]
    assert _rows(filtered, "mixed")[0]["widgets"] == [_SIBLING]
    assert _rows(filtered, "sibling")[0]["widgets"][0]["offset"] == 13

    # A capable viewer retains the already validated placements byte-for-byte.
    assert filter_provider_login(payload, capable=True) is payload
    assert payload == original


@pytest.mark.parametrize(
    "kind",
    [
        "event",
        "live",
        "sync",
        "desktop-event",
        "desktop-update",
        "desktop-snapshot",
        "desktop-display-history",
        "desktop-history",
    ],
)
def test_every_carrier_filters_old_and_retains_capable(kind: str) -> None:
    carrier = _carrier(kind)
    original = copy.deepcopy(carrier)
    old = _filter_carrier(kind, carrier, capable=False)
    assert carrier == original
    placements = _placements(old)
    assert {item["payload"]["type"] for item in placements} == {"bar"}
    assert {item["offset"] for item in placements} == {11, 13}
    assert _rows(old, "provider-only")
    assert all(row is None for row in _rows(old, "provider-only"))
    assert all(row["widgets"] == [_SIBLING] for row in _rows(old, "mixed"))

    # Valid provider placements need no copy or offset rewrite for capable viewers.
    assert _filter_carrier(kind, carrier, capable=True) is carrier
    assert carrier == original


@pytest.mark.parametrize("capable", [False, True])
def test_malformed_provider_data_fails_closed_without_losing_valid_siblings(
    capable: bool,
) -> None:
    payload = _payload()
    malformed = {
        "offset": 7,
        "payload": {
            "type": "provider-login",
            "target": {"kind": "mcp_plugin", "id": "notion", "name": "Notion"},
        },
    }
    rows = payload["inline_ui"]["messages"]
    rows["malformed"] = {
        "version": 1,
        "text": "guidance",
        "widgets": [malformed, copy.deepcopy(_SIBLING)],
    }
    rows["malformed-only"] = {"version": 1, "text": "guidance", "widgets": [malformed]}
    rows["bad-container"] = {"version": 1, "widgets": {"payload": malformed["payload"]}}

    filtered = filter_provider_login(payload, capable=capable)
    assert _rows(filtered, "malformed")[0]["widgets"] == [_SIBLING]
    assert _rows(filtered, "malformed-only") == [None]
    assert _rows(filtered, "bad-container") == [None]
    assert _rows(filtered, "sibling")[0]["widgets"][0]["offset"] == 13

    broken = {"inline_ui": {"messages": []}, "unrelated": {"valid": True}}
    assert filter_provider_login(broken, capable=capable) == {"unrelated": {"valid": True}}


def test_projection_and_filtering_make_no_auth_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_auth(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("projection/filtering attempted to open the auth store")

    monkeypatch.setattr(auth_store, "shared_auth_store", forbidden_auth)
    fence = json.dumps(_PROVIDER["payload"])
    projected = project_inline_ui(
        f"```lop-ui\n{fence}\n```",
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_PROVIDER_LOGIN_V1}),
    )
    assert projected["text"] == "Open Settings → Integrations to log in.\n"
    assert "inline_ui" in projected
    assert projected["inline_ui"]["widgets"] == [_PROVIDER | {"offset": 0}]

    for capable in (False, True):
        filter_provider_login(_payload(), capable=capable)
        filter_live_provider_login(_carrier("live"), capable=capable)
        filter_sync_provider_login(_carrier("sync"), capable=capable)
        filter_desktop_provider_login(_carrier("desktop-snapshot"), capable=capable)
        fit_provider_carrier(
            _payload(), capable=capable, fit_base=lambda base: base, fits=lambda _candidate: True
        )


def test_provider_budget_yields_before_base_sibling_and_retraction() -> None:
    providers = [{"offset": offset, "payload": _PROVIDER["payload"]} for offset in range(600)]
    sibling = {**_SIBLING, "offset": 601}
    payload = {
        "prose": "base",
        "inline_ui": {
            "version": 1,
            "messages": {
                "mixed": {
                    "version": 1,
                    "text": "base",
                    "widgets": [*providers, sibling],
                },
                "provider-only": {
                    "version": 1,
                    "text": "guidance",
                    "widgets": [_PROVIDER],
                },
            },
        },
    }
    base = filter_provider_carrier(payload, capable=False)
    base_bytes = len(json.dumps(base))
    for capable in (False, True):
        fitted = fit_provider_carrier(
            payload,
            capable=capable,
            fit_base=lambda candidate: candidate,
            fits=lambda candidate: len(json.dumps(candidate)) <= base_bytes,
        )
        assert fitted == base
        assert fitted["inline_ui"]["messages"]["provider-only"] is None
        assert fitted["inline_ui"]["messages"]["mixed"]["widgets"] == [sibling]

    # When a small amount of room remains, providers may return only under the
    # same invariant: removing them reproduces the fitted base exactly.
    fitted = fit_provider_carrier(
        payload,
        capable=True,
        fit_base=lambda candidate: candidate,
        fits=lambda candidate: len(json.dumps(candidate)) <= base_bytes + 256,
    )
    assert filter_provider_carrier(fitted, capable=False) == base
    assert sibling in fitted["inline_ui"]["messages"]["mixed"]["widgets"]


def test_mobile_projection_and_tui_keep_only_actionable_base() -> None:
    from local_operator.mobile.projection import (
        base_inline_ui_envelope,
        read_live_inline_ui,
    )

    text = "Open Settings → Integrations to log in. Base prose"
    envelope = {
        "version": 1,
        "messages": {
            "mixed": {
                "version": 1,
                "text": text,
                "widgets": [
                    {**_PROVIDER, "offset": 0},
                    {**_SIBLING, "offset": 5},
                ],
            },
            "provider-only": {
                "version": 1,
                "text": text,
                "widgets": [{**_PROVIDER, "offset": 0}],
            },
        },
    }
    base = base_inline_ui_envelope(envelope)
    assert base["messages"]["provider-only"] is None
    assert base["messages"]["mixed"]["widgets"] == [{**_SIBLING, "offset": 5}]
    decoded = read_live_inline_ui(envelope)
    assert decoded["provider-only"] is None
    mixed = decoded["mixed"]
    assert mixed is not None
    assert mixed["widgets"] == [{**_SIBLING, "offset": 5}]
    assert mixed["text"] == text

    visible = terminal_inline_ui(
        "```lop-ui\n" + json.dumps(_PROVIDER["payload"]) + "\n```",
        streaming=False,
    )
    assert "Open Settings → Integrations to log in." in visible
    assert "notion" not in visible


def test_durable_phone_overlay_keeps_its_carrier_shape_and_base_siblings() -> None:
    """The phone's durable overlay is a carrier; filtering it must not drop it.

    Regression: ``durable_inline_ui`` handed its ``{"inline_ui": ...}`` frame to
    the ENVELOPE filter, which nested it a level too deep and returned an empty
    envelope, so no durable overlay (history GET, replay seed) ever reached the
    phone. The projection is base-only, so the provider card is absent, the
    generated guidance is present as prose, and the sibling keeps an offset that
    counts that guidance.
    """
    from types import SimpleNamespace

    from local_operator.mobile.projection import durable_inline_ui

    lead = "Sign in first.\n\n"
    guidance = "Open Settings → Integrations to log in."
    source = (
        f"{lead}```lop-ui\n{json.dumps(_PROVIDER['payload'])}\n```\n"
        f"Then review.\n\n```lop-ui\n{json.dumps(_SIBLING['payload'])}\n```\n"
    )
    rows: list[Any] = [
        SimpleNamespace(kind="assistant", id="row-1", _inline_ui_source=source),
        SimpleNamespace(kind="assistant", id="unmarked", _inline_ui_source=None),
        SimpleNamespace(kind="user", id="user", _inline_ui_source=source),
    ]
    frame = durable_inline_ui(rows)

    assert set(frame) == {"inline_ui"}
    envelope = frame["inline_ui"]
    assert envelope["version"] == 1
    assert set(envelope["messages"]) == {"row-1"}
    overlay = envelope["messages"]["row-1"]
    assert [item["payload"]["type"] for item in overlay["widgets"]] == ["bar"]
    assert "provider-login" not in json.dumps(frame)
    assert overlay["text"].startswith(lead + guidance)
    before_sibling = lead + guidance + "\nThen review.\n\n"
    assert overlay["widgets"][0]["offset"] == len(before_sibling.encode("utf-16-le")) // 2

    # No marked source at all is the empty carrier, not an invented envelope.
    assert durable_inline_ui([]) == {}


def test_attach_spends_the_sidecar_bound_on_base_siblings_before_providers() -> None:
    """At the real 48 KiB bound the optional provider card is first to give way.

    Pads the prose until the sibling-only sidecar sits EXACTLY on the bound, so
    the assertions pin the boundary itself (``<=`` fits, one byte more does not)
    rather than a synthetic predicate.
    """
    from local_operator.session.runtime.inline_ui_egress import (
        _MAX_SIDECAR_BYTES,
        _attach,
    )

    provider = {"offset": 1, "payload": _PROVIDER["payload"]}
    sibling = {"offset": 3, "payload": _SIBLING["payload"]}
    # The provider must be the larger placement, or "it cannot fit where the
    # sibling just did" would not be the property under test.
    assert len(json.dumps(provider)) > len(json.dumps(sibling))

    def attach(pad: int, *, provider_login: bool) -> dict[str, Any]:
        projection: Any = {
            "text": "a" * (6 + pad),
            "inline_ui": {"version": 1, "widgets": [provider, sibling]},
        }
        data: dict[str, Any] = {}
        _attach(data, "row", projection, include_text=True, provider_login=provider_login)
        return data

    def sidecar_bytes(data: dict[str, Any]) -> int:
        return len(json.dumps(data["inline_ui"], separators=(",", ":")))

    def widgets(data: dict[str, Any]) -> list[Any]:
        return data["inline_ui"]["messages"]["row"]["widgets"]

    pad = _MAX_SIDECAR_BYTES - sidecar_bytes(attach(0, provider_login=False))
    assert pad > 0
    at_bound = attach(pad, provider_login=False)
    assert sidecar_bytes(at_bound) == _MAX_SIDECAR_BYTES
    assert widgets(at_bound) == [sibling]

    # A capable viewer gets the byte-identical base result: the card yields,
    # the sibling and its offset do not move.
    assert attach(pad, provider_login=True) == at_bound

    # One byte over the bound drops the sibling for EVERY viewer, and the larger
    # provider card cannot slip into the room that frees up.
    assert attach(pad + 1, provider_login=False) == {}
    assert attach(pad + 1, provider_login=True) == {}

    # With room to spare the card returns in offset order beside the sibling;
    # an old viewer's projection of the same row is still sibling-only.
    roomy = attach(pad - 400, provider_login=True)
    assert widgets(roomy) == [provider, sibling]
    assert widgets(attach(pad - 400, provider_login=False)) == [sibling]
    assert widgets(filter_provider_carrier(roomy, capable=False)) == [sibling]


def test_restoring_cards_does_not_depend_on_object_identity() -> None:
    """Shared widget or event objects must not cost a capable viewer its cards.

    ``copy.deepcopy`` (the base/original partition) and cached rows preserve
    aliasing. Restoration once tracked its attempts by ``id(widget)``, so a card
    object shared by two rows (or one event shared by two carriers) counted as a
    single attempt and every placement after the first silently vanished.
    """

    def row(*widgets: dict[str, Any]) -> dict[str, Any]:
        return {"version": 1, "text": "guidance", "widgets": list(widgets)}

    def restored(frame: dict[str, Any]) -> dict[str, Any]:
        return fit_provider_carrier(
            frame, capable=True, fit_base=lambda base: base, fits=lambda _candidate: True
        )

    def cards(value: Any) -> int:
        return json.dumps(value).count('"provider-login"')

    shared = copy.deepcopy(_PROVIDER)
    sibling = copy.deepcopy(_SIBLING)

    # One card object placed in two rows of the same envelope.
    aliased_rows = {
        "op": "event",
        "data": {
            "inline_ui": {
                "version": 1,
                "messages": {"mixed": row(shared, sibling), "provider-only": row(shared)},
            }
        },
    }
    assert cards(aliased_rows) == 2
    out = restored(aliased_rows)
    assert out == aliased_rows
    # Base content stays exactly what a base viewer is owed.
    assert filter_provider_carrier(out, capable=False)["data"]["inline_ui"]["messages"] == {
        "mixed": row(sibling),
        "provider-only": None,
    }

    # One event object reachable through two carriers of one sync frame.
    event = {"type": "message_update", "inline_ui": {"version": 1, "messages": {"a": row(shared)}}}
    aliased_carriers = {"snapshot": {"live_events": [event]}, "live_events": [event]}
    assert cards(aliased_carriers) == 2
    out = restored(aliased_carriers)
    assert out == aliased_carriers
    assert cards(out["snapshot"]) == cards(out["live_events"]) == 1


def test_restore_provider_handles_absent_and_none_without_resurrecting_mixed() -> None:
    """Provider-only rows restore from absent/None inline_ui; dropped mixed rows never resurrect."""
    from local_operator.session.runtime.inline_ui_egress import restore_provider_carrier

    provider_only_original: dict[str, Any] = {
        "messages": [{"id": "p1", "role": "assistant"}],
        "inline_ui": {
            "version": 1,
            "messages": {
                "p1": {"version": 1, "text": "guidance", "widgets": [copy.deepcopy(_PROVIDER)]}
            },
        },
    }
    for base_variant in (
        {"messages": [{"id": "p1", "role": "assistant"}]},
        {"messages": [{"id": "p1", "role": "assistant"}], "inline_ui": None},
    ):
        restored = restore_provider_carrier(
            base_variant,
            provider_only_original,
            capable=True,
            fits=lambda _candidate: True,
        )
        assert restored["inline_ui"]["messages"]["p1"]["widgets"] == [_PROVIDER]

        over_budget = restore_provider_carrier(
            base_variant,
            provider_only_original,
            capable=True,
            fits=lambda _candidate: False,
        )
        assert over_budget == base_variant

    mixed_original: dict[str, Any] = {
        "messages": [{"id": "m1", "role": "assistant"}],
        "inline_ui": {
            "version": 1,
            "messages": {
                "m1": {
                    "version": 1,
                    "text": "guidance",
                    "widgets": [copy.deepcopy(_PROVIDER), copy.deepcopy(_SIBLING)],
                }
            },
        },
    }
    for retracted_base in (
        {"messages": [{"id": "m1", "role": "assistant"}]},
        {"messages": [{"id": "m1", "role": "assistant"}], "inline_ui": None},
        {
            "messages": [{"id": "m1", "role": "assistant"}],
            "inline_ui": {"version": 1, "messages": {"m1": None}},
        },
    ):
        unchanged = restore_provider_carrier(
            retracted_base,
            mixed_original,
            capable=True,
            fits=lambda _candidate: True,
        )
        assert unchanged == retracted_base


def test_attach_and_restore_avoid_quadratic_serialization_dos() -> None:
    """Large provider counts must stay linear/logarithmic in wall time (well under 500 ms)."""
    import time

    from local_operator.session.runtime.inline_ui_egress import (
        _MAX_SIDECAR_BYTES,
        _attach,
        restore_provider_carrier,
    )

    provider_fences = [{"offset": index, "payload": _PROVIDER["payload"]} for index in range(3_200)]
    sibling = {**_SIBLING, "offset": 3_201}
    projection: Any = {
        "text": "guidance",
        "inline_ui": {"version": 1, "widgets": [*provider_fences, sibling]},
    }
    data: dict[str, Any] = {}
    t0 = time.perf_counter()
    assert _attach(data, "row", projection, include_text=True, provider_login=True) is True
    attach_ms = (time.perf_counter() - t0) * 1000.0
    assert attach_ms < 500.0, f"_attach took {attach_ms:.1f} ms for 3,200 provider fences"
    encoded = json.dumps(data["inline_ui"], separators=(",", ":"))
    assert len(encoded) <= _MAX_SIDECAR_BYTES
    widgets = data["inline_ui"]["messages"]["row"]["widgets"]
    assert sibling in widgets
    assert len(widgets) > 1

    # Restore 3,600 provider cards across a page-shaped carrier under a tight budget.
    cards_per_row = 360
    original_messages: dict[str, Any] = {
        f"row-{row_idx}": {
            "version": 1,
            "text": "guidance " * 20,
            "widgets": [
                {"offset": offset, "payload": _PROVIDER["payload"]}
                for offset in range(cards_per_row)
            ]
            + [{**_SIBLING, "offset": cards_per_row + 1}],
        }
        for row_idx in range(10)
    }
    original_page = {
        "messages": [{"id": f"row-{row_idx}", "role": "assistant"} for row_idx in range(10)],
        "inline_ui": {"version": 1, "messages": original_messages},
    }
    base_page = filter_provider_carrier(original_page, capable=False)
    base_bytes = len(json.dumps(base_page, separators=(",", ":")))
    t1 = time.perf_counter()
    restored = restore_provider_carrier(
        base_page,
        original_page,
        capable=True,
        fits=lambda candidate: len(json.dumps(candidate, separators=(",", ":")))
        <= base_bytes + 1024,
    )
    restore_ms = (time.perf_counter() - t1) * 1000.0
    assert restore_ms < 500.0, f"restore_provider_carrier took {restore_ms:.1f} ms for 3,600 cards"
    assert len(json.dumps(restored, separators=(",", ":"))) <= base_bytes + 1024
    assert filter_provider_carrier(restored, capable=False) == base_page
    restored_cards = json.dumps(restored).count('"provider-login"')
    assert 0 < restored_cards < 3_600
    print(f"DoS bounds: _attach(3200)={attach_ms:.1f}ms restore(3600)={restore_ms:.1f}ms")
