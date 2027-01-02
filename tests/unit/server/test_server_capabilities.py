"""What ``GET /v1/capabilities`` promises, and the one key that is conditional.

The app gates surfaces on this payload, so a key that is advertised but not
honoured — or honoured but not advertised — is a user-visible defect rather than
a documentation slip. ``references`` is the second kind's opposite number: the
renderer shipped the ``@`` picker, the inline chips and the composer tip behind
``features.references``, so the key's ABSENCE is what kept the whole feature dark
until this route published it.

The tests below hold the two facts a future edit can break in one line each: the
key is advertised on a default process, and it is *withheld* by the process that
would not honour it. The second is the one worth spelling out, because
"simplify" here means replacing a conditional with a literal, and that edit looks
harmless in review and is a lie at runtime.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.references import AT_REFERENCES_ENV, at_references_enabled


@pytest.mark.parametrize(
    ("base_viewer", "provider_viewer", "owner_base", "owner_provider", "expected"),
    [
        (1, 1, True, False, False),
        (1, 1, False, True, False),
        (1, 1, True, True, True),
        (0, 1, True, True, False),
        (1, 0, True, True, False),
    ],
)
def test_provider_read_requires_base_viewer_and_authenticated_owner(
    base_viewer: int,
    provider_viewer: int,
    owner_base: bool,
    owner_provider: bool,
    expected: bool,
) -> None:
    from local_operator.server.routes.desktop_sessions import (
        _provider_login_read_capable,
    )

    bridge = SimpleNamespace(inline_ui_provider_login_capable=owner_base and owner_provider)
    assert _provider_login_read_capable(base_viewer, provider_viewer, bridge) is expected


def _features(payload: dict[str, Any]) -> dict[str, Any]:
    return payload["result"]["features"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["plugins", "gcloud_chat_setup", "inline_ui_provider_login"])
async def test_plugin_features_are_single_source_and_desktop_only(test_app_client, key) -> None:
    from local_operator.mobile.daemon import _feature_flags as relay_feature_flags
    from local_operator.server.features import (
        DESKTOP_ONLY_FEATURES,
        static_feature_flags,
    )

    response = await test_app_client.get("/v1/capabilities")
    assert response.status_code == 200
    assert _features(response.json())[key] == static_feature_flags()[key] == 1
    assert key in DESKTOP_ONLY_FEATURES
    assert key not in relay_feature_flags()


@pytest.mark.asyncio
async def test_setup_revision_is_only_for_authenticated_desktop(tmp_path, monkeypatch):
    import httpx
    from fastapi import FastAPI

    from local_operator.hub_org import eligibility, enrol
    from local_operator.server.routes import capabilities
    from local_operator.team_bridge import client as bridge

    token = "synthetic-desktop-capabilities-test"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", "https://desktop.example")
    monkeypatch.setattr(
        bridge,
        "get_status_discipline",
        lambda _: SimpleNamespace(cached_conversation_features=lambda: {}),
    )
    reads = []
    selected = object()

    def revision(root):
        assert eligibility._desktop_store.get() is selected
        reads.append(root)
        return "opaque-test-revision"

    monkeypatch.setattr(enrol, "team_setup_revision", revision)
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_auth = SimpleNamespace(store=selected)
    app.include_router(capabilities.router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        for headers in (
            {},
            {"Authorization": "malformed"},
            {"Authorization": "Bearer other"},
            {"Authorization": f"Bearer {token}", "Origin": "https://untrusted.example"},
        ):
            public = await client.get("/v1/capabilities", headers=headers)
            assert (
                public.status_code == 200 and "team_setup_revision" not in public.json()["result"]
            )
        assert reads == []
        private = await client.get("/v1/capabilities", headers={"Authorization": f"Bearer {token}"})
        assert private.json()["result"]["team_setup_revision"] == "opaque-test-revision"
        assert reads == [tmp_path]


@pytest.mark.asyncio
async def test_a_default_process_advertises_references(test_app_client, monkeypatch):
    """The writer the renderer waits for, present with no configuration.

    Asserted as ``>= 1`` rather than ``== 1`` because that is the comparison the
    client makes (``desktopFeatureState`` reads
    ``(features[feature] ?? 0) >= minimumVersion``): a bump for a future shape
    must keep this test green, and an accidental ``0`` — which a client reads as
    absent — must not.
    """
    monkeypatch.delenv(AT_REFERENCES_ENV, raising=False)
    response = await test_app_client.get("/v1/capabilities")
    assert response.status_code == 200
    features = _features(response.json())
    assert at_references_enabled() is True
    assert features.get("references", 0) >= 1


@pytest.mark.asyncio
async def test_the_kill_switch_withholds_the_key_rather_than_advertising_it(
    test_app_client, monkeypatch
):
    """A process told not to expand must not offer a picker that paints chips.

    ``LOCAL_OPERATOR_AT_REFERENCES`` is read PER CALL precisely so the override
    can be set after the module is imported, and it disables the expansion at
    :meth:`Session.prompt` — the single site every ordinary PROMPT reaches (a
    ``steer`` bypasses it and expands nothing either way, so the switch is not
    what decides that path). A capabilities payload that ignored it would tell
    the app the machine expands mentions, and the user would then be shown a
    reference the model never receives: the message reaches it as the literal
    ``@path`` it was typed as.

    EVERY falsey spelling is exercised, and the list is the predicate's own:
    ``0``, ``false`` and ``no``, compared after ``strip()`` and case-sensitively.
    The first two were the whole of this loop until review, which then showed
    where the gap bites: an inline restatement of the rule that narrowed the
    vocabulary to ``("0", "false")`` agreed with the switch on every case here
    and disagreed on ``"no"`` — so it passed this test and failed the one below.
    The spelling list belongs where the coverage is claimed.
    """
    for spelling in ("0", "false", "no"):
        monkeypatch.setenv(AT_REFERENCES_ENV, spelling)
        assert at_references_enabled() is False
        features = _features((await test_app_client.get("/v1/capabilities")).json())
        assert "references" not in features, spelling


@pytest.mark.asyncio
async def test_the_advertisement_is_read_from_the_switch_and_not_restated(
    test_app_client, monkeypatch
):
    """The payload follows the switch's VALUE, whatever a copy of it would say.

    The failure this guards is not "the wrong value" — it is a SECOND copy of
    the rule that has DRIFTED from it. A route that re-read ``os.environ``
    itself, or that decided membership from a module constant, agrees with the
    expansion today and diverges the first time either the vocabulary or the
    default changes. So the switch is flipped under the payload and the payload
    is required to follow it in the same process.

    WHAT THIS DOES NOT PROVE, because the docstring here claimed it until review
    ran the experiment: it is not a proof of single-reader-ness. A FAITHFUL
    inline copy of the predicate — same variable, same vocabulary, same default
    — passes all three tests in this file; review wrote one into the route and
    got ``3 passed``. What actually fails a restatement is a drifted one, and
    only where the drift is visible in one of the spellings exercised here or
    above (narrowing the vocabulary to ``("0", "false")`` is caught by ``"no"``,
    which is why this loop and the one above both carry it). The code imports
    the predicate; this test holds it to the predicate's behaviour, and the
    comment above the key is where the single-reader rule is stated.
    """
    seen: list[bool] = []
    for spelling in (None, "yes", "no", "1"):
        if spelling is None:
            monkeypatch.delenv(AT_REFERENCES_ENV, raising=False)
        else:
            monkeypatch.setenv(AT_REFERENCES_ENV, spelling)
        enabled = at_references_enabled()
        features = _features((await test_app_client.get("/v1/capabilities")).json())
        assert ("references" in features) is enabled, spelling
        seen.append(enabled)
    # The loop must actually have moved the switch, or it proves nothing.
    assert seen == [True, True, False, True]


@pytest.mark.asyncio
async def test_the_stt_key_is_advertised_unconditionally(test_app_client):
    """The speech surface is a build fact, not a configuration.

    The key gates the ``/v1/stt/*`` routes and the recording door on the
    messages body (`Prompt.audio`); unlike ``references`` there is no switch
    that may withhold it, so it must be present on a default process. Asserted
    as ``>= 1`` because that is the comparison the client makes — a future bump
    must keep this green, and an accidental ``0`` (which a client reads as
    absent) must not.
    """
    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    features = _features(response.json())
    assert features.get("stt", 0) >= 1
    assert features.get("stt_receipts", 0) >= 1


@pytest.mark.asyncio
async def test_the_skill_catalogue_key_is_advertised_unconditionally(test_app_client):
    """The sessionless skill read is a build fact, like ``stt`` and ``catalogues``.

    The key gates the composer's sessionless skill query (``GET
    /v1/desktop/skills`` with ``cwd``): a renderer that does not see it must NOT
    fire that query — an older backend REQUIRES ``session_id`` there, so the
    call would be a 422 the client cannot classify — and instead show the
    update-backend state. There is no switch that may withhold it, and an
    accidental ``0`` (which a client reads as absent) would leave every
    composer dark, so it must be present on a default process.
    """
    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    features = _features(response.json())
    assert features.get("skill_catalogue", 0) >= 1


@pytest.mark.asyncio
async def test_the_provider_catalogue_and_mcp_verb_keys_are_advertised(test_app_client):
    """The two keys the composer's provider and MCP argument lists gate on.

    ``provider_catalogue`` is the new key that licenses the provider inline
    lists (`/login` and `/logout` arguments) and the census row fields;
    ``mcp_catalog`` is BUMPED to 2 by the document's new ``verbs`` field, which
    is what the MCP argument list reads. Both are asserted as ``>=`` because
    that is the comparison the client makes (``desktopFeatureEnabled``): a bump
    for a future shape must keep this green, while an accidental absence —
    which a client reads as "draw no list" — must not.
    """
    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    features = _features(response.json())
    assert features.get("provider_catalogue", 0) >= 1
    assert features.get("mcp_catalog", 0) >= 2


@pytest.mark.asyncio
async def test_the_queued_aside_adopt_key_is_advertised_unconditionally(test_app_client):
    """The desktop gates its mid-turn "Add to conversation" on this key (D4/D5).

    Absent, the renderer keeps today's disabled control, which is right for an
    older backend that answers a mid-turn adopt with a 503; present, it enables
    the control and reads ``status: "queued"``. No switch withholds it.
    """
    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    assert _features(response.json()).get("aside_adopt_queue", 0) >= 1


@pytest.mark.asyncio
async def test_the_skill_write_key_is_its_own_and_the_read_key_is_unchanged(test_app_client):
    """Create/edit/remove advertise ``skill_write``; ``skill_library`` stays the READ side.

    v0.90.17 already shipped ``skill_library: 1`` for rows and details, and those
    cores answer the write routes with 405/404. A renderer that offered editing on
    ``skill_library >= 1`` would draw controls that fail on every released core,
    so the writes have a key of their own and the read key must not move.
    """
    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    features = _features(response.json())
    assert features.get("skill_write") == 1
    assert features.get("skill_library") == 1


@pytest.mark.asyncio
async def test_the_receipt_surface_key_gates_the_open_receipt_label(test_app_client) -> None:
    """``features.receipt_surface`` is how the renderer knows the label is safe.

    The open-receipt route keeps ``extra="forbid"``, so a body carrying
    ``surface`` against a backend that predates the field is a 422 that drops
    the whole receipt. The renderer therefore adds the label only when this
    key is present, and sends today's exact body when it is absent: the
    advertisement is the whole gate, so it must ride ``GET /v1/capabilities``.
    Asserted as ``>= 1`` because that is the comparison the client makes.
    """
    from local_operator.server.features import static_feature_flags

    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    features = _features(response.json())
    assert features.get("receipt_surface", 0) >= 1
    assert features["receipt_surface"] == static_feature_flags()["receipt_surface"] >= 1


@pytest.mark.asyncio
async def test_the_receipt_kind_key_gates_pick_and_answer_receipts(test_app_client) -> None:
    """``features.receipt_kind`` is how the renderer knows the new fields are safe.

    The receipt route keeps ``extra="forbid"``, so a pick/answer body carrying
    ``kind``/``join_id``/``ack_ms``/``confirmed_ms`` against a backend that
    predates them is a 422 that drops the whole receipt. The renderer therefore
    sends no pick/answer receipt at all unless this key rides the capabilities
    answer. Asserted as ``>= 1`` because that is the comparison the client makes.
    """
    from local_operator.server.features import static_feature_flags

    response = await test_app_client.get("/v1/capabilities")

    assert response.status_code == 200
    features = _features(response.json())
    assert features.get("receipt_kind", 0) >= 1
    assert features["receipt_kind"] == static_feature_flags()["receipt_kind"] >= 1


@pytest.mark.asyncio
async def test_the_update_capability_is_advertised_desktop_only(test_app_client) -> None:
    """The desktop app gates the managed update flow on ``features.update >= 1``."""
    from local_operator.mobile.daemon import _feature_flags as relay_feature_flags
    from local_operator.server.features import (
        DESKTOP_ONLY_FEATURES,
        static_feature_flags,
    )

    response = await test_app_client.get("/v1/capabilities")
    assert response.status_code == 200
    assert _features(response.json())["update"] == static_feature_flags()["update"] >= 1
    assert "update" in DESKTOP_ONLY_FEATURES
    assert "update" not in relay_feature_flags()


def test_references_flag_and_batch_ready_reexports_and_disjoint_flags() -> None:
    """Leaf extractions preserve exact object identity and static/live key disjointness."""
    from local_operator import references, references_flag
    from local_operator.server.features import live_feature_flags, static_feature_flags
    from local_operator.team_bridge import batch_ready, hold_release

    assert references.AT_REFERENCES_ENV is references_flag.AT_REFERENCES_ENV
    assert references.at_references_enabled is references_flag.at_references_enabled
    assert hold_release.batch_writer_ready is batch_ready.batch_writer_ready
    assert hold_release._READER_MIN_VERSION is batch_ready._READER_MIN_VERSION
    assert hold_release._BATCH_VERSION_RE is batch_ready._BATCH_VERSION_RE
    assert static_feature_flags().keys().isdisjoint(live_feature_flags().keys())


def test_batch_writer_ready_skips_ps_for_modern_version_and_memoizes_live_legacy(
    tmp_path, monkeypatch
) -> None:
    """Modern records skip ``_receiver_alive``; live legacy records memoize safely."""
    import json
    import os

    from local_operator.team_bridge import batch_ready
    from local_operator.team_bridge.connector import reap, runtime_record

    with batch_ready._ALIVE_MEMO_LOCK:
        batch_ready._ALIVE_MEMO.clear()

    rec_path = runtime_record.record_path(tmp_path)
    rec_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Modern receiver version (>= 0.118.26) returns True without touching _receiver_alive.
    rec_path.write_text(
        json.dumps({"pid": os.getpid(), "version": "0.135.16", "singleton": "held"}),
        encoding="utf-8",
    )
    called_alive = 0

    def forbid_alive(pid: int, root: Any) -> bool:
        nonlocal called_alive
        called_alive += 1
        raise AssertionError("_receiver_alive must not run when recorded version >= 0.118.26")

    monkeypatch.setattr(runtime_record, "_receiver_alive", forbid_alive)
    assert batch_ready.batch_writer_ready(tmp_path) is True
    assert called_alive == 0

    # 2. Live legacy receiver (< 0.118.26) on POSIX memoizes proven-live verdict within TTL
    #    after os.kill(pid, 0), and evicts immediately if PID dies.
    monkeypatch.undo()
    if os.name == "posix":
        with batch_ready._ALIVE_MEMO_LOCK:
            batch_ready._ALIVE_MEMO.clear()
        rec_path.write_text(
            json.dumps({"pid": os.getpid(), "version": "0.118.0", "singleton": "held"}),
            encoding="utf-8",
        )
        ps_reads = 0

        def fake_read_process(pid: int) -> Any:
            nonlocal ps_reads
            ps_reads += 1
            return SimpleNamespace(
                pid=pid,
                argv=f"python -m local_operator.team_bridge.connector --config-dir {tmp_path}",
            )

        monkeypatch.setattr(reap, "_is_posix", lambda: True)
        monkeypatch.setattr(reap, "_read_process", fake_read_process)
        monkeypatch.setattr(reap, "_is_connector", lambda argv: True)

        assert batch_ready.batch_writer_ready(tmp_path) is False
        assert ps_reads == 1
        # Second call within TTL hits _ALIVE_MEMO after os.kill(pid, 0) -> 0 extra ps calls.
        assert batch_ready.batch_writer_ready(tmp_path) is False
        assert ps_reads == 1

        # If PID dies, os.kill(pid, 0) rejects the cached entry immediately -> True!
        monkeypatch.setattr(batch_ready, "_pid_exists_posix", lambda pid: False)
        assert batch_ready.batch_writer_ready(tmp_path) is True
        assert ps_reads == 1
        with batch_ready._ALIVE_MEMO_LOCK:
            assert batch_ready._ALIVE_MEMO == {}
