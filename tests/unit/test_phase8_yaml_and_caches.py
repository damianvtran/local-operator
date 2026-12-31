"""Phase 8 regression tests: shared CSafeLoader helper and stat-validated caches.

Covers:
1. ``local_operator.yaml_io`` (``SAFE_LOADER`` / ``yaml_safe_load``) parity with
   ``yaml.safe_load``, safety boundary, and monkeypatch compatibility.
2. ``settings_io.require_readable_config_path`` stat-keyed caching, invalidation
   on edits / forged-mtime in-place rewrites / deletions, and error non-caching.
3. ``TeamRegistry`` ``CSafeLoader`` usage, stat-cache hits, mutation isolation,
   and immediate invalidation on edit/add/delete.
4. ``model.catalogue`` & ``model.discovery`` & ``model.configure`` stat-keyed
   payload/row/relayed-effort caches, mutation isolation, invalidation, and
   elimination of redundant Leg 3 aggregator re-reads.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from local_operator import (
    agent_avatar,
    agents,
    config,
    config_watch,
    settings_io,
    teams,
)
from local_operator.model import catalogue, configure, discovery
from local_operator.skills import discovery as skills_discovery
from local_operator.teams import TeamEditFields, TeamRegistry
from local_operator.yaml_io import SAFE_LOADER, yaml_safe_load

# ---------------------------------------------------------------------------
# 1. Shared LibYAML CSafeLoader helper (local_operator/yaml_io.py)
# ---------------------------------------------------------------------------


def test_yaml_safe_load_uses_csafe_loader_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    assert SAFE_LOADER is expected_loader

    seen_loaders: list[Any] = []
    real_load = yaml.load

    def spy_load(stream: Any, Loader: Any = None) -> Any:
        seen_loaders.append(Loader)
        return real_load(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "load", spy_load)
    parsed = yaml_safe_load("alpha: 1\nbeta:\n  - true\n  - null\n")
    assert parsed == {"alpha": 1, "beta": [True, None]}
    assert seen_loaders == [SAFE_LOADER]


@pytest.mark.parametrize(
    "sample",
    [
        "",
        "   \n# comment only\n",
        "key: value\nnested:\n  count: 42\n  ratio: 3.14\n  flag: false\n  empty: null\n",
        "unicode: café 🚀 日本語\nlist:\n  - one\n  - two\n",
        b"bytes_key: [1, 2, 3]\n",
    ],
)
def test_yaml_safe_load_matches_pyyaml_safe_load(sample: str | bytes) -> None:
    assert yaml_safe_load(sample) == yaml.safe_load(sample)


def test_yaml_safe_load_accepts_text_and_binary_streams() -> None:
    assert yaml_safe_load(io.StringIO("a: 1\nb: two\n")) == {"a": 1, "b": "two"}
    assert yaml_safe_load(io.BytesIO(b"a: 1\nb: two\n")) == {"a": 1, "b": "two"}


def test_yaml_safe_load_raises_yaml_error_and_blocks_unsafe_tags() -> None:
    with pytest.raises(yaml.YAMLError):
        yaml_safe_load("broken: [1, 2\n")
    with pytest.raises(yaml.YAMLError):
        yaml_safe_load("!!python/object/apply:os.system ['echo unsafe']\n")


def test_yaml_safe_load_respects_monkeypatched_yaml_safe_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    real = yaml.safe_load

    def counting(stream: Any) -> Any:
        calls.append(stream)
        return real(stream)

    monkeypatch.setattr(yaml, "safe_load", counting)
    assert yaml_safe_load("k: v\n") == {"k": "v"}
    assert len(calls) == 1


def test_hot_modules_use_safe_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen_loaders: list[Any] = []
    real_load = yaml.load

    def spy_load(stream: Any, Loader: Any = None) -> Any:
        seen_loaders.append(Loader)
        return real_load(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "load", spy_load)
    monkeypatch.setattr(config, "_PARSED", {}, raising=False)
    settings_io._READABLE_CONFIG_CACHE.clear()

    cfg_file = tmp_path / "config.yml"
    cfg_file.write_text("values:\n  hosting: openai\n", encoding="utf-8")

    # config.py, settings_io.py, config_watch.py, skills/discovery.py, agent_avatar.py
    assert config.ConfigManager(tmp_path).get_config_value("hosting") == "openai"
    settings_io.require_readable_config_path(cfg_file)
    watcher = config_watch.ConfigWatcher(tmp_path)
    parsed = watcher._parse()
    assert parsed is not None and parsed["hosting"] == "openai"
    assert skills_discovery.parse_frontmatter("---\nname: demo\ndescription: hi\n---\nbody") == {
        "name": "demo",
        "description": "hi",
    }
    assert agent_avatar._safe_load_yaml("name: bob\n") == {"name": "bob"}
    assert len(seen_loaders) >= 5
    assert all(loader is SAFE_LOADER for loader in seen_loaders)


# ---------------------------------------------------------------------------
# 2. settings_io.require_readable_config_path stat-keyed cache
# ---------------------------------------------------------------------------


def test_require_readable_config_path_caches_and_invalidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_io._READABLE_CONFIG_CACHE.clear()
    cfg = tmp_path / "config.yml"
    cfg.write_text("values:\n  hosting: openai\n", encoding="utf-8")

    parses = 0
    real_load = yaml.load

    def counting_load(stream: Any, Loader: Any = None) -> Any:
        nonlocal parses
        parses += 1
        return real_load(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "load", counting_load)

    # First call parses once; repeated calls hit stat cache (0 parses).
    settings_io.require_readable_config_path(cfg)
    assert parses == 1
    for _ in range(5):
        settings_io.require_readable_config_path(cfg)
    assert parses == 1

    # Atomic replace with new valid config -> re-parses once.
    tmp = tmp_path / "config.yml.tmp"
    tmp.write_text("values:\n  hosting: anthropic\n", encoding="utf-8")
    os.replace(tmp, cfg)
    settings_io.require_readable_config_path(cfg)
    assert parses == 2
    settings_io.require_readable_config_path(cfg)
    assert parses == 2

    # In-place same-size overwrite to invalid YAML with forged mtime_ns ->
    # ctime_ns still moves, so cache invalidates and raises ConfigUnreadableError.
    before = os.stat(cfg)
    bad = "[broken" + " " * (before.st_size - len("[broken"))
    with open(cfg, "r+", encoding="utf-8") as handle:
        handle.write(bad)
    os.utime(cfg, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert os.stat(cfg).st_mtime_ns == before.st_mtime_ns
    assert os.stat(cfg).st_size == before.st_size

    with pytest.raises(settings_io.ConfigUnreadableError):
        settings_io.require_readable_config_path(cfg)
    assert parses == 3

    # Corrupt file is NOT cached: second check still raises, and repair works immediately.
    with pytest.raises(settings_io.ConfigUnreadableError):
        settings_io.require_readable_config_path(cfg)
    assert parses == 4

    cfg.write_text("values:\n  hosting: google\n", encoding="utf-8")
    settings_io.require_readable_config_path(cfg)
    assert parses == 5
    settings_io.require_readable_config_path(cfg)
    assert parses == 5

    # Deleting file evicts cache and returns None; recreating invalid file raises.
    cfg.unlink()
    settings_io.require_readable_config_path(cfg)
    cfg.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(settings_io.ConfigUnreadableError):
        settings_io.require_readable_config_path(cfg)

    # Non-UTF-8 bytes raise ConfigUnreadableError without poisoning cache.
    cfg.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(settings_io.ConfigUnreadableError):
        settings_io.require_readable_config_path(cfg)


def test_require_readable_config_path_thread_safe(tmp_path: Path) -> None:
    settings_io._READABLE_CONFIG_CACHE.clear()
    cfg = tmp_path / "config.yml"
    cfg.write_text("values:\n  hosting: openai\n", encoding="utf-8")

    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(25):
                settings_io.require_readable_config_path(cfg)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ---------------------------------------------------------------------------
# 3. TeamRegistry CSafeLoader & stat-cache behavior
# ---------------------------------------------------------------------------


def test_team_registry_csafe_cache_hit_invalidation_and_mutation_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    teams._TEAM_YAML_CACHE.clear()
    reg = TeamRegistry(tmp_path)
    created = [
        reg.create_team(
            TeamEditFields(name=f"alpha-{i}", description=f"Team {i}", manager="manager")
        )
        for i in range(3)
    ]
    teams._TEAM_YAML_CACHE.clear()

    loaders: list[Any] = []
    real_load = yaml.load

    def spy_load(stream: Any, Loader: Any = None) -> Any:
        loaders.append(Loader)
        return real_load(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "load", spy_load)

    # Cold load parses each team.yml once with SAFE_LOADER.
    first = TeamRegistry(tmp_path)
    assert len(loaders) == 3
    assert all(loader is SAFE_LOADER for loader in loaders)

    # Mutating returned Team never poisons the cache.
    mutated = first._teams[created[0].id]
    mutated.description = "POISONED"
    mutated.instructions = "HYDRATED"
    mutated.aliases.append("poison-alias")

    # Warm load: 0 YAML parses and untouched copies.
    second = TeamRegistry(tmp_path)
    assert len(loaders) == 3
    clean = second._teams[created[0].id]
    assert clean.description == "Team 0"
    assert clean.instructions == ""
    assert "poison-alias" not in clean.aliases

    # External edit to 1 team.yml re-parses ONLY that 1 file.
    target = tmp_path / "teams" / created[1].id / "team.yml"
    raw = real_load(target.read_text(encoding="utf-8"), Loader=SAFE_LOADER)
    raw["description"] = "Updated externally"
    target.write_text(yaml.safe_dump(raw), encoding="utf-8")

    third = TeamRegistry(tmp_path)
    assert len(loaders) == 4
    updated = third._teams[created[1].id]
    assert updated.description == "Updated externally"

    # Deleting a team directory removes it immediately on next load.
    shutil.rmtree(tmp_path / "teams" / created[2].id)
    fourth = TeamRegistry(tmp_path)
    assert created[2].id not in fourth._teams
    assert len(loaders) == 4


def test_agent_registry_uses_csafe_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agents._AGENT_YAML_CACHE.clear()
    reg = agents.AgentRegistry(tmp_path)
    reg.create_agent(agents.AgentEditFields.model_validate({"name": "scout", "description": "s"}))
    agents._AGENT_YAML_CACHE.clear()

    loaders: list[Any] = []
    real_load = yaml.load

    def spy_load(stream: Any, Loader: Any = None) -> Any:
        loaders.append(Loader)
        return real_load(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "load", spy_load)
    _ = agents.AgentRegistry(tmp_path)
    assert len(loaders) == 1
    assert loaders[0] is SAFE_LOADER


# ---------------------------------------------------------------------------
# 4. Model-catalogue, discovery, and configure stat-keyed caches
# ---------------------------------------------------------------------------


def _write_listing(
    cache_dir: Path,
    key: str,
    models: list[dict[str, Any]],
    *,
    capture: int,
    age_s: float = 30.0,
) -> Path:
    path = cache_dir / f"{key}.json"
    doc = {
        "fetched_at": time.time() - age_s,
        "payload": {"capture": capture, "models": models},
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(tmp, path)
    return path


def test_catalogue_read_listing_stat_cache_isolation_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalogue.clear_listing_cache()
    path = _write_listing(
        tmp_path,
        "openrouter.listing",
        [{"id": "anthropic/claude-opus-4.5", "context_window": 200000, "input_price": 5.0}],
        capture=discovery.listing_capture_version("openrouter"),
    )

    json_loads_calls = 0
    real_loads = json.loads

    def counting_loads(text: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal json_loads_calls
        json_loads_calls += 1
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(catalogue.json, "loads", counting_loads)

    first = catalogue.read_listing(
        "openrouter.listing", lambda: pytest.fail("no fetch"), cache_dir=tmp_path
    )
    assert first.payload is not None
    assert json_loads_calls == 1

    # Caller mutating the returned payload MUST NOT corrupt the cache.
    first.payload["models"].clear()
    first.payload["poisoned"] = True

    second = catalogue.read_listing(
        "openrouter.listing", lambda: pytest.fail("no fetch"), cache_dir=tmp_path
    )
    assert json_loads_calls == 1  # stat-cache hit
    assert second.payload is not None
    assert "poisoned" not in second.payload
    assert len(second.payload["models"]) == 1

    # Updating the listing file immediately invalidates and re-parses.
    _write_listing(
        tmp_path,
        "openrouter.listing",
        [
            {"id": "anthropic/claude-opus-4.5", "context_window": 200000, "input_price": 5.0},
            {"id": "openai/gpt-5", "context_window": 400000, "input_price": 2.0},
        ],
        capture=discovery.listing_capture_version("openrouter"),
    )
    third = catalogue.read_listing(
        "openrouter.listing", lambda: pytest.fail("no fetch"), cache_dir=tmp_path
    )
    assert json_loads_calls == 2
    assert third.payload is not None
    assert len(third.payload["models"]) == 2

    # In-place same-size overwrite with forged mtime_ns -> ctime_ns invalidates.
    before = os.stat(path)
    raw_text = path.read_text(encoding="utf-8")
    assert "gpt-5" in raw_text
    with open(path, "r+", encoding="utf-8") as handle:
        handle.write(raw_text.replace("gpt-5", "gpt-6"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    fourth = catalogue.peek_listing("openrouter.listing", cache_dir=tmp_path)
    assert json_loads_calls == 3
    assert fourth.payload is not None
    assert fourth.payload["models"][1]["id"] == "openai/gpt-6"

    # Deleting the listing file immediately invalidates the cache.
    path.unlink()
    fifth = catalogue.peek_listing("openrouter.listing", cache_dir=tmp_path)
    assert fifth.payload is None


def test_discovery_rows_and_borrowed_efforts_stat_cache_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalogue.clear_listing_cache()
    discovery.clear_rows_cache()

    or_capture = discovery.listing_capture_version("openrouter")
    rad_capture = discovery.listing_capture_version("radient")

    _write_listing(
        tmp_path,
        "radient.listing",
        [
            {
                "id": "auto",
                "name": "Auto",
                "context_window": 1_048_576,
                "routed": True,
                "modalities": {"input": ["text"], "output": ["text"]},
                "variants": {"high": {"thinking": True}},
                "bedrock_metadata": {"region": "us-east-1"},
            },
            {
                "id": "deepseek/deepseek-v4.1-flash",
                "name": "DeepSeek V4.1 Flash",
                "context_window": 131_072,
                "input_price": 0.5,
                "output_price": 1.5,
            },
        ],
        capture=rad_capture,
        # Older than MISS_REFETCH_MIN_AGE_S so lacks_want_id exercises _cached_rows_for_listing.
        age_s=catalogue.MISS_REFETCH_MIN_AGE_S + 30,
    )
    or_path = _write_listing(
        tmp_path,
        "openrouter.listing",
        [
            {
                "id": "deepseek/deepseek-v4.1-flash",
                "name": "DeepSeek V4.1 Flash",
                "context_window": 131_072,
                "input_price": 0.5,
                "output_price": 1.5,
                "reasoning_efforts": ["none", "low", "high", "max"],
            }
        ],
        capture=or_capture,
        age_s=30,
    )

    row_parses = 0
    real_rows_from_payload = discovery._rows_from_payload

    def counting_rows(*args: Any, **kwargs: Any) -> Any:
        nonlocal row_parses
        row_parses += 1
        return real_rows_from_payload(*args, **kwargs)

    monkeypatch.setattr(discovery, "_rows_from_payload", counting_rows)

    # First call: parses radient ONCE (shared by lacks_want_id and live_rows!) + openrouter ONCE.
    rows1, status1 = discovery.available_models(
        "radient",
        api_key=None,
        cache_dir=tmp_path,
        want_id="auto",
    )
    assert status1 == "cached"
    assert row_parses == 2
    by_id1 = {row.id: row for row in rows1}
    assert by_id1["deepseek/deepseek-v4.1-flash"].reasoning_efforts == (
        "none",
        "low",
        "high",
        "max",
    )

    # Mutate returned list AND nested mutable dicts on DiscoveredModel -> must not poison cache!
    auto_row = by_id1["auto"]
    assert auto_row.modalities is not None
    assert auto_row.variants is not None
    assert auto_row.bedrock_metadata is not None
    auto_row.modalities["input"].append("POISON")
    auto_row.variants["high"]["poison"] = True
    auto_row.bedrock_metadata["region"] = "POISON"
    rows1.clear()

    # Second call: 0 _rows_from_payload parses (hits _ROWS_CACHE and
    # _BORROWED_ROWS_CACHE) and returns uncorrupted data.
    rows2, status2 = discovery.available_models(
        "radient",
        api_key=None,
        cache_dir=tmp_path,
        want_id="auto",
    )
    assert status2 == "cached"
    assert row_parses == 2
    by_id2 = {row.id: row for row in rows2}
    assert by_id2["auto"].modalities == {"input": ["text"], "output": ["text"]}
    assert by_id2["auto"].variants == {"high": {"thinking": True}}
    assert by_id2["auto"].bedrock_metadata == {"region": "us-east-1"}
    assert by_id2["deepseek/deepseek-v4.1-flash"].reasoning_efforts == (
        "none",
        "low",
        "high",
        "max",
    )

    # Updating OpenRouter's ladder invalidates _BORROWED_ROWS_CACHE immediately
    # without re-parsing radient.listing.json!
    _write_listing(
        tmp_path,
        "openrouter.listing",
        [
            {
                "id": "deepseek/deepseek-v4.1-flash",
                "name": "DeepSeek V4.1 Flash",
                "context_window": 131_072,
                "input_price": 0.5,
                "output_price": 1.5,
                "reasoning_efforts": ["low", "medium", "high"],
            }
        ],
        capture=or_capture,
        age_s=30,
    )
    rows3, _ = discovery.available_models(
        "radient",
        api_key=None,
        cache_dir=tmp_path,
        want_id="auto",
    )
    assert row_parses == 3  # only openrouter re-parsed; radient stayed cached!
    by_id3 = {row.id: row for row in rows3}
    assert by_id3["deepseek/deepseek-v4.1-flash"].reasoning_efforts == (
        "low",
        "medium",
        "high",
    )

    # Deleting openrouter.listing.json drops borrowed ladders immediately.
    or_path.unlink()
    rows4, _ = discovery.available_models(
        "radient",
        api_key=None,
        cache_dir=tmp_path,
        want_id="auto",
        client=object(),  # type: ignore[arg-type] — suppress background warm thread
    )
    by_id4 = {row.id: row for row in rows4}
    assert by_id4["deepseek/deepseek-v4.1-flash"].reasoning_efforts is None


def test_resolve_model_info_body_avoids_redundant_leg3_for_public_aggregator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalogue.clear_listing_cache()
    discovery.clear_rows_cache()
    configure.invalidate_model_info_cache()
    monkeypatch.setattr(catalogue, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(
        configure,
        "_catalogue_credential",
        lambda _p, base=None: ("", False, None),
    )

    _write_listing(
        tmp_path,
        "radient.listing",
        [{"id": "auto", "name": "Auto", "context_window": 1_048_576, "routed": True}],
        capture=discovery.listing_capture_version("radient"),
        age_s=30,
    )

    available_calls: list[tuple[str, str | None]] = []
    real_available = discovery.available_models

    def counting_available(provider_id: str, *args: Any, **kwargs: Any) -> Any:
        available_calls.append((provider_id, kwargs.get("want_id")))
        return real_available(provider_id, *args, **kwargs)

    monkeypatch.setattr(discovery, "available_models", counting_available)

    info = configure._resolve_model_info_body("radient", "auto", tmp_path)
    assert info.context_window == 1_048_576
    # Leg 1 already consulted radient's unscoped listing; Leg 3 must NOT re-call it.
    assert available_calls == [("radient", "auto")]

    # Negative check: if Leg 1 fails (credential lookup raises), Leg 3 MUST still run.
    available_calls.clear()
    _write_listing(
        tmp_path,
        "openrouter.listing",
        [
            {
                "id": "vendor/priced-model",
                "name": "Priced",
                "context_window": 200_000,
                "input_price": 3.0,
                "output_price": 15.0,
            }
        ],
        capture=discovery.listing_capture_version("openrouter"),
        age_s=30,
    )

    def broken_cred(_p: str, base: Path | None = None) -> tuple[str, bool, str | None]:
        raise RuntimeError("vault unavailable")

    monkeypatch.setattr(configure, "_catalogue_credential", broken_cred)
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda _p, _m, i, **_kw: i)

    info2 = configure._resolve_model_info_body("openrouter", "vendor/priced-model", tmp_path)
    assert info2.input_price == 3.0
    assert info2.output_price == 15.0
    assert available_calls == [("openrouter", "vendor/priced-model")]
