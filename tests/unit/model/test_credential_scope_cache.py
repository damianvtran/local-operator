"""Tests for the non-secret credential-scope cache in ``local_operator.model.configure``."""

from __future__ import annotations

import functools
import hashlib
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.model import catalogue, configure, discovery
from local_operator.providers import auth_store, registry
from local_operator.providers.auth_store import AuthStore, close_shared_auth_stores
from local_operator.providers.registry import store_provider_key
from local_operator.secrets import access as secrets_access
from local_operator.secrets.access import open_store
from local_operator.secrets.keys import store_path
from local_operator.server.utils import first_request_warm


def _reset_caches() -> None:
    configure.invalidate_model_info_cache()
    catalogue.clear_listing_cache()
    discovery.clear_rows_cache()
    close_shared_auth_stores()


def _install_cacheable_credential_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, Path | None]]:
    """Wrap the real ``_catalogue_credential`` while keeping the scope cache active."""
    calls: list[tuple[str, Path | None]] = []
    real_fn = configure._DEFAULT_CATALOGUE_CREDENTIAL

    def spy(provider: str, *, base: Path | None = None) -> tuple[str, bool, str | None]:
        calls.append((provider, base))
        return real_fn(provider, base=base)

    monkeypatch.setattr(configure, "_catalogue_credential", spy)
    monkeypatch.setattr(configure, "_DEFAULT_CATALOGUE_CREDENTIAL", spy)
    return calls


def _seed_openai_oauth_listing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    account_id: str,
    models: list[dict[str, Any]],
) -> None:
    cache_dir = tmp_path / "model-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(catalogue, "default_cache_dir", lambda: cache_dir)
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"models": models}))
    )
    try:
        rows, status = discovery.available_models(
            "openai",
            api_key="sk-seed-only",
            is_oauth=True,
            account_id=account_id,
            client=client,
            cache_dir=cache_dir,
        )
        assert status == "ok" and rows
    finally:
        client.close()


def _seed_meta_muse_listing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    account_id: str,
    api_key: str,
    context_window: int,
) -> None:
    cache_dir = tmp_path / "model-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(catalogue, "default_cache_dir", lambda: cache_dir)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "muse-spark-custom",
                            "metadata": {
                                "muse-code": {
                                    "is_hidden": False,
                                    "tool_call": True,
                                    "reasoning": True,
                                    "modalities": {"input": ["text"], "output": ["text"]},
                                    "limit": {"context": context_window, "output": 32_000},
                                    "variants": {"medium": {}},
                                }
                            },
                        }
                    ],
                },
            )
        )
    )
    try:
        rows, status = discovery.available_models(
            "meta-muse",
            api_key=api_key,
            is_oauth=True,
            account_id=account_id,
            client=client,
            cache_dir=cache_dir,
        )
        assert status == "ok" and rows
    finally:
        client.close()


def _assert_no_plaintext_in_scope_caches(secret: str) -> None:
    with configure._CREDENTIAL_SCOPE_LOCK:
        scope_repr = repr(configure._CREDENTIAL_SCOPE_CACHE)
        digest_repr = repr(configure._STORE_SECRETS_DIGEST_CACHE)
    assert secret not in scope_repr, "plaintext secret leaked into _CREDENTIAL_SCOPE_CACHE"
    assert secret not in digest_repr, "plaintext secret leaked into _STORE_SECRETS_DIGEST_CACHE"


def test_warm_resolve_and_stale_ok_hit_scope_cache_without_storing_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_caches()
    secret_token = "sk-oauth-super-secret-token-xyz-987654"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    with closing(AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)) as store:
        store.upsert_credential(
            "openai",
            {"access": secret_token, "refresh": "rt-secret", "account_id": "acct-alpha"},
        )

    _seed_openai_oauth_listing(
        monkeypatch,
        tmp_path,
        "acct-alpha",
        [
            {
                "slug": "gpt-6.3-astra",
                "display_name": "GPT-6.3 Astra",
                "context_window": 400_000,
                "max_output_tokens": 64_000,
            }
        ],
    )
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda _p, _m, i, **_kw: i)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        info1 = configure.resolve_model_info("openai", "gpt-6.3-astra", base=tmp_path)
        info2 = configure.resolve_model_info("openai", "gpt-6.3-astra", base=tmp_path)
        stale1 = configure.cached_model_info_stale_ok("openai", "gpt-6.3-astra", base=tmp_path)
        # base=None resolves to LOCAL_OPERATOR_CONFIG_DIR == tmp_path and shares the scope cache.
        stale2 = configure.cached_model_info_stale_ok("openai", "gpt-6.3-astra")

        assert info1.context_window == 400_000
        assert info2.context_window == 400_000
        assert stale1 is not None and stale1.context_window == 400_000
        assert stale2 is not None and stale2.context_window == 400_000
        assert len(calls) == 1, f"expected single _catalogue_credential call, got {calls}"

        # Warm repeat on base=None warms its own LRU key once (in body), then hits cleanly.
        info3 = configure.resolve_model_info("openai", "gpt-6.3-astra")
        info4 = configure.resolve_model_info("openai", "gpt-6.3-astra")
        assert info3.context_window == 400_000
        assert info4.context_window == 400_000
        assert len(calls) == 2
        _assert_no_plaintext_in_scope_caches(secret_token)
    finally:
        _reset_caches()


def test_store_audit_appends_do_not_invalidate_scope_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit rows appended to ``secrets/store.db`` move ``store.db-wal`` without invalidating."""
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    # Create a real encrypted store (with an unrelated secret, no OpenAI key) + OAuth account.
    store_provider_key("DEEPSEEK_API_KEY", "sk-unrelated-deepseek", base=tmp_path)
    with closing(AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)) as auth:
        auth.upsert_credential(
            "openai",
            {"access": "oauth-tok-audit-test", "refresh": "rt-audit", "account_id": "acct-audit"},
        )

    _seed_openai_oauth_listing(
        monkeypatch,
        tmp_path,
        "acct-audit",
        [{"slug": "gpt-6.3-astra", "display_name": "Astra", "context_window": 272_000}],
    )
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda _p, _m, i, **_kw: i)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        info0 = configure.resolve_model_info("openai", "gpt-6.3-astra", base=tmp_path)
        assert info0.context_window == 272_000
        assert len(calls) == 1

        # Simulate active sessions appending deny/read audit rows directly into store.db WAL.
        db = store_path(tmp_path)
        writer = sqlite3.connect(db)
        try:
            writer.execute("PRAGMA journal_mode=WAL")
            for idx in range(10):
                writer.execute(
                    "INSERT INTO audit(ts, event, secret_id, session_id, pid, exe, outcome) "
                    "VALUES (?, 'get', NULL, 'sess-noise', 1234, 'python', 'deny')",
                    (time.time() + idx,),
                )
            writer.commit()
            wal = Path(f"{db}-wal")
            assert wal.exists() and wal.stat().st_size > 0

            # Even while WAL is live and growing, scope cache stays warm (zero re-reads!).
            info = configure.resolve_model_info("openai", "gpt-6.3-astra", base=tmp_path)
            stale = configure.cached_model_info_stale_ok("openai", "gpt-6.3-astra", base=tmp_path)
            assert info.context_window == 272_000
            assert stale is not None and stale.context_window == 272_000
            assert len(calls) == 1, f"audit churn invalidated scope cache: {calls}"
        finally:
            writer.close()
    finally:
        _reset_caches()


def test_secrets_table_add_update_and_delete_immediately_invalidate_scope_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any add/update (even with frozen timestamp + equal length) or delete invalidates."""
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    # Start with an initialized store (no OpenAI key yet).
    store_provider_key("DEEPSEEK_API_KEY", "sk-initial-unrelated", base=tmp_path)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        # 1. Cold miss: no OpenAI secret yet.
        scope1, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert not scope1.has_secret
        assert len(calls) == 1

        # Warm hit.
        scope1b, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert not scope1b.has_secret
        assert len(calls) == 1

        # 2. ADD OPENAI_API_KEY to secrets/store.db -> must invalidate immediately.
        first_key = "sk-openai-key-AAAA-1111"
        store_provider_key("OPENAI_API_KEY", first_key, base=tmp_path)
        scope2, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert scope2.has_secret and not scope2.is_oauth
        assert len(calls) == 2
        _assert_no_plaintext_in_scope_caches(first_key)

        # 3. UPDATE with FROZEN timestamp and IDENTICAL plaintext length
        # (fresh AEAD nonce changes the digest).
        second_key = "sk-openai-key-BBBB-2222"
        assert len(second_key) == len(first_key)
        with closing(sqlite3.connect(store_path(tmp_path))) as reader:
            old_row = reader.execute(
                "SELECT updated_at FROM secrets ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            assert old_row is not None
            frozen_now = float(old_row[0])
        from local_operator.secrets import store as store_mod

        monkeypatch.setattr(store_mod.time, "time", lambda: frozen_now)
        store_provider_key("OPENAI_API_KEY", second_key, base=tmp_path)
        scope3, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert scope3.has_secret and not scope3.is_oauth
        assert len(calls) == 3, "frozen-timestamp equal-length secret update missed invalidation"
        _assert_no_plaintext_in_scope_caches(second_key)

        # 4. DELETE row from secrets/store.db -> must invalidate immediately.
        open_store(tmp_path).delete("LOP_PROVIDER_OPENAI_API_KEY", role="provider")
        scope4, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert not scope4.has_secret
        assert len(calls) == 4
    finally:
        _reset_caches()


def test_auth_db_env_and_explicit_invalidate_bust_scope_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    auth = AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)
    try:
        auth.upsert_credential(
            "openai", {"access": "tok-1", "refresh": "rt-1", "account_id": "acct-one"}
        )
        calls = _install_cacheable_credential_spy(monkeypatch)

        s1, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert s1.is_oauth and s1.account_id == "acct-one"
        assert len(calls) == 1

        # Warm hit.
        s1b, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert s1b.account_id == "acct-one"
        assert len(calls) == 1

        # Switch OAuth account in auth.db -> immediate invalidation.
        auth.upsert_credential(
            "openai", {"access": "tok-2", "refresh": "rt-2", "account_id": "acct-two"}
        )
        s2, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert s2.is_oauth and s2.account_id == "acct-two"
        assert len(calls) == 2

        # Set OPENAI_API_KEY env var -> immediate invalidation (env API key wins over OAuth).
        env_secret = "sk-env-override-secret-value"
        monkeypatch.setenv("OPENAI_API_KEY", env_secret)
        s3, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert s3.has_secret and not s3.is_oauth and s3.account_id is None
        assert len(calls) == 3
        _assert_no_plaintext_in_scope_caches(env_secret)

        # Warm hit with env var.
        s3b, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert s3b == s3
        assert len(calls) == 3

        # Explicit invalidate_model_info_cache() clears the scope cache.
        configure.invalidate_model_info_cache()
        s4, _ = configure._cached_credential_scope("openai", base=tmp_path)
        assert s4 == s3
        assert len(calls) == 4
    finally:
        auth.close()
        _reset_caches()


def test_lru_miss_after_scope_hit_still_supplies_live_oauth_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolving a 2nd model ID on the same OAuth account hits scope cache, misses LRU,
    and still passes the live credential + ``oauth=True`` into discovery once."""
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    with closing(AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)) as auth:
        auth.upsert_credential(
            "openai",
            {
                "access": "live-chatgpt-access-token",
                "refresh": "live-chatgpt-refresh-token",
                "account_id": "acct-live",
            },
        )

    seen_discovery: list[tuple[str, str | None, bool, str | None]] = []

    def fake_available_models(
        provider_id: str,
        *,
        api_key: str | None = None,
        is_oauth: bool = False,
        account_id: str | None = None,
        want_id: str | None = None,
        **kwargs: Any,
    ) -> tuple[list[discovery.DiscoveredModel], str]:
        seen_discovery.append((str(want_id), api_key, is_oauth, account_id))
        if want_id == "gpt-6.3-model-a":
            return (
                [
                    discovery.DiscoveredModel(
                        id="gpt-6.3-model-a",
                        name="Model A",
                        context_window=272_000,
                    )
                ],
                "cached",
            )
        # Second model: return static status to also verify OAuth context-window rule
        # (public API static limits must NOT leak onto an OAuth account!).
        return ([], "static")

    monkeypatch.setattr(discovery, "available_models", fake_available_models)
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda _p, _m, i, **_kw: i)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        # 1st model: scope miss -> 1 credential lookup, used for body too.
        info_a = configure.resolve_model_info("openai", "gpt-6.3-model-a", base=tmp_path)
        assert info_a.context_window == 272_000
        assert len(calls) == 1

        # Warm repeat of 1st model: scope hit + LRU hit -> 0 extra credential lookups.
        info_a2 = configure.resolve_model_info("openai", "gpt-6.3-model-a", base=tmp_path)
        assert info_a2.context_window == 272_000
        assert len(calls) == 1

        # 2nd model (shipped static id "gpt-4o"): scope HIT, LRU MISS ->
        # _resolve_model_info_body resolves the live credential ONCE, sets oauth=True
        # (stripping public API context_window), and passes the live token to discovery.
        info_b = configure.resolve_model_info("openai", "gpt-4o", base=tmp_path)
        assert info_b.context_window == -1, "oauth=True context window rule was not preserved"
        assert len(calls) == 2, f"expected 1 body credential lookup on LRU miss, got {calls}"
        assert seen_discovery == [
            ("gpt-6.3-model-a", "live-chatgpt-access-token", True, "acct-live"),
            ("gpt-4o", "live-chatgpt-access-token", True, "acct-live"),
        ]
    finally:
        _reset_caches()


def test_keyless_scope_hit_avoids_body_lookup_even_on_second_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no OpenAI credential exists, even an LRU miss for a 2nd model needs zero IPC."""
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(discovery, "available_models", lambda *_a, **_kw: ([], "static"))
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda _p, _m, i, **_kw: i)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        configure.resolve_model_info("openai", "gpt-4o", base=tmp_path)
        assert len(calls) == 1
        configure.resolve_model_info("openai", "gpt-4o-mini", base=tmp_path)
        assert len(calls) == 1
    finally:
        _reset_caches()


def test_meta_muse_credential_hash_scope_and_mesh_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_caches()
    secret_tok = "LLM|123456|syntheticMuseSecretToken777"
    expected_hash = "credential:" + hashlib.sha256(secret_tok.encode()).hexdigest()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    with closing(AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)) as auth:
        # Meta Muse row with token and NO account_id/org_id/email -> uses cred_scope_hash.
        auth.upsert_credential("meta-muse", {"access": secret_tok, "refresh": "rt-muse"})

    _seed_meta_muse_listing(
        monkeypatch,
        tmp_path,
        expected_hash,
        secret_tok,
        256_000,
    )
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda _p, _m, i, **_kw: i)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        info1 = configure.resolve_model_info("meta-muse", "muse-spark-custom", base=tmp_path)
        info2 = configure.resolve_model_info("meta-muse", "muse-spark-custom", base=tmp_path)
        stale = configure.cached_model_info_stale_ok(
            "meta-muse", "muse-spark-custom", base=tmp_path
        )
        assert info1.context_window == 256_000
        assert info2.context_window == 256_000
        assert stale is not None and stale.context_window == 256_000
        assert len(calls) == 1
        _assert_no_plaintext_in_scope_caches(secret_tok)

        # Adding a mesh placement document makes meta-muse bypass the scope cache
        # (borrowed remote tokens can rotate without changing local files).
        placement = tmp_path / "network" / "credentials" / "net-1" / "placement.json"
        placement.parent.mkdir(parents=True, exist_ok=True)
        placement.write_text("{}", encoding="utf-8")
        configure._cached_credential_scope("meta-muse", base=tmp_path)
        assert len(calls) == 2
    finally:
        _reset_caches()


def test_special_characters_in_base_path_and_corrupt_store_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tricky_base = tmp_path / "cfg #hash ?query %20 space"
    tricky_base.mkdir(parents=True, exist_ok=True)
    store_provider_key("OPENAI_API_KEY", "sk-tricky-path-key", base=tricky_base)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        scope1, _ = configure._cached_credential_scope("openai", base=tricky_base)
        scope2, _ = configure._cached_credential_scope("openai", base=tricky_base)
        assert scope1.has_secret and not scope1.is_oauth
        assert scope2 == scope1
        assert len(calls) == 1

        # Corrupt store.db -> _secrets_table_digest returns None and fails open cleanly.
        corrupt_base = tmp_path / "corrupt-base"
        corrupt_db = store_path(corrupt_base)
        corrupt_db.parent.mkdir(parents=True, exist_ok=True)
        corrupt_db.write_bytes(b"not a sqlite database")
        assert configure._secrets_table_digest(corrupt_base) is None
        configure._cached_credential_scope("openai", base=corrupt_base)
        configure._cached_credential_scope("openai", base=corrupt_base)
        assert len(calls) == 3  # both calls bypassed cache cleanly
    finally:
        _reset_caches()


def test_monkeypatched_seams_bypass_credential_scope_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    try:
        # 1. Patching _catalogue_credential bypasses cache on every call.
        cred_calls: list[str] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                configure,
                "_catalogue_credential",
                lambda p, *, base=None: (cred_calls.append(p) or "sk-patched", False, None),
            )
            configure._cached_credential_scope("openai", base=tmp_path)
            configure._cached_credential_scope("openai", base=tmp_path)
            assert len(cred_calls) == 2

        # 2. Patching _catalogue_api_key bypasses cache.
        api_calls: list[str] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                configure,
                "_catalogue_api_key",
                lambda p, *, base=None: api_calls.append(p) or "sk-api-patched",
            )
            configure._cached_credential_scope("openai", base=tmp_path)
            configure._cached_credential_scope("openai", base=tmp_path)
            assert len(api_calls) == 2

        # 3. Patching _oauth_listing_token bypasses cache.
        oauth_calls: list[str] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                configure,
                "_oauth_listing_token",
                lambda p, *, base=None: (oauth_calls.append(p) or "tok", True, "acct-p"),
            )
            configure._cached_credential_scope("openai", base=tmp_path)
            configure._cached_credential_scope("openai", base=tmp_path)
            assert len(oauth_calls) == 2

        # 4. Patching providers.registry.provider_env_key bypasses cache.
        env_calls: list[str] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                registry,
                "provider_env_key",
                lambda p, *, base=None: env_calls.append(p) or "sk-reg-patched",
            )
            configure._cached_credential_scope("openai", base=tmp_path)
            configure._cached_credential_scope("openai", base=tmp_path)
            assert len(env_calls) == 2

        # 5. Patching providers.auth_store.shared_auth_store (even with @functools.wraps!) bypasses.
        auth_calls: list[int] = []
        real_shared = auth_store.shared_auth_store

        @functools.wraps(real_shared)
        def wrapped_shared(*args: Any, **kwargs: Any) -> Any:
            auth_calls.append(1)
            return real_shared(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(auth_store, "shared_auth_store", wrapped_shared)
            configure._cached_credential_scope("openai", base=tmp_path)
            configure._cached_credential_scope("openai", base=tmp_path)
            assert len(auth_calls) == 2

        # 6. Patching secrets.access.retrieve_secret bypasses cache.
        store_provider_key("OPENAI_API_KEY", "sk-real-stored", base=tmp_path)
        retrieve_calls: list[str] = []
        real_retrieve = secrets_access.retrieve_secret

        @functools.wraps(real_retrieve)
        def wrapped_retrieve(*args: Any, **kwargs: Any) -> bytes:
            retrieve_calls.append(str(args[0]))
            return real_retrieve(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(secrets_access, "retrieve_secret", wrapped_retrieve)
            configure._cached_credential_scope("openai", base=tmp_path)
            configure._cached_credential_scope("openai", base=tmp_path)
            assert len(retrieve_calls) == 2
    finally:
        _reset_caches()


def test_warm_cold_open_model_catalogue_warms_scope_only_when_store_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boot warm populates scope cache when ``auth.db`` exists and creates no files when empty."""
    from local_operator.model import prices
    from local_operator.session import cold_model

    _reset_caches()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cold_model, "configured_model_pair", lambda _root: ("openai", "gpt-5"))
    monkeypatch.setattr(prices, "price_catalogue_row", lambda _p, _m, **_kw: None)
    calls = _install_cacheable_credential_spy(monkeypatch)

    try:
        # Empty config dir: does NOT create auth.db or call _catalogue_credential.
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        assert first_request_warm.warm_cold_open_model_catalogue(empty_dir) == 1
        assert not (empty_dir / "auth.db").exists()
        assert calls == []

        # Populated config dir with auth.db: warms _CREDENTIAL_SCOPE_CACHE once.
        live_dir = tmp_path / "live"
        live_dir.mkdir()
        with closing(AuthStore(db_path=live_dir / "auth.db", config_dir=live_dir)) as auth:
            auth.upsert_credential(
                "openai",
                {"access": "boot-warm-tok", "refresh": "rt-boot", "account_id": "acct-boot"},
            )

        assert first_request_warm.warm_cold_open_model_catalogue(live_dir) == 1
        assert len(calls) == 1

        # Subsequent scope lookup hits warm cache without calling _catalogue_credential again.
        scope, _ = configure._cached_credential_scope("openai", base=live_dir)
        assert scope.is_oauth and scope.account_id == "acct-boot"
        assert len(calls) == 1
    finally:
        _reset_caches()
