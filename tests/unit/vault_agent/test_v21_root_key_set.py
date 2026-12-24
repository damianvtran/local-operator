"""The pinned root key set, over a real loopback HTTP server and the real Vault client."""

from __future__ import annotations

import re
import secrets
from pathlib import Path
from typing import Any

import pytest

from local_operator.vault_agent import keys, resolve, trust
from local_operator.vault_agent.client import VaultClient, user_agent

from ._clickfree import FakeRadient, bearer
from .conftest import Transport, make_client


def test_vault_client_sends_only_the_loaded_version_as_user_agent() -> None:
    transport = Transport(answers=[(200, {"ok": True})])
    client = make_client(transport)
    client.status("tnt_a")
    sent = transport.calls[-1]["headers"]["User-Agent"]
    assert sent == user_agent()
    assert re.fullmatch(r"local-operator/[^\s/]+", sent), sent
    assert "person-token" not in sent


def _client(fake: FakeRadient) -> VaultClient:
    return VaultClient(
        base_url=fake.url,
        bearer_headers={"Authorization": "Bearer " + bearer("alice")},
    )


def _bootstrap(tmp_path: Path, fake: FakeRadient, roots: tuple[bytes, ...], name: str):
    config_dir = tmp_path / name
    config_dir.mkdir()
    anchor = trust.TrustAnchor(root_pks=roots)
    return resolve.native_resolve_bootstrap(config_dir, _client(fake), trust_anchor=anchor)


def test_real_client_accepts_one_key_two_keys_and_a_mixed_order(tmp_path: Path) -> None:
    fake = FakeRadient()
    try:
        root = fake.auth.root_pk
        other = keys.public_key_from_seed(secrets.token_bytes(32))
        for name, roots in (
            ("one", (root,)),
            ("two", (root, other)),
            ("two-reversed", (other, root)),
        ):
            anchor, bootstrap = _bootstrap(tmp_path, fake, roots, name)
            assert anchor.root_pks == roots
            assert bootstrap.krl.krl_epoch == 1
            assert bootstrap.cert_for("resolve-op").purpose == "resolve-op"
        call = next(row for row in fake.user_agents if row[0] == "/vaults/agent/bootstrap")
        assert call[1] == user_agent()
    finally:
        fake.close()


def test_real_client_unknown_root_shows_the_update_message(tmp_path: Path) -> None:
    fake = FakeRadient()
    try:
        stranger = keys.public_key_from_seed(secrets.token_bytes(32))
        with pytest.raises(resolve.VaultAgentRefusal) as exc:
            _bootstrap(tmp_path, fake, (stranger,), "unknown")
        assert exc.value.code == trust.UNKNOWN_ROOT_CODE
        assert str(exc.value) == trust.UNKNOWN_ROOT_MESSAGE
        assert "lop update" in str(exc.value)
    finally:
        fake.close()


def test_real_client_tampered_bootstrap_fails_closed_without_the_update_message(
    tmp_path: Path,
) -> None:
    fake = FakeRadient()
    try:
        genuine = fake.auth.make_bootstrap

        def tampered(**_kwargs: Any) -> dict[str, Any]:
            bundle = genuine()
            bundle["krl"]["valid_until"] += 1
            return bundle

        fake.auth.make_bootstrap = tampered  # type: ignore[method-assign]
        with pytest.raises(resolve.VaultAgentRefusal) as exc:
            _bootstrap(tmp_path, fake, (fake.auth.root_pk,), "tampered")
        assert exc.value.code == "trust_invalid_signature"
        assert "lop update" not in str(exc.value)
    finally:
        fake.close()
