"""A synthetic person for tests injecting offers directly, without an OAuth store."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def synthetic_guard_login(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.guard import consent
    from local_operator.hub_org import eligibility

    def account(root: Path, tenant: str, *, account_id: str | None = None) -> str:
        # Keep the boundary rigs' membership identity changes observable. Tests
        # of the real login/verdict join do not import this fixture.
        record = eligibility.read_record(root) or {}
        return record.get("account_id") or "fixture-member"

    monkeypatch.setattr(consent, "_prompt_account", account)
