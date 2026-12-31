"""Unit pins for the Radient proxy's closed-operation contract (design §4.7).

The e2e file drives the transport over real loopback HTTP; this one pins the
pure pieces at unit speed so the PR-H contract -- operation NAMES, the pinned
``visibility=org`` query, the endpoint mapping, and the org refusal-code reader
-- is regression-proof without standing a server up. The four org operations'
request/response shapes (including the refusal codes carried through) are the
interface local-operator-ui's ``RadientOperation`` union must match.
"""

import json
from typing import Any

import pytest

from local_operator.server.routes.desktop_radient import (
    _ORG_REFUSAL_MESSAGES,
    ORG_OPERATIONS,
    RESEND_NOTHING_TO_RESEND,
    RESEND_RATE_LIMITED,
    RadientRequest,
    _operation_params,
    _operation_payload,
    _org_refusal_code,
    _upstream_refusal_for,
    endpoint,
)


def test_the_org_operations_are_exactly_the_documented_set() -> None:
    """The dispatch set and the Literal's org entries cannot silently diverge."""
    assert ORG_OPERATIONS == frozenset(
        {
            "memberships.list",
            "org_agents.list",
            "org_teams.list",
            "org_team.get",
            # The skills lane's two reads: an org catalogue refusal must carry
            # the same membership vocabulary as its siblings.
            "org_skills.list",
            "org_skill.get",
            # The org history/archive family (revisions/rollback/archive/
            # restore/delete for all three kinds).
            "org_agents.revisions",
            "org_agents.rollback",
            "org_agents.archive",
            "org_agents.restore",
            "org_agents.delete",
            "org_teams.revisions",
            "org_teams.rollback",
            "org_teams.archive",
            "org_teams.restore",
            "org_teams.delete",
            "org_skills.revisions",
            "org_skills.rollback",
            "org_skills.archive",
            "org_skills.restore",
            "org_skills.delete",
            # The Team trial ops (design §9 Lane E).
            "team_trial.eligibility",
            "team_trial.start",
            "team_trial.status",
        }
    )
    assert set(_ORG_REFUSAL_MESSAGES) >= {
        "not_a_member",
        "insufficient_role",
        "team_plan_required",
        "trial_not_eligible",
        "terms_outdated",
        "team_trial_ended",
    }


def test_operation_params_pins_visibility_org_for_the_workspace_list() -> None:
    body = RadientRequest.model_validate(
        {
            "operation": "org_agents.list",
            "tenant_id": "org-1",
            "query": {"page": 1, "name": "x"},
        }
    )
    assert _operation_params(body) == {"page": 1, "name": "x", "visibility": "org"}


def test_operation_params_leaves_every_other_operation_verbatim() -> None:
    body = RadientRequest.model_validate({"operation": "org_teams.list", "tenant_id": "org-1"})
    assert _operation_params(body) == {}


def test_the_org_query_vocabulary_refuses_a_caller_supplied_visibility() -> None:
    """`visibility` is pinned server-side and must not be a caller input."""
    with pytest.raises(ValueError, match="Unsupported query fields"):
        RadientRequest.model_validate(
            {
                "operation": "org_agents.list",
                "tenant_id": "org-1",
                "query": {"visibility": "public"},
            }
        )


def test_org_operations_need_their_own_identifier() -> None:
    """A missing tenant is refused at validation, not at request time."""
    with pytest.raises(ValueError, match="organization"):
        RadientRequest.model_validate({"operation": "org_agents.list"})
    with pytest.raises(ValueError, match="team"):
        RadientRequest.model_validate({"operation": "org_team.get"})
    with pytest.raises(ValueError, match="organization"):
        RadientRequest.model_validate({"operation": "org_skills.list"})
    with pytest.raises(ValueError, match="organization"):
        RadientRequest.model_validate({"operation": "org_skill.get", "skill_id": "skill-1"})
    with pytest.raises(ValueError, match="skill"):
        RadientRequest.model_validate({"operation": "org_skill.get", "tenant_id": "org-1"})
    # The skill id becomes an upstream path segment: characters outside the
    # shared identifier grammar are refused before a request could be built.
    with pytest.raises(ValueError):
        RadientRequest.model_validate(
            {"operation": "org_skill.get", "tenant_id": "org-1", "skill_id": ".."}
        )
    with pytest.raises(ValueError, match="Unsupported query fields"):
        RadientRequest.model_validate(
            {"operation": "org_skills.list", "tenant_id": "org-1", "query": {"page": 1}}
        )


def test_endpoint_maps_the_org_family() -> None:
    """The four names H must match, each to its one pinned path."""
    assert endpoint(RadientRequest(operation="memberships.list")) == ("GET", "/me/memberships")
    assert endpoint(RadientRequest(operation="org_agents.list", tenant_id="org-1")) == (
        "GET",
        "/tenants/org-1/agents",
    )
    assert endpoint(RadientRequest(operation="org_teams.list", tenant_id="org-1")) == (
        "GET",
        "/tenants/org-1/teams",
    )
    assert endpoint(RadientRequest(operation="org_team.get", team_id="team-1")) == (
        "GET",
        "/teams/team-1",
    )
    assert endpoint(RadientRequest(operation="org_skills.list", tenant_id="org-1")) == (
        "GET",
        "/tenants/org-1/skills",
    )
    assert endpoint(
        RadientRequest(operation="org_skill.get", tenant_id="org-1", skill_id="skill-1")
    ) == ("GET", "/tenants/org-1/skills/skill-1")


@pytest.mark.parametrize("operation", ["org_team_subscription.get", "org_team_subscription.set"])
def test_org_team_subscription_requires_account_and_tenant_identifiers(operation: str) -> None:
    is_set = operation.endswith(".set")
    mutation = {"request_id": RID, "payload": {"enabled": True}} if is_set else {}
    body = {"operation": operation, "account_id": "account-1", "tenant_id": "org-1", **mutation}
    assert endpoint(RadientRequest.model_validate(body)) == ("POST" if is_set else "GET", "")

    for key in ("account_id", "tenant_id"):
        with pytest.raises(ValueError):
            RadientRequest.model_validate({k: v for k, v in body.items() if k != key})
        for invalid in (None, "", "../other", 17):
            with pytest.raises(ValueError):
                RadientRequest.model_validate({**body, key: invalid})


@pytest.mark.parametrize(
    ("operation", "envelope", "expected"),
    [
        ("org_agents.list", {"code": "team_plan_required"}, "team_plan_required"),
        ("org_agents.list", {"code": "insufficient_role", "details": {}}, "insufficient_role"),
        ("org_agents.list", {"code": "not_a_member"}, "not_a_member"),
        ("org_agents.list", {"code": "something_else"}, None),
        ("org_agents.list", ["not", "a", "dict"], None),
        ("agents.list", {"code": "team_plan_required"}, None),
        # The skill reads joined the org family: their refusals take the same
        # code-preserving reading, and a non-org op still does not.
        ("org_skills.list", {"code": "not_a_member"}, "not_a_member"),
        ("org_skill.get", {"code": "insufficient_role"}, "insufficient_role"),
        ("org_skill.get", {"code": "skill_not_found"}, None),
    ],
)
def test_org_refusal_code_reads_only_frozen_codes_for_org_operations(
    operation: str, envelope: object, expected: str | None
) -> None:
    assert _org_refusal_code(operation, envelope) == expected


# --- signup.resend ------------------------------------------------------------


def _code(failure) -> str:
    """The ``code`` of a proxy refusal (``HTTPException.detail`` is typed ``str``)."""
    detail: dict[str, object] = failure.detail  # type: ignore[assignment]
    return str(detail["code"])


def test_signup_resend_maps_to_the_upstream_post_and_needs_a_request_id() -> None:
    body = RadientRequest(
        operation="signup.resend", request_id="12345678-1234-1234-1234-123456789abc"
    )
    assert endpoint(body) == ("POST", "/auth/signup/resend")
    # A mutation that sends mail: no request id, no request.
    with pytest.raises(ValueError):
        RadientRequest(operation="signup.resend")


def test_signup_resend_is_not_an_org_operation() -> None:
    """Its refusals have their own mapping; the org reader must not claim them."""
    assert "signup.resend" not in ORG_OPERATIONS


@pytest.mark.parametrize(
    "status,code", [(429, RESEND_RATE_LIMITED), (409, RESEND_NOTHING_TO_RESEND)]
)
@pytest.mark.asyncio
async def test_signup_resend_refusal_codes_are_not_credential_refusals(
    status: int, code: str
) -> None:
    class Response:
        status_code = status

    failure = await _upstream_refusal_for("signup.resend", Response(), "token")
    assert failure.status_code == status
    assert _code(failure) == code
    assert _code(failure) != "radient_credential_refused"


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.asyncio
async def test_signup_resend_credential_refusals_keep_their_meaning(status: int) -> None:
    class Response:
        status_code = status

    failure = await _upstream_refusal_for("signup.resend", Response(), "token")
    assert _code(failure) == "radient_credential_refused"


@pytest.mark.asyncio
async def test_other_operations_keep_the_generic_429_reading() -> None:
    class Response:
        status_code = 429

    failure = await _upstream_refusal_for("agents.list", Response(), "token")
    assert _code(failure) == "radient_credential_refused"


# --- team_trial.* (teams-trial design §3, Lane E) ------------------------------

RID = "12345678-1234-1234-1234-123456789abc"
TERMS = {"terms_version": "2026-07-29", "terms_accepted": True}


def test_team_trial_ops_map_to_the_designed_routes() -> None:
    assert endpoint(RadientRequest(operation="team_trial.eligibility")) == (
        "GET",
        "/team-trial/eligibility",
    )
    assert endpoint(RadientRequest(operation="team_trial.status", tenant_id="ten-1")) == (
        "GET",
        "/tenants/ten-1/team-trial",
    )
    start = RadientRequest(
        operation="team_trial.start", tenant_id="ten-1", request_id=RID, payload=TERMS
    )
    assert endpoint(start) == ("POST", "/tenants/ten-1/team-trial")


def test_team_trial_start_pins_source_lop_and_refuses_a_caller_source() -> None:
    start = RadientRequest(
        operation="team_trial.start",
        tenant_id="ten-1",
        request_id=RID,
        payload={**TERMS, "org_name": "Acme"},
    )
    assert _operation_payload(start) == {**TERMS, "org_name": "Acme", "source": "lop"}
    with pytest.raises(ValueError, match="Unsupported payload fields"):
        RadientRequest(
            operation="team_trial.start",
            tenant_id="ten-1",
            request_id=RID,
            payload={**TERMS, "source": "site"},
        )
    # Every other op's payload travels verbatim.
    other = RadientRequest(
        operation="comments.create", agent_id="ag-1", request_id=RID, payload={"text": "x"}
    )
    assert _operation_payload(other) == {"text": "x"}


@pytest.mark.parametrize(
    "payload",
    [
        {"terms_version": "2026-07-29"},  # no acceptance
        {"terms_version": "2026-07-29", "terms_accepted": False},
        # A truthy non-boolean is NOT consent.
        {"terms_version": "2026-07-29", "terms_accepted": "true"},
        {"terms_version": "2026-07-29", "terms_accepted": 1},
        {"terms_accepted": True},  # no version
        {"terms_version": "  ", "terms_accepted": True},
        {**TERMS, "org_name": "   "},
        {**TERMS, "org_name": "x" * 81},
        {**TERMS, "org_name": 7},
    ],
)
def test_team_trial_start_refuses_a_start_the_hub_could_only_refuse(payload) -> None:
    with pytest.raises(ValueError):
        RadientRequest(
            operation="team_trial.start", tenant_id="ten-1", request_id=RID, payload=payload
        )


def test_team_trial_start_needs_a_request_id_and_a_tenant() -> None:
    with pytest.raises(ValueError, match="request identifier"):
        RadientRequest(operation="team_trial.start", tenant_id="ten-1", payload=TERMS)
    with pytest.raises(ValueError, match="organization"):
        RadientRequest(operation="team_trial.start", request_id=RID, payload=TERMS)
    with pytest.raises(ValueError, match="organization"):
        RadientRequest(operation="team_trial.status")
    # An 80-character name (after trim) is the hub's own upper bound.
    RadientRequest(
        operation="team_trial.start",
        tenant_id="ten-1",
        request_id=RID,
        payload={**TERMS, "org_name": " " + "x" * 80 + " "},
    )


@pytest.mark.parametrize(
    ("operation", "envelope", "expected"),
    [
        ("team_trial.start", {"code": "trial_not_eligible"}, "trial_not_eligible"),
        ("team_trial.start", {"code": "terms_outdated"}, "terms_outdated"),
        ("team_trial.start", {"code": "terms_required"}, "terms_required"),
        ("team_trial.start", {"code": "rate_limited"}, "rate_limited"),
        ("team_trial.start", {"code": "team_trial_unavailable"}, "team_trial_unavailable"),
        ("team_trial.status", {"code": "not_a_member"}, "not_a_member"),
        ("team_trial.status", {"code": "team_trial_ended"}, "team_trial_ended"),
        # An org op reads the paused code too (the hub raises it at org seams)...
        ("org_agents.list", {"code": "team_trial_ended"}, "team_trial_ended"),
        # ...but the trial-only codes stay scoped: an existing org op's 429 keeps
        # its old reading byte-for-byte.
        ("org_agents.list", {"code": "rate_limited"}, None),
        ("team_trial.start", {"code": "something_else"}, None),
    ],
)
def test_team_trial_refusal_codes_are_carried(
    operation: str, envelope: object, expected: str | None
) -> None:
    assert _org_refusal_code(operation, envelope) == expected


def test_every_carried_code_has_a_desktop_sentence() -> None:
    from local_operator.server.routes.desktop_radient import (
        _HISTORY_REFUSAL_CODES,
        _HISTORY_REFUSAL_MESSAGES,
        _ORG_REFUSAL_CODES,
        _TEAM_TRIAL_REFUSAL_CODES,
    )

    assert set(_ORG_REFUSAL_MESSAGES) == _ORG_REFUSAL_CODES | _TEAM_TRIAL_REFUSAL_CODES
    assert set(_HISTORY_REFUSAL_MESSAGES) == _HISTORY_REFUSAL_CODES


# --- hub version history / archive lifecycle ---------------------------------


def _request(operation: str, **extra: Any) -> dict[str, Any]:
    body = {"operation": operation, **extra}
    action = operation.rsplit(".", 1)[-1]
    if action not in {"revisions", "list"}:
        body.setdefault("request_id", RID)
    if action == "delete":
        body.setdefault("confirmed", True)
    return body


@pytest.mark.parametrize(
    ("operation", "extra", "expected"),
    [
        ("teams.list", {}, ("GET", "/teams")),
        ("skills.list", {}, ("GET", "/skills")),
        ("agents.revisions", {"agent_id": "ag-1"}, ("GET", "/agents/ag-1/revisions")),
        ("agents.rollback", {"agent_id": "ag-1"}, ("POST", "/agents/ag-1/rollback")),
        ("agents.archive", {"agent_id": "ag-1"}, ("POST", "/agents/ag-1/archive")),
        ("agents.restore", {"agent_id": "ag-1"}, ("POST", "/agents/ag-1/restore")),
        ("teams.revisions", {"team_id": "tm-1"}, ("GET", "/teams/tm-1/revisions")),
        ("teams.rollback", {"team_id": "tm-1"}, ("POST", "/teams/tm-1/rollback")),
        ("teams.archive", {"team_id": "tm-1"}, ("POST", "/teams/tm-1/archive")),
        ("teams.restore", {"team_id": "tm-1"}, ("POST", "/teams/tm-1/restore")),
        ("teams.delete", {"team_id": "tm-1"}, ("DELETE", "/teams/tm-1")),
        ("skills.revisions", {"skill_id": "skill-1"}, ("GET", "/skills/skill-1/revisions")),
        ("skills.rollback", {"skill_id": "skill-1"}, ("POST", "/skills/skill-1/rollback")),
        ("skills.archive", {"skill_id": "skill-1"}, ("POST", "/skills/skill-1/archive")),
        ("skills.restore", {"skill_id": "skill-1"}, ("POST", "/skills/skill-1/restore")),
        ("skills.delete", {"skill_id": "skill-1"}, ("DELETE", "/skills/skill-1")),
        (
            "org_agents.revisions",
            {"tenant_id": "t-1", "agent_id": "ag-1"},
            ("GET", "/tenants/t-1/agents/ag-1/revisions"),
        ),
        (
            "org_agents.rollback",
            {"tenant_id": "t-1", "agent_id": "ag-1"},
            ("POST", "/tenants/t-1/agents/ag-1/rollback"),
        ),
        (
            "org_agents.archive",
            {"tenant_id": "t-1", "agent_id": "ag-1"},
            ("POST", "/tenants/t-1/agents/ag-1/archive"),
        ),
        (
            "org_agents.restore",
            {"tenant_id": "t-1", "agent_id": "ag-1"},
            ("POST", "/tenants/t-1/agents/ag-1/restore"),
        ),
        (
            "org_agents.delete",
            {"tenant_id": "t-1", "agent_id": "ag-1"},
            ("DELETE", "/tenants/t-1/agents/ag-1"),
        ),
        (
            "org_teams.revisions",
            {"tenant_id": "t-1", "team_id": "tm-1"},
            ("GET", "/tenants/t-1/teams/tm-1/revisions"),
        ),
        (
            "org_teams.rollback",
            {"tenant_id": "t-1", "team_id": "tm-1"},
            ("POST", "/tenants/t-1/teams/tm-1/rollback"),
        ),
        (
            "org_teams.archive",
            {"tenant_id": "t-1", "team_id": "tm-1"},
            ("POST", "/tenants/t-1/teams/tm-1/archive"),
        ),
        (
            "org_teams.restore",
            {"tenant_id": "t-1", "team_id": "tm-1"},
            ("POST", "/tenants/t-1/teams/tm-1/restore"),
        ),
        (
            "org_teams.delete",
            {"tenant_id": "t-1", "team_id": "tm-1"},
            ("DELETE", "/tenants/t-1/teams/tm-1"),
        ),
        (
            "org_skills.revisions",
            {"tenant_id": "t-1", "skill_id": "skill-1"},
            ("GET", "/tenants/t-1/skills/skill-1/revisions"),
        ),
        (
            "org_skills.rollback",
            {"tenant_id": "t-1", "skill_id": "skill-1"},
            ("POST", "/tenants/t-1/skills/skill-1/rollback"),
        ),
        (
            "org_skills.archive",
            {"tenant_id": "t-1", "skill_id": "skill-1"},
            ("POST", "/tenants/t-1/skills/skill-1/archive"),
        ),
        (
            "org_skills.restore",
            {"tenant_id": "t-1", "skill_id": "skill-1"},
            ("POST", "/tenants/t-1/skills/skill-1/restore"),
        ),
        (
            "org_skills.delete",
            {"tenant_id": "t-1", "skill_id": "skill-1"},
            ("DELETE", "/tenants/t-1/skills/skill-1"),
        ),
    ],
)
def test_history_endpoint_maps_every_public_and_org_operation(
    operation: str, extra: dict[str, Any], expected: tuple[str, str]
) -> None:
    payload = {"operation": operation, **extra}
    method, _ = expected
    if method != "GET":
        payload["request_id"] = RID
    if method == "DELETE":
        payload["confirmed"] = True
    if operation.endswith(".rollback"):
        payload["payload"] = {"content_revision": 1, "if_match": '"r"'}
    assert endpoint(RadientRequest.model_validate(payload)) == expected


def test_history_endpoints_require_tenant_and_item_ids() -> None:
    # Tenant + id are both required, refused at validation.
    with pytest.raises(ValueError, match="organization"):
        RadientRequest(operation="org_skills.archive", skill_id="skill-1", request_id=RID)
    with pytest.raises(ValueError, match="skill"):
        RadientRequest(operation="org_skills.archive", tenant_id="t-1", request_id=RID)
    with pytest.raises(ValueError, match="team"):
        RadientRequest(operation="teams.revisions")


def test_history_rollback_payload_requires_revision_and_if_match() -> None:
    body = RadientRequest.model_validate(
        _request(
            "agents.rollback",
            agent_id="ag-1",
            payload={"content_revision": 3, "if_match": '"revision-v1-abc"'},
        )
    )
    assert _operation_payload(body) == {"content_revision": 3}
    from local_operator.server.routes.desktop_radient import _operation_headers

    assert _operation_headers(body) == {"If-Match": '"revision-v1-abc"'}
    org = RadientRequest.model_validate(
        _request(
            "org_skills.rollback",
            tenant_id="t-1",
            skill_id="skill-1",
            payload={"content_revision": 1, "if_match": '"r0"'},
        )
    )
    assert _operation_headers(org) == {"If-Match": '"r0"'}
    for payload in (
        {"if_match": '"r"'},
        {"content_revision": 0, "if_match": '"r"'},
        {"content_revision": -1, "if_match": '"r"'},
        {"content_revision": "3", "if_match": '"r"'},
        {"content_revision": True, "if_match": '"r"'},
        {"content_revision": 3},
        {"content_revision": 3, "if_match": "  "},
        {"content_revision": 3, "if_match": 7},
        {"content_revision": 3, "if_match": '"r"', "body": "x"},
    ):
        with pytest.raises(ValueError):
            RadientRequest.model_validate(
                _request("agents.rollback", agent_id="ag-1", payload=payload)
            )


def test_history_archive_restore_payload_and_if_match_header() -> None:
    from local_operator.server.routes.desktop_radient import _operation_headers

    bare = RadientRequest.model_validate(_request("agents.archive", agent_id="ag-1"))
    assert _operation_payload(bare) == {}
    assert _operation_headers(bare) == {}

    if_match = RadientRequest.model_validate(
        _request("teams.restore", team_id="tm-1", payload={"if_match": '"r2"'}),
    )
    assert _operation_payload(if_match) == {}
    assert _operation_headers(if_match) == {"If-Match": '"r2"'}

    blank = RadientRequest.model_validate(
        _request("skills.archive", skill_id="skill-1", payload={"if_match": "  "})
    )
    assert _operation_headers(blank) == {}

    with pytest.raises(ValueError, match="Unsupported payload fields"):
        RadientRequest.model_validate(
            _request("agents.restore", agent_id="ag-1", payload={"content_revision": 1})
        )
    with pytest.raises(ValueError):
        RadientRequest.model_validate(
            _request("agents.archive", agent_id="ag-1", payload={"if_match": 1})
        )


def test_history_mutations_require_request_id_and_delete_requires_confirmation() -> None:
    with pytest.raises(ValueError, match="request identifier"):
        RadientRequest.model_validate({"operation": "agents.archive", "agent_id": "ag-1"})
    with pytest.raises(ValueError, match="request identifier"):
        RadientRequest.model_validate(
            {
                "operation": "agents.rollback",
                "agent_id": "ag-1",
                "payload": {"content_revision": 1, "if_match": '"r"'},
            }
        )
    with pytest.raises(ValueError, match="Confirm this removal"):
        RadientRequest.model_validate(
            {"operation": "teams.delete", "team_id": "tm-1", "request_id": RID}
        )
    with pytest.raises(ValueError, match="Confirm this removal"):
        RadientRequest.model_validate(
            {
                "operation": "org_skills.delete",
                "tenant_id": "t-1",
                "skill_id": "skill-1",
                "request_id": RID,
            }
        )


def test_history_and_list_query_vocabulary() -> None:
    # Archived list filters are allowed on public agents + org lists + teams/skills lists.
    for operation, extra in (
        ("agents.list", {}),
        ("org_agents.list", {"tenant_id": "t-1"}),
        ("org_teams.list", {"tenant_id": "t-1"}),
        ("org_skills.list", {"tenant_id": "t-1"}),
        ("teams.list", {}),
        ("skills.list", {}),
    ):
        body = RadientRequest.model_validate(
            {"operation": operation, **extra, "query": {"archived": "true"}}
        )
        assert body.query["archived"] == "true"
    # teams/skills public lists paginate; revisions lists paginate; org skills refuse page.
    assert (
        RadientRequest.model_validate(
            {"operation": "teams.list", "query": {"page": 2, "per_page": 5, "archived": "false"}}
        ).query["page"]
        == 2
    )
    assert (
        RadientRequest.model_validate(
            {
                "operation": "agents.revisions",
                "agent_id": "ag-1",
                "query": {"page": 1, "per_page": 10},
            }
        ).query["per_page"]
        == 10
    )
    with pytest.raises(ValueError, match="Unsupported query fields"):
        RadientRequest.model_validate(
            {"operation": "org_skills.list", "tenant_id": "t-1", "query": {"page": 1}}
        )
    with pytest.raises(ValueError, match="Unsupported query fields"):
        RadientRequest.model_validate(
            {"operation": "agents.revisions", "agent_id": "ag-1", "query": {"archived": "true"}}
        )
    with pytest.raises(ValueError, match="Invalid archived filter"):
        RadientRequest.model_validate({"operation": "agents.list", "query": {"archived": "yes"}})
    # `visibility` stays uncaller-supplied for the org agent list.
    with pytest.raises(ValueError, match="Unsupported query fields"):
        RadientRequest.model_validate(
            {"operation": "org_agents.list", "tenant_id": "t-1", "query": {"visibility": "org"}}
        )


@pytest.mark.parametrize(
    ("operation", "envelope", "expected"),
    [
        ("agents.archive", {"code": "archive_required"}, "archive_required"),
        ("agents.rollback", {"code": "item_archived"}, "item_archived"),
        ("agents.rollback", {"code": "already_current_revision"}, "already_current_revision"),
        ("agents.rollback", {"code": "precondition_required"}, "precondition_required"),
        ("agents.rollback", {"code": "remote-revision-changed"}, "remote-revision-changed"),
        ("agents.rollback", {"code": "unsupported-precondition"}, "unsupported-precondition"),
        ("agents.revisions", {"code": "revision_not_found"}, "revision_not_found"),
        ("skills.rollback", {"code": "revision_bundle_unavailable"}, "revision_bundle_unavailable"),
        ("teams.rollback", {"code": "not_owner"}, "not_owner"),
        ("teams.rollback", {"code": "name_taken"}, "name_taken"),
        ("skills.restore", {"code": "name_reserved_builtin"}, "name_reserved_builtin"),
        ("agents.delete", {"code": "archive_required"}, "archive_required"),
        # Org history ops carry history codes AND the membership vocabulary.
        ("org_agents.delete", {"code": "archive_required"}, "archive_required"),
        ("org_skills.rollback", {"code": "item_archived"}, "item_archived"),
        ("org_skills.rollback", {"code": "insufficient_role"}, "insufficient_role"),
        ("org_skills.revisions", {"code": "not_a_member"}, "not_a_member"),
        # Non-history ops never claim the history codes.
        ("agents.like", {"code": "item_archived"}, None),
        ("agents.list", {"code": "archive_required"}, None),
        ("org_agents.list", {"code": "archive_required"}, None),
    ],
)
def test_history_refusal_codes_are_carried(
    operation: str, envelope: object, expected: str | None
) -> None:
    assert _org_refusal_code(operation, envelope) == expected


@pytest.mark.asyncio
async def test_history_refusal_keeps_status_code_and_details() -> None:
    class Response:
        status_code = 412

        async def aiter_bytes(self):
            yield json.dumps(
                {
                    "error": "stale revision",
                    "code": "remote-revision-changed",
                    "details": {"current_revision": 4},
                }
            ).encode()

    failure = await _upstream_refusal_for("agents.rollback", Response(), "token")
    assert failure.status_code == 412
    detail: dict[str, Any] = failure.detail  # type: ignore[assignment]
    assert detail["code"] == "remote-revision-changed"
    assert detail["text"] == "This item changed elsewhere; refresh and try again"
    assert detail["details"]["current_revision"] == 4
    assert detail["details"]["upstream_status"] == 412


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "status", "code"),
    [
        ("agents.archive", 409, "item_archived"),
        ("org_agents.delete", 409, "archive_required"),
        ("skills.revisions", 404, "revision_not_found"),
        ("org_skills.rollback", 403, "not_owner"),
    ],
)
async def test_history_refusals_are_not_credential_refusals(
    operation: str, status: int, code: str
) -> None:
    class Response:
        status_code = status

        async def aiter_bytes(self):
            yield json.dumps({"error": "refused", "code": code}).encode()

    failure = await _upstream_refusal_for(operation, Response(), "token")
    assert failure.status_code == status
    assert _code(failure) == code
    assert _code(failure) != "radient_credential_refused"
