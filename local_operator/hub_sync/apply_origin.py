"""Who started a hub apply: the trigger a hub-applied team edit records.

WHY. A hub apply that ADDS a role to a team leaves every session bound to that
team refusing until a manual ``/team`` (``network/move_team.py``). The operator
decided (ask a-02ff, 2026-12-10): "Any active subscription counts" -- an
update applied from a link whose subscription is active is consent to the
roster addition. That holds only for the paths the subscription actually
drives or the operator drives by hand, so each entry point names itself here
and ``hub_sync.service._write_team`` copies it into the edit journal.

TRIGGERS. ``runner`` (the subscription runner's unattended tick),
``desktop_hub`` and ``cli`` (operator surfaces), ``cli-agent`` (an agent shell, which never
counts), and ``org_pull`` (an ``agent`` tool call, which counts only with the
host's ``authorized_by``
naming the subscription auto-policy or an answered operator ask; see
:func:`counts_as_consent`). An apply with no trigger set (any other caller,
including the agent tool's own ``sync`` arm) records ``None`` and never counts.

A ContextVar because the hub apply runs several layers below its entry point
(``apply_items`` -> ``apply_one`` -> ``_write_team``), often on a worker
thread: callers that offload with ``run_in_executor`` must set it INSIDE the
worker (:func:`run_as`), since an executor does not copy the context.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

RUNNER = "runner"
DESKTOP_HUB = "desktop_hub"
CLI = "cli"
CLI_AGENT = "cli-agent"
ORG_PULL = "org_pull"

# i18n: ignore model-facing diagnostic emitted only for calls from an agent shell
AGENT_SUBSCRIPTION_REFUSAL = (
    "Hub subscriptions cannot be established or changed from an agent shell. "
    "Ask the operator to run this command themselves."
)

#: Triggers that are the subscription itself or a human operator's surface.
OPERATOR_TRIGGERS: frozenset[str] = frozenset({RUNNER, DESKTOP_HUB, CLI})

#: ``authorized_by`` prefixes the host's ``hub_pull`` consent ladder
#: (``Session._authorize_hub_pull``) returns for an org pull: the standing
#: subscription auto-policy, or a consent ask a person answered. The generic
#: durable-write ladder's ``owner-prompt:`` (an agent reading the owner's
#: words) and ``local-agent:`` are deliberately absent.
ORG_PULL_AUTHORITIES: tuple[str, ...] = ("auto-policy:hub_pull:", "ask:")


@dataclass(frozen=True)
class ApplyOrigin:
    trigger: str
    authorized_by: str | None = None


_ORIGIN: ContextVar[ApplyOrigin | None] = ContextVar("hub_apply_origin", default=None)


def current() -> ApplyOrigin | None:
    return _ORIGIN.get()


def cli_trigger() -> str:
    """A CLI apply is not an operator decision when launched by an agent."""
    from local_operator.agent_shell import in_agent_shell

    return CLI_AGENT if in_agent_shell() else CLI


def is_agent_cli() -> bool:
    """Only a CLI entry point can set this; host-authorized tools are separate."""
    origin = current()
    return origin is not None and origin.trigger == CLI_AGENT


@contextmanager
def applying_as(trigger: str, authorized_by: Any = None) -> Iterator[None]:
    """Name the entry point for every hub apply inside this block."""
    token = _ORIGIN.set(
        ApplyOrigin(trigger, str(authorized_by) if authorized_by is not None else None)
    )
    try:
        yield
    finally:
        _ORIGIN.reset(token)


def run_as(trigger: str, authorized_by: Any, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """``fn(*args, **kwargs)`` under :func:`applying_as` (for executor offloads)."""
    with applying_as(trigger, authorized_by):
        return fn(*args, **kwargs)


def team_subscription(config_dir: Path, team_id: str) -> dict[str, Any] | None:
    """The team's hub link and whether its subscription is active NOW, or None.

    None when the team has no CONFIRMED link: no baseline record, or a legacy
    record without an identity (no ``link_id`` to hold a policy). ``subscribed``
    is the link's effective inbound policy exactly as the runner reads it: an
    explicitly stored ``hub.links.<link_id>`` entry, else the kind's creation
    default (``hub.auto_update.teams``, on unless switched off). A config that
    cannot be read right now is NOT subscribed (fail closed: the caller refuses
    and the operator re-attaches). The writer (``_write_team``) and the reader
    (``network/move_team.py``) both call this, so "active" means one thing.
    """
    from local_operator.config import read_config_values
    from local_operator.hub_sync import provenance as prov
    from local_operator.hub_sync.identity import LinkError
    from local_operator.hub_sync.policies import read_policy

    try:
        record = prov.read_baseline(Path(config_dir), "team", team_id)
    except (prov.BaselineError, OSError, ValueError):
        return None
    identity = record.identity if record is not None else None
    if identity is None or identity.kind != "team" or identity.local_id != team_id:
        return None
    subscribed, revision = False, None
    values = read_config_values(Path(config_dir))
    if values is not None:
        try:
            snapshot = read_policy(values, identity)
        except LinkError:
            pass
        else:
            subscribed, revision = snapshot.policy.subscribe is True, snapshot.revision
    return {
        "link_id": identity.link_id,
        "hub_source": identity.hub_source,
        "visibility": identity.visibility,
        "tenant_id": identity.tenant_id,
        "hub_id": identity.hub_id,
        "subscribed": subscribed,
        "policy_revision": revision,
    }


def counts_as_consent(trigger: Any, authorized_by: Any) -> bool:
    """Whether a recorded trigger is the subscription or the operator acting.

    Read back from the journal by ``network/move_team.py``; the values are
    plain strings there, so anything unexpected is simply not consent.
    """
    if trigger in OPERATOR_TRIGGERS:
        return True
    return (
        trigger == ORG_PULL
        and isinstance(authorized_by, str)
        and any(
            authorized_by.startswith(prefix) and len(authorized_by) > len(prefix)
            for prefix in ORG_PULL_AUTHORITIES
        )
    )
