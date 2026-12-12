#!/usr/bin/env python3
"""Run ONE evaluation episode end to end and print its outcome as JSON.

This is an OPERATOR SCRIPT, not a CLI or TUI surface: it exists so the paid
OSWorld proof and the pilot can drive a real episode -- real spawned worker,
real provider-backed model client, real credential store, real sealed bundle
-- from one command line with every input pinned on it. It deliberately
imports nothing from ``local_operator.session`` or the TUI; the runner's
isolation rule (``runner/test_isolation.py``) is what makes a bundle
reproducible from its inputs, and this script must not undo that by pulling
the operator's live session configuration into the episode.

Inputs, all explicit:

* ``--selector <json>`` -- the ``AdapterSelector`` (exact wheel, interpreter,
  workspace and digests). Computed per the adapter README, never guessed.
* ``--task-id`` -- one task in the workspace's ``tasks/``.
* ``--route provider/model`` -- the model route the episode is pinned to.
  ``fallback_policy`` is ``forbid``: a provider outage fails the episode as a
  provider error rather than silently serving a different model.
* ``--run-root`` -- ONE durable directory under which ``evidence/``,
  ``artifacts/`` and ``rescue/`` are created. It MUST NOT be under ``/tmp``
  (``runner.durable_root``): a purge of ``/private/tmp`` mid-run destroyed a
  previous paid pilot's outputs and left an instance running with no
  descriptor naming it.
* ``--secret-env NAME`` (repeatable) -- the names of environment variables
  holding secrets the task needs. These are read from THIS process's
  environment by an explicit ``EnvSecretResolver``; a name not listed here is
  never reachable, however it is spelled. Anything not listed is resolved
  from the credential store (``CredentialStoreResolver``), the same store the
  model client is built from.
* ``--infra [purpose:]NAME=VALUE`` (repeatable) -- non-secret infra values
  (``AWS_REGION``, ``AWS_SUBNET_ID``, ...) default to ``--infra-purpose``;
  a per-value purpose permits compute and simulator inputs in one episode.
* Reply-arm budget and step caps (``--max-steps``, ``--max-usd``,
  ``--max-wall-s``, ``--max-cycle-usd``). ``--max-usd-at`` scales the
  USD figure from another route's prices, never downward.
* Session-arm limits: ``--max-steps`` bounds decision groups and optional
  ``--session-wall-s`` bounds the turn. Provider and per-cycle spend figures
  are accepted for reference, not enforced; observed usage is still reported.
  ``--max-wall-s`` supplies the lease and frontend wait basis, not the turn timer.

Output: the ``EpisodeOutcome`` as a JSON object on stdout, plus
``bundle_root``. Exit status is 0 whenever the outcome carries a score whose
status is ``scored``, whatever the episode status (a scored ``truncated`` or
``agent_stop`` run is a result, not a failure); an unscored or failed outcome
(``failed``, ``cancelled``, ``abandoned``, ``abandonment_failed``,
``failed_pre_bundle``, an owner lost unverified) exits 1, and a missing
secret (which fails BEFORE any allocation) exits 2 with the secret's NAME --
never a value -- on stderr.

The exact command the paid proof runs is in the adapter README under
"Running one episode".
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Sequence, cast, get_args

from local_operator.evaluation.adapters.api import (
    AdapterSelector,
    InfraPurpose,
    ResolvedSecret,
    ScopedInfraValue,
    SecretRef,
)
from local_operator.evaluation.adapters.supervisor import AdapterSupervisor
from local_operator.evaluation.completion_verifier import CompletionVerifierConfig
from local_operator.evaluation.evidence.models import RouteIdentity
from local_operator.evaluation.receipts import (
    BUDGET_RESOURCES,
    BudgetAuthorization,
    CappedAllowance,
    ComputeRequirement,
    DependencyPlan,
    RedactionSet,
    ResourceAmount,
    UncappedAllowance,
    record_preflight,
    reserve_budget,
    seal_preflight,
)
from local_operator.evaluation.runner.durable_root import (
    VolatileRootError,
    refuse_volatile_root,
)
from local_operator.evaluation.runner.episode import (
    DISCLOSED_INFRA_METADATA_KEYS,
    EpisodeConfig,
    EpisodeOutcome,
    EpisodeRunner,
    EpisodeSpec,
)
from local_operator.evaluation.runner.route_ids import MAX_IDENTIFIER, fold_model_id
from local_operator.evaluation.runner.secrets import (
    EnvSecretResolver,
    MissingSecret,
    SecretResolver,
)
from local_operator.launchd import JobObservation, JobState
from local_operator.update import BuildStamp

if TYPE_CHECKING:
    from local_operator.owned_process import OwnershipGuarantee
    from local_operator.session.spec import SessionRoots

EXIT_OK = 0
EXIT_EPISODE = 1
EXIT_PREFLIGHT = 2


# The outcome statuses whose scored episode is a valid benchmark datum.
# ``truncated`` / ``agent_stop`` are session-arm endings (the step cap or the
# agent ending its turn without finishing); ``completed`` is both arms' clean
# close-out. ``failed`` and ``cancelled`` are deliberately absent: the reply arm
# marks a scored run ``failed`` when its cleanup leaked a resource
# (``rescue_required``) and the session arm marks a bridge-wedged run ``failed``
# even when its scorer succeeded -- both still carry a ``scored`` score, and
# both must stay a process failure.
_EXIT_OK_STATUSES = frozenset({"completed", "truncated", "agent_stop"})


def _episode_exit_code(status: Any, score: Any) -> int:
    """``EXIT_OK`` only for a scored episode that ENDED cleanly.

    A scored ``truncated`` or ``agent_stop`` episode is a valid benchmark
    datum, not a process failure: exiting 1 for it put every capped run
    under launchd's "last exit code 1" beside genuine infrastructure deaths,
    so the exit code could not tell them apart. But a score alone is not
    enough: a ``failed`` (leaked cleanup, wedged bridge) or ``cancelled``
    outcome can still carry one, and exiting 0 for it would hide exactly the
    deaths the exit code exists to surface. So both must hold: the outcome
    ``status`` is in ``_EXIT_OK_STATUSES`` AND the score's status is
    ``scored``. ``score`` is the typed ``ScoreArtifact`` or its JSON dump (the
    owner frontend reads the sealed ``outcome.json``); ``status`` is the
    outcome's own status string from either source.
    """

    scored = score.get("status") if isinstance(score, dict) else getattr(score, "status", None)
    return EXIT_OK if scored == "scored" and status in _EXIT_OK_STATUSES else EXIT_EPISODE


# The harness identity this script seals into a manifest is read from the
# INSTALL that is executing, never from a file beside the script: see
# ``_harness_version`` for the measurement that made that a rule.
UNKNOWN_HARNESS_VERSION = "0.0.0"

# Slack between the wall budget and the cloud lease. Mirrors the provider's own
# TTL_SLACK_SECONDS: the lease must outlast the wall by enough to cover boot,
# scoring and cleanup, so an episode that runs its full budget still gets torn
# down deliberately rather than reclaimed underneath itself.
_LEASE_SLACK_SECONDS = 900
_FLEET_INFRA_NAMES = frozenset(
    {"OSWORLD_RUN_ID", "OSWORLD_INSTANCE_HOURS", "OSWORLD_FLEET_LEDGER", "OSWORLD_GP3_TRIAL_MIBPS"}
)
_ACTION_SETTLE_POLICY_NAME = "OSWORLD_ACTION_SETTLE_POLICY"
_DEFAULT_ACTION_SETTLE_POLICY = "throughput"
# The paper settle, in seconds: exactly the apparatus pause the AWS provider
# applies after each guest execute (``providers.base.DEFAULT_ACTION_DELAY_S`` in
# the adapter distribution). This script is the harness side and runs with the
# adapter NOT installed -- ``scripts/osworld_tag_audit.py`` documents that the
# harness does not install it -- so the value is mirrored here rather than
# imported, and BOTH the funded execute deadline and the sealed manifest derive
# from this one name. The mirror is bound by the provider's own default in
# ``tests/unit/evaluation/runner/test_run_episode_infra.py``, so the manifest
# cannot go on claiming a settle the provider stopped sleeping.
_ACTION_SETTLE_SECONDS = 3.0
# Diagnostic prefixes (``_diagnostic`` renders ``<TypeName>: ...``) that mean
# a secret stopped the run before allocation; both are name-only by contract.
# The resolution budget's timeout joined 2026-10-17: it, too, stops a run
# BEFORE any allocation, and the script's contract says those exit 2. The
# diagnostic prefix is the exception class name (runner.episode._diagnostic).
_SECRET_DIAGNOSTICS = ("MissingSecret:", "UnusableSecret:", "SecretResolutionTimeout:")

# Names the OSWorld adapter (and any adapter following its contract) declares
# as secrets when it is asked ``inspect_requirements``. The runner resolves
# exactly ``spec.secret_refs``; this script needs to KNOW the refs before it
# builds the spec, and the only honest way is to ask for them on the command
# line (``--secret``). The default covers the AWS provider so the paid proof's
# command line stays short.
_DEFAULT_SECRET_REFS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")


class _LayeredResolver:
    """Env-listed names from the process environment, everything else from the store.

    Two resolvers rather than one mapping so the boundary is visible: a name
    is EITHER on ``--secret-env`` (and read from this process) OR resolved
    from the credential store. Nothing here reads ``os.environ`` for a name
    the operator did not list.
    """

    def __init__(self, env_names: Sequence[str], store: SecretResolver | None) -> None:
        self._env_names = frozenset(env_names)
        self._env = EnvSecretResolver({name: os.environ.get(name, "") for name in env_names})
        self._store = store

    def resolve(self, names: Sequence[str]) -> tuple[ResolvedSecret, ...]:
        # THE STORE CALLS ARE BATCHED, and that is a BOUND as much as a saving:
        # the store resolver's budget is per ``resolve()`` invocation, and the
        # per-name loop this replaces made one single-name call per ref -- each
        # of whose deadline checks saw ~0 elapsed -- so an 18-ref boot against
        # a broker that accepts and never answers (10 s each,
        # ``REQUEST_TIMEOUT_S``) spent ~180 s with the budget never firing
        # (review MAJOR-1, 2026-10-17). One store call per layered resolve keeps
        # the budget's unit aligned with the boot it protects.
        resolved: list[ResolvedSecret] = []
        by_name: dict[str, ResolvedSecret] | None = None
        for name in names:
            if name in self._env_names:
                resolved.extend(self._env.resolve([name]))
            elif self._store is not None:
                if by_name is None:
                    # Batched lazily at the FIRST store-bound ref so ordering
                    # is preserved where it was observable: env-side refusals
                    # still raise at their own position, and the store's own
                    # MissingSecret still names the first missing store ref.
                    # De-duplicated for the call; emitted per occurrence below.
                    ordered = list(dict.fromkeys(n for n in names if n not in self._env_names))
                    by_name = {secret.name: secret for secret in self._store.resolve(ordered)}
                resolved.append(by_name[name])
            else:
                raise MissingSecret(name)
        return tuple(resolved)


def _parse_route(value: str, *, flag: str = "--route") -> tuple[str, str]:
    provider, sep, model = value.partition("/")
    if not sep or not provider or not model:
        raise argparse.ArgumentTypeError(f"{flag} must be <provider>/<model-id>")
    return provider, model


def _route_identity(provider: str, model: str) -> RouteIdentity:
    """The sealed route. ``model_id`` is the LOSSLESS fold of the provider's id.

    ``StrictIdentifier`` forbids ``/``, which every OpenRouter id carries.
    ``route_ids.fold_model_id`` is reversible (``unfold_model_id``), so the
    sealed identity still means exactly one model -- comparability depends
    on that -- and ``run`` also records the raw id in the manifest metadata
    (``route_model_id``) so nobody has to decode by hand.
    """

    folded = fold_model_id(model)
    route_id = f"{provider}:{folded}"
    if len(route_id) > MAX_IDENTIFIER:
        # ``fold_model_id`` bounds the folded id alone; the composite route id
        # shares the same 128-character StrictIdentifier cap.
        raise SystemExit(
            f"route {provider}/{model} folds to a {len(route_id)}-character route id; "
            f"the limit is {MAX_IDENTIFIER}"
        )
    return RouteIdentity(provider_id=provider, route_id=route_id, model_id=folded)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _harness_identity() -> BuildStamp:
    """The executing install's comparable build token (version plus git ref).

    One call, two fields, one definition of "the build": read fresh from the
    install this process is running -- the same token ``lop --version`` and a
    runtime's own boot sample are stamped from -- so the harness version, the
    git revision and anything else recorded from it cannot disagree about which
    build produced a bundle.
    """

    from local_operator import update

    return update.installed_build()


def _harness_version() -> str:
    """The version of the harness install that is EXECUTING this episode.

    NOT a file beside this script. Until this changed, the recorded version came
    from ``<script dir>/../pyproject.toml`` whenever one was there, on the
    argument that a checkout is more current than install metadata. Measured,
    that argument is wrong in the direction that matters: the paid campaign ran
    the interpreter of a COPY of this tree (a venv with the 0.61.11 wheel
    installed, ``pyproject.toml`` untouched at the last released version), and
    every sealed bundle it produced declared ``0.61.9`` -- the working tree the
    script happened to be sitting in, which is not the code that ran. Evidence
    whose declared harness version is not the build that produced it cannot be
    compared to anything.

    So the source of truth is the running install's own metadata, resolved by
    ``local_operator.update.installed_version``: that function answers "what is
    the install this interpreter is running", including the one case where a
    checkout IS the install (an editable install proven through PEP 610
    ``direct_url.json``, whose ``dist-info`` version is a snapshot of an earlier
    state). Nothing here reads a working-tree file, so a stray checkout next to
    the script cannot answer for the build.

    ``0.0.0`` when this interpreter has no install of the harness at all (a bare
    ``PYTHONPATH`` checkout): the manifest needs an identifier, and a fabricated
    version would be worse than an obviously absent one.
    """

    return _harness_identity().version or UNKNOWN_HARNESS_VERSION


def _harness_git_revision() -> str:
    """The git ref the executing install records, hashed, or its version's.

    THE OTHER IDENTITY THAT WAS READ FROM THE CHECKOUT, and mislabelled the same
    way: a 40-hex SHA from ``git -C <script dir>/.. rev-parse HEAD`` is the tree
    the SCRIPT sits in, which is not necessarily the tree that is running -- in
    the paid campaign it was the shared checkout while the build was a venv copy
    of it, so the sealed revision described code that never executed.

    Now the ref comes from the install's own record (``.lop-source``, what
    ``lop-update`` and a PyPI upgrade write into the install root) through the
    same ``installed_build`` call the version uses. An install with no recorded
    ref -- a wheel built elsewhere, an editable checkout -- falls back to the
    digest of its version: it cannot name a commit that was never recorded, and
    must not pretend to.

    64 hex either way: the manifest field is a ``Digest``, and hashing keeps it
    the same shape whether or not a commit was available.
    """

    stamp = _harness_identity()
    return _digest(stamp.source_ref or stamp.version or UNKNOWN_HARNESS_VERSION)


def _task_digest(selector: AdapterSelector, task_id: str) -> str:
    """The task's own bytes, hashed: what the manifest pins as ``task_digest``."""

    path = Path(selector.workspace) / "tasks" / f"{task_id}.py"
    if not path.is_file():
        raise SystemExit(f"task {task_id!r} is not in the workspace: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _budget(
    episode_id: str,
    *,
    max_usd_micros: int,
    max_wall_ms: int,
    max_steps: int,
    session_arm: bool = False,
    enforce_recorded_spend: bool = False,
) -> BudgetAuthorization:
    """Authorize only limits that the chosen arm actually enforces."""

    now_ms = int(time.time() * 1000)
    # Session does not use the reply runner's dispatch account. Its timer
    # bounds the turn, not episode wall time, and decision groups are not
    # guest actions or provider model cycles. Keep reporting and reservations
    # for every resource without minting a false cap for any of them -- only
    # capping ``provider_usd_micros`` when ``--enforce-recorded-spend`` opts
    # into logical-request spend admission.
    if session_arm:
        capped: dict[str, int] = (
            {"provider_usd_micros": max_usd_micros} if enforce_recorded_spend else {}
        )
    else:
        capped = {
            "provider_usd_micros": max_usd_micros,
            "wall_milliseconds": max_wall_ms,
            "guest_actions": max_steps * 8,
            "model_cycles": max_steps * 2,
        }
    allowances: list[Any] = []
    for resource in BUDGET_RESOURCES:
        if resource in capped:
            allowances.append(
                CappedAllowance(resource=resource, value=capped[resource], reporting="required")
            )
        else:
            allowances.append(
                UncappedAllowance(
                    resource=resource,
                    reason="reported, not capped, by scripts/run_episode.py",
                    authorized_by="run_episode",
                    authorized_at_ms=now_ms,
                    reporting="required",
                )
            )
    return BudgetAuthorization(episode_id=episode_id, allowances=tuple(allowances))


#: Providers whose own PUBLIC price listing the cap's basis may be read from.
#:
#: The basis arithmetic needs the prices the provider will bill, not a mirror's
#: copy of them: measured 2026-09-26, the harness's ranked price chain (which
#: prefers models.dev) served ``0.30/1.20`` USD-per-Mtok for a route the
#: campaign runs, while the provider's OWN listing quoted ``0.035/0.29`` for
#: the same id -- ~8.6x on input. One unverified source was enough to size a
#: budget wrong, so the basis reads the provider's listing through the same
#: discovery machinery the picker uses, keylessly and into an isolated cache
#: (``_fresh_basis_prices``), and anything outside this set refuses at
#: preflight rather than sizing from a number nobody checked.
_PRICE_BASIS_PROVIDERS = frozenset({"openrouter"})

#: Bound on the one price-listing GET a scaled cap may make at preflight.
_PRICE_BASIS_FETCH_TIMEOUT_S = 60.0


# NOTE, deliberately not a dataclass: this module is loaded by spec-loader
# callers that exec it WITHOUT registering it in ``sys.modules`` (see
# tests/unit/evaluation/adapters/osworld/test_run_episode_script.py), and with
# ``from __future__ import annotations`` a dataclass resolves its field types
# through ``sys.modules[cls.__module__]`` at class creation -- which raises
# ``AttributeError: 'NoneType' object has no attribute '__dict__'`` under
# exactly that loader (measured). A NamedTuple records the same typed fields
# without that lookup.
class _UsdCapScale(NamedTuple):
    """The per-episode USD allowance and how it was derived.

    ``configured_micros`` is the operator's ``--max-usd`` figure verbatim;
    ``effective_micros`` is what the budget enforces. ``basis`` is the route
    the figure was stated at (``--max-usd-at``), or ``None`` when the figure
    is used as stated, and ``factor`` is ``effective / configured``. The two
    indexes are the published-rate sums the factor was computed from (input +
    output, USD per million tokens), recorded so a reader can re-derive the
    arithmetic from the bundle alone.
    """

    configured_micros: int
    effective_micros: int
    factor: float
    basis: str | None
    route_price_usd_per_mtok: float | None = None
    basis_price_usd_per_mtok: float | None = None


def _fresh_basis_prices(ids: Sequence[str]) -> dict[str, float]:
    """Input+output USD-per-Mtok for each id, from the provider's live listing.

    ONE fetch through the picker's own discovery machinery (keyless, bounded),
    into a TemporaryDirectory: deliberately NOT the shared catalogue cache,
    whose capture may lag a provider price change and whose refresh would be a
    side effect on state this process does not own. Rows the listing does not
    price are simply absent from the result; the caller decides what that
    means. Raises on a failed fetch so the caller can refuse at preflight.
    """
    from local_operator.model.prices import openrouter_rows

    with tempfile.TemporaryDirectory(prefix="lop-usd-basis-") as scratch:
        rows = openrouter_rows(
            timeout=_PRICE_BASIS_FETCH_TIMEOUT_S, ttl_s=0.0, cache_dir=Path(scratch)
        )
    prices: dict[str, float] = {}
    for row in rows:
        if row.id in ids:
            prices[row.id] = float(row.input_price) + float(row.output_price)
    return prices


def _scale_usd_cap(
    configured_micros: int,
    *,
    route: tuple[str, str],
    basis: tuple[str, str] | None,
) -> _UsdCapScale:
    """Scale the operator's USD figure from its stated price basis to the route.

    WHY THIS EXISTS. The per-episode USD cap is set FOR A MODEL, but the same
    figure was applied to every route: measured 2026-09-26, a $3.00 cap that a
    cheap route never came near (its full runs cost ~$0.29) truncated a
    ~24x-pricier route at 106 of its 500 protocol steps, and the sealed
    partial score read as a capability result when it was a budget artifact.
    A figure priced for one route class cannot bound an episode on another.

    THE RULE. The figure is read as "an episode budget at the basis route's
    prices" and rescaled by the routes' per-token price (input + output, USD
    per million, summed): ``effective = configured * max(1, px(route) /
    px(basis))``. The direction is one-way: the scaling can only RELAX the cap,
    never tighten it. A scaling that could shrink a cap would manufacture
    exactly the artifact this exists to remove (a cheap route inheriting a
    pricier route's figure), while a relaxation can only buy the steps the
    operator intended to fund; the configured figure remains the floor.

    THE BASIS IS STATED, never inferred: most invocations pass no basis at all
    and get the figure exactly as given (factor 1.0) -- no historical number
    changes without a caller asking for the scaling. When a basis IS given,
    both routes must price, from the provider's own live listing, or the run
    refuses at preflight rather than guessing: a silently unscaled cap is the
    original defect again. Every outcome lands in the manifest metadata
    (``_usd_cap_metadata``), so a reader can tell which bound applied and
    re-derive why.
    """
    if basis is None:
        return _UsdCapScale(configured_micros, configured_micros, 1.0, None)
    basis_label = f"{basis[0]}/{basis[1]}"
    if tuple(basis) == tuple(route):
        # Stated at the run's own route: nothing to rescale, but the basis is
        # still recorded so the bundle says the pairing was checked.
        return _UsdCapScale(configured_micros, configured_micros, 1.0, basis_label)
    for label, entry in (("--route", route), ("--max-usd-at", basis)):
        if entry[0] not in _PRICE_BASIS_PROVIDERS:
            raise ValueError(
                f"{label} provider {entry[0]!r} has no live public price listing wired "
                "for --max-usd-at; drop --max-usd-at to use the figure as stated"
            )
    try:
        prices = _fresh_basis_prices([route[1], basis[1]])
    except Exception as error:  # noqa: BLE001 - any fetch failure is preflight-fatal
        raise ValueError(
            f"could not read the live price listing for the --max-usd basis: {error}"
        ) from error
    missing = [model for model in (route[1], basis[1]) if model not in prices]
    if missing:
        raise ValueError(
            "the live price listing does not price "
            + ", ".join(repr(model) for model in missing)
            + "; drop --max-usd-at to use the figure as stated"
        )
    route_index = prices[route[1]]
    basis_index = prices[basis[1]]
    if route_index <= 0 or basis_index <= 0:
        raise ValueError(
            f"cannot scale --max-usd from unpriced rates ({route[1]}={route_index:g}, "
            f"{basis[1]}={basis_index:g} USD per Mtok, input+output); "
            "drop --max-usd-at to use the figure as stated"
        )
    factor = max(1.0, route_index / basis_index)
    return _UsdCapScale(
        configured_micros=configured_micros,
        effective_micros=int(round(configured_micros * factor)),
        factor=factor,
        basis=basis_label,
        route_price_usd_per_mtok=route_index,
        basis_price_usd_per_mtok=basis_index,
    )


def _usd_cap_metadata(cap: _UsdCapScale) -> dict[str, Any]:
    """The manifest fields that make a scaled cap legible from the bundle.

    Stamped for every run, scaled or not, so any bundle answers "which bound
    applied" without a reader having to know the defaults of the day: the
    effective figure is what the budget enforced, the configured figure and
    the basis are why, and the factor re-derives the arithmetic.

    Integers, not floats: portable metadata admits str/bool/int/list/map, and
    money-adjacent quantities are recorded as integers everywhere else here
    (micro-USD), so the factor is millionths of itself and the prices are
    micro-USD per million tokens.
    """
    metadata: dict[str, Any] = {
        "usd_cap_configured_micros": cap.configured_micros,
        "usd_cap_effective_micros": cap.effective_micros,
        "usd_cap_price_factor_micros": int(round(cap.factor * 1_000_000)),
        "usd_cap_at": cap.basis,
    }
    if cap.route_price_usd_per_mtok is not None:
        metadata["usd_cap_route_price_micros_per_mtok"] = int(
            round(cap.route_price_usd_per_mtok * 1_000_000)
        )
        metadata["usd_cap_basis_price_micros_per_mtok"] = int(
            round((cap.basis_price_usd_per_mtok or 0.0) * 1_000_000)
        )
    return metadata


def build_spec(
    *,
    episode_id: str,
    selector: AdapterSelector,
    task_id: str,
    route: RouteIdentity,
    benchmark_id: str,
    benchmark_release: str,
    secret_refs: Sequence[str],
    infra_values: Sequence[ScopedInfraValue],
    max_usd_micros: int,
    max_wall_ms: int,
    max_steps: int,
    metadata: dict[str, Any],
    session_budget: dict[str, int | float | None] | None = None,
    enforce_recorded_spend: bool = False,
) -> EpisodeSpec:
    """Pin everything the manifest identifies the run by.

    The dependency plan carries one compute requirement because the plan must
    be non-empty and the preflight must have a receipt per requirement; the
    adapter's own ``inspect_requirements`` is what actually gates secrets and
    infra, and the runner fails closed on those before allocation.
    """

    plan = DependencyPlan(
        release_id=benchmark_release,
        task_id=task_id,
        attempt_id=episode_id,
        requirements=(
            ComputeRequirement(
                requirement_id="compute",
                necessity="required",
                reportability="required",
                cpu_class="standard",
                memory_class="small",
                disk_bytes=0,
            ),
        ),
    )
    receipts = (record_preflight(plan, "compute", status="pass", duration_ms=0),)
    preflight = seal_preflight(plan, receipts, RedactionSet.from_resolved_values(()))
    budget = _budget(
        episode_id,
        max_usd_micros=max_usd_micros,
        max_wall_ms=max_wall_ms,
        max_steps=max_steps,
        session_arm=session_budget is not None,
        enforce_recorded_spend=enforce_recorded_spend,
    )
    budget_stamp = {"session_budget": session_budget} if session_budget is not None else {}
    reservation = reserve_budget(
        budget,
        "episode",
        [ResourceAmount(resource=resource, value=1) for resource in BUDGET_RESOURCES],
    )
    config_source = json.dumps(
        {
            "max_steps": max_steps,
            "max_usd_micros": max_usd_micros,
            "max_wall_ms": max_wall_ms,
            **budget_stamp,
            "route": route.model_dump(mode="json"),
            "selector": selector.model_dump(mode="json"),
        },
        sort_keys=True,
    )
    return EpisodeSpec(
        episode_id=episode_id,
        task_id=task_id,
        task_digest=_task_digest(selector, task_id),
        input_digest=selector.workspace_digest,
        benchmark_id=benchmark_id,
        benchmark_release=benchmark_release,
        environment_digest=selector.release_digest,
        environment_release=selector.version,
        config_digest=_digest(config_source),
        harness_version=_harness_version(),
        harness_git_revision=_harness_git_revision(),
        requested_route=route,
        dependency_plan=plan,
        budget=budget,
        preflight=preflight,
        reservations=(reservation,),
        fallback_policy="forbid",
        secret_refs=tuple(SecretRef(name=name) for name in secret_refs),
        infra_values=tuple(infra_values),
        metadata={**metadata, **budget_stamp},
    )


def build_config(
    run_root: Path,
    *,
    episode_id: str,
    max_steps: int,
    max_cycle_usd_micros: int | None,
    execution_overhead_seconds_per_action: float = 0.0,
    completion_gate: bool = True,
    premature_terminal_gate: bool = True,
    completion_verifier_rounds: int = 0,
) -> Any:
    """Roots under ONE durable directory; timeouts sized for a real worker.

    The rescue root is PER EPISODE (``<run-root>/rescue/<episode_id>``) so
    that ``<run-root>/rescue`` is a real inbox: ``sweep_rescue_root`` globs
    ``<root>/*/rescue.json``, and the README tells the operator to sweep the
    ``rescue/`` directory. Persisting one level up (``rescue/rescue.json``)
    made the documented sweep report ``[]`` over a live descriptor -- the
    leaked-instance scenario the sweep exists to catch.
    """

    refuse_volatile_root(run_root, label="run root")
    evidence = run_root / "evidence"
    artifacts = run_root / "artifacts"
    rescue = run_root / "rescue" / episode_id
    for path in (evidence, artifacts, rescue):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return EpisodeConfig(
        evidence_root=evidence,
        artifact_root=artifacts,
        rescue_root=rescue,
        max_steps=max_steps,
        execution_overhead_seconds_per_action=execution_overhead_seconds_per_action,
        # A real AWS allocation waits on instance readiness (up to 10 min in
        # the provider); the reset timeout must cover that or the runner
        # abandons an episode whose instance is still coming up.
        prepare_timeout=120.0,
        reset_timeout=900.0,
        step_timeout=180.0,
        # Scoring is the ONE call whose work scales with the episode: it grades
        # everything the run did. A measured 453-step OSWorld episode spent its
        # whole 300 s score budget (the fatal named request 478, which is the
        # parent-wire RPC id, NOT a judge-request count -- the adapter scores
        # in its own process), so the old 300 s value cut a COMPLETED 2.4 h
        # episode off at scoring and discarded it (task_005, 2026-10-19,
        # ``steps: 0``). A 500-step episode is 1.10x that work; 1800 s is ~5.4x
        # the projected 330 s. The only other time bound, ``--max-wall-s``
        # (default 18000 s), is a guest-side budget resource and owner lease,
        # not a deadline on this call. Do not lower this without re-measuring
        # a long episode's score duration.
        score_timeout=1800.0,
        cleanup_timeout=120.0,
        handshake_timeout=60.0,
        max_cycle_cost_micros=max_cycle_usd_micros,
        completion_gate=completion_gate,
        premature_terminal_gate=premature_terminal_gate,
        completion_verifier=CompletionVerifierConfig(rounds=completion_verifier_rounds),
    )


def _open_store(config_dir: Path | None) -> tuple[Any, Path]:
    """(auth_store, config root) exactly as the CLI builds them.

    ``cli._build_auth_stack`` is the reference: the config ROOT feeds
    ``AuthStore``. It used to be a ``CredentialManager`` carrying it, which PR2b
    deleted. Imported lazily so the script's import graph stays free of the
    application until a store is actually opened.
    """

    from local_operator.paths import config_dir as default_config_dir
    from local_operator.providers.auth_store import AuthStore

    root = config_dir or default_config_dir()
    return AuthStore(config_dir=root), root


def _validate_reasoning_effort(
    provider: str, model: str, effort: str, ladder: Sequence[str], *, session: bool = False
) -> None:
    # The ordinary runtime can clamp or drop unsupported levels. An explicit
    # run override must instead be refused before allocating a benchmark guest.
    if effort not in ladder:
        route = f"{provider}/{model}"
        if session:
            route = f"session route {route}"
        raise ValueError(  # i18n: ignore checkout-only evaluation diagnostic
            f"{route} does not accept reasoning effort {effort!r}; its ladder is "
            f"{', '.join(ladder) if ladder else '(none: this model has no effort ladder)'}"
        )


def _model_client(
    *,
    auth_store: Any,
    settings: dict[str, Any],
    provider: str,
    model: str,
    route: RouteIdentity,
    artifact_root: Path,
    episode_id: str,
    task_id: str,
    keep_recent_frames: int,
    reasoning_effort: str | None = None,
    action_binding: str = "legacy",
) -> Any:
    from local_operator.evaluation.runner.provider_client import (
        create_provider_model_client,
    )
    from local_operator.model.configure import build_model_spec

    model_spec = build_model_spec(provider, model)
    if reasoning_effort is not None:
        _validate_reasoning_effort(provider, model, reasoning_effort, model_spec.reasoning_efforts)
        # ModelSpec is mutable at runtime by design — this is the same field
        # ``/effort`` writes — so setting it here is the supported path.
        model_spec.reasoning_effort = reasoning_effort

    return create_provider_model_client(
        auth_store=auth_store,
        settings=settings,
        route=route,
        model_spec=model_spec,
        artifact_root=artifact_root,
        episode_id=episode_id,
        # The label this run wears in ``/analytics``. The task is what a human
        # recognises; the episode id stays the fallback inside the client.
        task_id=task_id,
        fallback_policy="forbid",
        keep_recent_frames=keep_recent_frames,
        action_binding=action_binding,
    )


def _outcome_json(outcome: EpisodeOutcome) -> dict[str, Any]:
    data = asdict(outcome)
    data["bundle_root"] = str(outcome.bundle_root) if outcome.bundle_root else None
    data["score"] = outcome.score.model_dump(mode="json") if outcome.score else None
    return data


def _parse_infra(values: Sequence[str], purpose: str) -> tuple[ScopedInfraValue, ...]:
    if purpose not in get_args(InfraPurpose):
        raise ValueError("--infra-purpose must be a supported infrastructure purpose")
    out: dict[str, ScopedInfraValue] = {}
    for item in values:
        scoped_name, sep, value = item.partition("=")
        scope, scope_sep, name = scoped_name.partition(":")
        if not scope_sep:
            scope, name = purpose, scoped_name
        try:
            if not sep:
                raise ValueError
            parsed = ScopedInfraValue.model_validate(
                {"name": name, "purpose": scope, "value": value}
            )
        except ValueError:
            # ValidationError includes the raw input, which can contain a
            # misplaced secret. CLI failures must never print that payload.
            raise ValueError(
                "--infra expects [purpose:]NAME=VALUE with a valid name, purpose and value"
            ) from None
        # Adapter lookups use NAME, not (purpose, NAME). Two differently scoped
        # values of the same name would otherwise depend on iteration order.
        if parsed.name in out and parsed != out[parsed.name]:
            raise ValueError("--infra has conflicting entries for the same name")
        out.setdefault(parsed.name, parsed)
    return tuple(out.values())


def _effective_action_settle_policy(infra_values: Sequence[ScopedInfraValue]) -> str:
    policy = next(
        (item.value for item in infra_values if item.name == _ACTION_SETTLE_POLICY_NAME),
        _DEFAULT_ACTION_SETTLE_POLICY,
    )
    if policy not in {"paper", "throughput"}:
        raise ValueError(
            f"unsupported {_ACTION_SETTLE_POLICY_NAME}; expected 'paper' or 'throughput'"
        )
    return policy


def _ensure_action_settle_policy(
    infra_values: tuple[ScopedInfraValue, ...], purpose: str
) -> tuple[ScopedInfraValue, ...]:
    if any(item.name == _ACTION_SETTLE_POLICY_NAME for item in infra_values):
        return infra_values
    return infra_values + (
        ScopedInfraValue(
            name=_ACTION_SETTLE_POLICY_NAME,
            value=_DEFAULT_ACTION_SETTLE_POLICY,
            # ``purpose`` arrives as the CLI string that ``_parse_infra`` has
            # already membership-checked against ``InfraPurpose``; the cast
            # states that existing check to the type checker rather than
            # repeating or weakening it.
            purpose=cast(InfraPurpose, purpose),
        ),
    )


def _infra_disclosure_metadata(
    infra: Sequence[ScopedInfraValue] | Sequence[str],
    purpose: str = "benchmark_compute",
) -> dict[str, Any]:
    """Manifest metadata disclosing infra overrides that change the apparatus.

    Driven by ``DISCLOSED_INFRA_METADATA_KEYS`` rather than by a list of names
    repeated here. That table is also what
    ``EpisodeRunner._refuse_undeclared_disclosed_infra`` gates on, and the two
    are halves of one guarantee: the gate makes "requested" honest, and the
    stamp is the only thing that records it. Hardcoding the names in both
    places let a value be stamped without a gate (a disclosure nothing checks)
    or gated without a stamp (a check nothing discloses), neither visible from
    either file alone. Deriving both from the shared mapping makes a
    half-added value impossible instead of merely unlikely.

    The keys record what was **requested** on the command line, not values read
    back from the adapter -- there is no channel for the latter, since
    ``ObservationPayload`` carries no metadata and neither ``PrepareResult``
    nor ``AckResult`` returns the resolved plan. Widening the wire to return it
    would be an ``ADAPTER_SCHEMA_VERSION`` bump, which breaks mixed-version
    interop in both directions (see the schema notes in ``adapters/api.py``)
    for a field only this script reads.

    "Requested" is only honest because the runner refuses the mismatch that
    would make it a lie: the episode fails before ``prepare`` when one of these
    values is supplied to an adapter build that does not declare it. Requested
    and applied can therefore differ only on a run that produced no bundle.

    The caller passes the normalized infra tuple also used by the episode
    spec, including its explicit settle policy. Derive the delay from that same
    selected value: a second override would permit the manifest to disagree
    with how the adapter actually paced actions.
    """

    if not infra or isinstance(infra[0], str):
        # Keep the helper convenient for legacy test/call sites. Parse their
        # original input first so malformed values still fail before defaults
        # can obscure the source of the error.
        infra_values = _ensure_action_settle_policy(
            _parse_infra(cast(Sequence[str], infra), purpose), purpose
        )
    else:
        infra_values = _ensure_action_settle_policy(
            cast(tuple[ScopedInfraValue, ...], infra), purpose
        )
    metadata: dict[str, Any] = {
        DISCLOSED_INFRA_METADATA_KEYS[item.name]: item.value
        for item in infra_values
        if item.name in DISCLOSED_INFRA_METADATA_KEYS
    }
    # Manifest metadata allows only portable JSON scalars, and floats are
    # excluded from that subset (see ``protocol.py``): the pacing code retains
    # the numeric 3.0 value separately, so this is the mapping's one int-valued
    # member and the annotation above is what lets it hold both types.
    metadata["osworld_action_settle_seconds"] = int(_ACTION_SETTLE_SECONDS)
    return metadata


def build_parser(*, internal_test_support: bool = False) -> argparse.ArgumentParser:
    """The CLI surface. ``internal_test_support`` adds the RIG-ONLY switches.

    Nothing reachable from a command line sets it (R3-S2): the offline rigs
    import this module and pass the kwarg, which is why no production flag
    exists for an unmanaged composition to be selected through.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--selector", required=True, type=Path, help="AdapterSelector JSON file")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--route", required=True, type=_parse_route, help="<provider>/<model>")
    parser.add_argument("--run-root", required=True, type=Path, help="durable; never /tmp")
    parser.add_argument("--benchmark-id", default="osworld-v2")
    parser.add_argument("--benchmark-release", default="osworld-v2-2026.08.08")
    parser.add_argument(
        "--episode-id",
        default=None,
        help="required for fleet runs; otherwise defaults to ep-<12 hex>",
    )
    parser.add_argument(
        "--secret",
        type=_parse_secret_ref_name,
        action="append",
        default=None,
        metavar="NAME",
        help=f"secret ref the task needs (repeatable; default {list(_DEFAULT_SECRET_REFS)})",
    )
    parser.add_argument(
        "--secret-env",
        type=_parse_secret_ref_name,
        action="append",
        default=[],
        metavar="NAME",
        help="read this secret from the process environment instead of the store",
    )
    parser.add_argument(
        "--infra",
        action="append",
        default=[],
        metavar="[purpose:]NAME=VALUE",
        help="Non-secret infrastructure input; optional purpose overrides --infra-purpose",
    )
    parser.add_argument(
        "--infra-ref",
        action="append",
        default=[],
        metavar="[purpose:]NAME=STORE_REF",
        help="resolve an infrastructure input from a sealed credential-store name "
        "inside the owner; values never ride managed-owner argv",
    )
    parser.add_argument("--infra-purpose", default="benchmark_compute")
    parser.add_argument("--config-dir", type=Path, default=None, help="lop config dir")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument(
        "--max-usd",
        type=float,
        default=0.50,
        help="provider spend cap for Reply; spend reference for Session unless "
        "--enforce-recorded-spend is set (see --max-usd-at for scaling)",
    )
    parser.add_argument(
        "--max-usd-at",
        type=functools.partial(_parse_route, flag="--max-usd-at"),
        default=None,
        metavar="PROVIDER/MODEL",
        help=(
            "the route whose prices the --max-usd figure is stated at; scales the Reply cap "
            "or Session reference to the run route's prices, never down. "
            "Default: use the figure as stated"
        ),
    )
    # OSWorld 2.0 bounds an episode by MODEL STEPS (500), not by time: the
    # upstream loop is `step_idx < max_steps` and no timeout decorator is
    # applied anywhere. A wall clock here is a runaway guard only, so it is
    # sized so the step budget always binds first. The previous 1800 s
    # default silently converted a 500-step budget into ~65-85 steps at
    # observed pace and truncated 9 of 30 episodes mid-work; see
    # docs/benchmarks/osworld_2/BUDGETS_AND_LATENCY.md.
    parser.add_argument("--max-wall-s", type=int, default=18000)
    parser.add_argument(
        "--max-cycle-usd",
        type=float,
        default=None,
        help="per-cycle spend cap for Reply; spend reference only for Session",
    )
    parser.add_argument("--keep-recent-frames", type=int, default=3)
    parser.add_argument(
        "--action-binding",
        choices=("legacy", "compact"),
        default="legacy",
        help="evaluation reply binding format; compact uses one validated batch-level ID",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="reasoning effort level for the decision model (e.g. high, max); "
        "omit to leave the model spec's own default. Published comparison "
        "numbers are produced at maximum effort, so a run meant to be read "
        "against them has to say so explicitly",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="never open the credential store: every secret must be on --secret-env "
        "and the model client is built without one (test/fake routes only)",
    )
    parser.add_argument(
        "--no-completion-gate",
        action="store_true",
        help="do not challenge the first `finish status=done` with a re-check of "
        "the end state: the episode ends on the first declaration, exactly as it "
        "did before the gate existed. This is a campaign's CONTROL ARM, not a "
        "preference -- it changes what the model is asked -- and the arm is "
        "stamped on the manifest either way",
    )
    parser.add_argument(
        "--no-premature-terminal-gate",
        action="store_true",
        help="do not challenge a `finish status=failed|infeasible` declared before "
        "any action has executed: the episode ends on that first declaration. A "
        "campaign's CONTROL ARM like --no-completion-gate, stamped on the manifest "
        "either way",
    )
    parser.add_argument(
        "--completion-verifier-rounds",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="session arm only: verify up to N `finish status=done` claims with an "
        "independent read-only verifier child before accepting them (a FAIL becomes "
        "the completion challenge, with its findings). 0 (default) is today's arm; a "
        "non-zero value is a different arm and is stamped on the manifest",
    )
    parser.add_argument(
        "--progress-guards",
        action="store_true",
        help="session arm only: stop the episode, as a scored truncation, when the "
        "runner's own no-progress guards fire (the same repeated-batch / no-change / "
        "ask-loop guards and thresholds the reply arm always runs). Off by default so "
        "existing session-arm runs stay comparable; stamped on the manifest either way",
    )
    parser.add_argument(
        "--enforce-recorded-spend",
        action="store_true",
        help="session arm only: enforce --max-usd (scaled by --max-usd-at when given) "
        "via fail-closed logical-request admission against recorded spend; off by default "
        "so existing session-arm runs stay comparable",
    )
    parser.add_argument(
        "--model-client",
        default="provider",
        choices=("provider", "scripted-finish"),
        help="'scripted-finish' issues one finish action with no provider "
        "(for proving the script against a fake adapter; never for a result)",
    )
    parser.add_argument(
        "--engagement",
        default="reply",
        choices=("reply", "session"),
        help=(
            "'reply' (default) is the reply-channel arm: one decision per model call "
            "through the projected action tool. 'session' is the pilot session arm: the "
            "episode runs as one sdk.open_session turn whose actions arrive as calls to "
            "a session-scoped MCP server, so the model drives the full harness surface. "
            "The session arm writes a PILOT record, not the sealed-bundle format, and "
            "is not comparable to reply-arm results"
        ),
    )
    parser.add_argument(
        "--session-route",
        type=functools.partial(_parse_route, flag="--session-route"),
        default=None,
        metavar="PROVIDER/MODEL",
        help=(
            "the model the SESSION runs on; default: the episode --route. "
            "'test/mock' drives the plumbing deterministically with the mock provider"
        ),
    )
    parser.add_argument(
        "--session-wall-s",
        type=float,
        default=None,
        help=(
            "wall bound for the session arm's turn; past it the driving process calls "
            "abort() so the episode ends through the normal stop path. Default: none"
        ),
    )
    parser.add_argument(
        "--owned-host",
        action="store_true",
        help=(
            "INTERNAL: run as the managed owner. Requires a VERIFIED lease (identity "
            "and pid/birth are checked before anything is prepared); a forged flag "
            "is refused, never admitted"
        ),
    )
    # THE RIG-ONLY SURFACE IS NOT A PUBLIC SWITCH (R3-S2). ``--in-process-host``
    # and ``--owner-backend detached`` skip the managed owner entirely, so a
    # real invocation could take the old unsupervised mode; they exist ONLY on
    # the parser the internal test entry builds. Production parsing rejects
    # them, so no command line can reach an unmanaged shape through this
    # script. The default keeps ``args.in_process_host`` defined either way.
    parser.set_defaults(in_process_host=False)
    if internal_test_support:
        parser.add_argument(
            "--in-process-host",
            action="store_true",
            help=(
                "INTERNAL TEST SUPPORT: run the session episode in THIS process, "
                "where the test owns the lifetime (see session_arm_rig). Never for a "
                "paid run -- the foreground loop's exit cancels the episode's "
                "canonical cleanup"
            ),
        )
    parser.add_argument(
        "--owner-backend",
        choices=("auto", "launchd", "detached") if internal_test_support else ("auto", "launchd"),
        default="auto",
        help=(
            "managed-owner backend: 'auto' is launchd on macOS; anywhere without a "
            "proven supervisor the frontend refuses before prepare"
        ),
    )
    parser.add_argument(
        "--owner-startup-timeout-s",
        type=float,
        default=60.0,
        help="how long the frontend waits for the owner's admission status",
    )
    parser.add_argument(
        "--frontend-wait-s",
        type=float,
        default=None,
        help=(
            "how long the frontend waits for a terminal owner status; default is "
            "--max-wall-s plus a close-out grace. On expiry it exits "
            "failed_provisional and the owner keeps running; leaving early is always "
            "safe (detaching never stops the owner)"
        ),
    )
    return parser


def _can_challenge_completion(client: Any) -> bool:
    """Whether this model client can re-present the end state for the gate.

    A SEPARATE function rather than an inline ``isinstance``, for a naming
    reason and a typing one. The naming reason: the driver refuses a run it
    cannot gate, so the capability deserves a name that reads at the call site.
    The typing reason: pyright NARROWS the variable an ``isinstance`` is given,
    so a client that is both an ``EpisodeModelClient`` and a
    ``CompletionChallenger`` -- which every shipped client is -- would be
    narrowed to the latter and then rejected by the ``EpisodeRunner(model=...)``
    call below it. Here the narrowing stays inside this function.
    """

    from local_operator.evaluation.runner.model import CompletionChallenger

    return isinstance(client, CompletionChallenger)


class _ScriptedFinish:
    """A model that finishes on its first turn; for exercising the script only.

    It reports the REQUESTED route as served so the bundle seals comparable;
    it never calls a provider, so a run with it is a proof of the plumbing
    (spawn, secrets, frames, seal) and never a benchmark result.
    """

    def __init__(self, route: RouteIdentity) -> None:
        self._route = route

    async def decide(self, observation: Any, history: Sequence[Any], *, action_surface: Any) -> Any:
        from local_operator.evaluation.protocol import ActionBatch
        from local_operator.evaluation.runner.model import ModelDecision

        del history
        batch = ActionBatch.model_validate(
            {
                "protocol_version": "1.0",
                "task_id": observation.task_id,
                "episode_id": observation.episode_id,
                "observation_id": observation.observation_id,
                "actions": [
                    {
                        "kind": "finish",
                        "observation_id": observation.observation_id,
                        "status": "done",
                        "reason": "scripted finish from scripts/run_episode.py",
                    }
                ],
            },
            strict=True,
        )
        return ModelDecision(action_batch=batch, route=self._route)

    async def challenge_completion(
        self, observation: Any, history: Sequence[Any], *, batch: Any, instruction: str
    ) -> str:
        """Answer a completion challenge the way a blind model can: with words.

        The scripted client has no eyes and no provider, so it cannot re-examine
        anything -- but it DOES have to implement the method. The runner refuses
        to fire the gate for a client that cannot re-present the end state, and
        the driver fails the run rather than seal a bundle whose manifest claims
        the gate was on while nothing was challenged. Implementing it here keeps
        the scripted episode the same SHAPE as a real one: challenge, then the
        identical second declaration, which the runner always accepts.
        """
        from local_operator.evaluation.runner.completion import finish_claim
        from local_operator.evaluation.runner.provider_client import (
            build_completion_challenge,
        )

        del history
        return build_completion_challenge(
            claim=finish_claim(batch), instruction=instruction, observation=observation
        )


def _ensure_lease_outlasts_wall(
    infra_values: "tuple[ScopedInfraValue, ...]", args: argparse.Namespace
) -> "tuple[ScopedInfraValue, ...]":
    """Default the cloud lease to outlast the wall budget.

    WHY. The wall budget is not carried on the adapter wire, so the provider's
    ``ttl_seconds_for`` receives ``None`` and falls back to a fixed
    ``DEFAULT_TTL_SECONDS`` (7200). While the wall default was 1800 that was
    harmless -- the wall always fired first. Raising the wall to 18000 to stop
    truncating episodes inverted the relationship: an episode past two hours
    would die on a TERMINATED INSTANCE rather than at a budget boundary, which
    is a far worse failure. It loses the episode instead of ending it, and it
    reads as an infrastructure fault rather than a deliberate cap.

    So the lease is derived from the wall here, where both numbers are known,
    rather than left to a constant that cannot see either. An operator who
    passes ``OSWORLD_TTL_SECONDS`` explicitly still wins; this only supplies a
    default when they did not, and never shortens a lease they chose.
    """

    if any(value.name == "OSWORLD_TTL_SECONDS" for value in infra_values):
        return infra_values
    lease = int(args.max_wall_s) + _LEASE_SLACK_SECONDS
    return infra_values + (
        ScopedInfraValue(
            name="OSWORLD_TTL_SECONDS",
            value=str(lease),
            purpose=args.infra_purpose,
        ),
    )


def _session_roots() -> tuple[Path, SessionRoots]:
    """Require the launcher's scratch environment; never default to ambient roots."""
    from local_operator import paths
    from local_operator.session.spec import SessionIsolationError, SessionRoots

    missing = [
        name
        for name in ("HOME", "LOCAL_OPERATOR_CONFIG_DIR", "LOP_RUN_SCRATCH_ROOT")
        if not os.environ.get(name)
    ]
    if missing:
        raise SessionIsolationError(
            "--engagement session requires " + ", ".join(missing) + " (the episode "
            "scratch the launcher sets); refusing to run the session against an "
            "ambient home"
        )
    scratch_root = Path(os.environ["LOP_RUN_SCRATCH_ROOT"]).resolve()
    # The world is a sibling of the launcher-seeded HOME, not a parent of it:
    # the model may read its world, but not the controller's credential store.
    roots = SessionRoots(
        config_dir=paths.config_dir(), agent_home=paths.agent_home_dir(), cwd=scratch_root / "world"
    )
    roots.assert_durable()
    return scratch_root, roots


def _validate_session_effort(args: argparse.Namespace, roots: SessionRoots, effort: str) -> None:
    from local_operator.model.configure import build_model_spec, resolve_model_info
    from local_operator.sdk import _check_resolved_roots

    # This can discover models absent from the built-in registry. Apply the
    # same ambient-root guard and explicit config base as the owning Session
    # before any such lookup, without constructing a client or a guest.
    _check_resolved_roots(roots)
    provider, model = args.session_route or args.route
    info = resolve_model_info(provider, model, base=roots.config_path)
    ladder = build_model_spec(provider, model, info).reasoning_efforts
    _validate_reasoning_effort(provider, model, effort, ladder, session=True)


async def _run_session_arm(
    *,
    args: argparse.Namespace,
    spec: Any,
    config: Any,
    selector: Any,
    resolver: SecretResolver,
    route: tuple[str, str],
    owner_status: Any = None,
) -> int:
    """Drive ONE episode through the session engagement (the pilot arm).

    The engagement is imported HERE, function-locally: this script's module
    body must stay free of session/TUI imports (``tests/unit/evaluation/runner/
    test_isolation.py`` probes exactly that), and a reply-arm run must not pay
    the session arm's import graph at all.

    ISOLATION IS PREFLIGHT-CHECKED, NEVER ASSUMED. The session needs three
    ambient facts the launchd launcher sets: a scratch ``HOME``, the scratch
    config root, and ``LOP_RUN_SCRATCH_ROOT``. Each is REQUIRED here -- an
    unset variable is a refusal, not a fallback to the operator's own home --
    and the episode's cwd is created INSIDE the scratch so MCP discovery reads
    the episode's declaration rather than the operator's (the recorded QA
    MUST: MCP discovery is cwd-scoped).
    """

    from local_operator.evaluation.runner.guards import progress_guards
    from local_operator.evaluation.session_arm import EPISODE_TOOL_SURFACE
    from local_operator.evaluation.session_arm import (
        _outcome_json as _session_outcome_json,
    )
    from local_operator.evaluation.session_arm import run_session_episode

    # SOURCE-PIN PREFLIGHT (blueprint §4), BEFORE any launch or allocation:
    # the run must be able to state which core tree it executes. An old
    # selector -- one built before the native caller composition -- carries no
    # ``core_source``; it is refused here with a named sentence rather than
    # launched against a tree whose SDK/loop identity was never asserted.
    from local_operator.evaluation.source_pin import SourcePinError, verify_core_source
    from local_operator.session.spec import (
        ApprovalPolicy,
        SessionIsolationError,
        SessionSpec,
        VolatileRootError,
    )

    if selector.core_source is None:
        print(
            "this selector carries no core_source pin: it was built before the "
            "native caller composition, so the run could neither prove nor record "
            "which core tree the arm executes. Rebuild the selector against the "
            "merged head (docs/benchmarks/osworld_2/native-caller-apparatus.md) -- "
            "refusing before launch/allocation.",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    try:
        verify_core_source(selector.core_source)
    except SourcePinError as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT

    try:
        scratch_root, roots = _session_roots()
    except (VolatileRootError, SessionIsolationError) as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT
    world = scratch_root / "world"
    world.mkdir(mode=0o700, parents=True, exist_ok=True)

    session_provider, session_model = args.session_route or route
    session_spec = SessionSpec(
        hosting=session_provider,
        model=session_model,
        birth_effort=getattr(args, "reasoning_effort", None),
        # The world boundary + the pinned surface: validate_episode_session_spec
        # refuses anything else, and the declaration is the approval for
        # exactly the tools it names (see session_arm.EPISODE_TOOL_SURFACE for
        # why the reach is pinned there and what it keeps out).
        world_root=world,
        tools=EPISODE_TOOL_SURFACE,
        approvals=ApprovalPolicy.declared(EPISODE_TOOL_SURFACE),
    )
    try:
        resolved = resolver.resolve([ref.name for ref in spec.secret_refs])
    except Exception as error:  # noqa: BLE001 - the resolver's refusals are preflight
        # The diagnostic names the REF and never a value; a missing or unusable
        # secret is the operator's to fix before anything is allocated.
        print(f"secret resolution failed before launch: {error}", file=sys.stderr)
        return EXIT_PREFLIGHT

    outcome = await run_session_episode(
        spec=spec,
        config=config,
        selector=selector,
        roots=roots,
        scratch_root=scratch_root,
        session_spec=session_spec,
        secrets=resolved,
        display_name=f"arm-{spec.episode_id}",
        max_wall_s=args.session_wall_s,
        # The episode's tools are confined to the episode's WORLD (see the
        # split above): an episode runs a real session on the HOST, and
        # without this its shell and file tools reach the operator's whole
        # filesystem -- measured 2026-09-28: an episode's model ran
        # `find /Users/damian/worktrees/osworld ...` and read a task input
        # out of the apparatus's gated assets. The split additionally keeps
        # the seeded controller store out of that same reach. See
        # ``local_operator.tools.confinement`` for the boundary and its
        # stated residual holes.
        confinement_root=world,
        owner_status=owner_status,
        progress_guards=progress_guards() if getattr(args, "progress_guards", False) else None,
        enforce_recorded_spend=bool(getattr(args, "enforce_recorded_spend", False)),
    )
    if owner_status is not None:
        # The TERMINAL phase is written only here, after the outcome exists
        # (and after the seal on a completed close-out): the frontend reads
        # this as "stop waiting; the answer is on disk".
        owner_status.phase(
            "complete" if outcome.status == "completed" else "ended",
            outcome_path=(
                str(Path(outcome.record_root) / "outcome.json")
                if outcome.record_root is not None
                else None
            ),
            detail=outcome.diagnostic,
        )
    print(json.dumps(_session_outcome_json(outcome), indent=2, sort_keys=True))
    diagnostic = outcome.diagnostic or ""
    if outcome.status == "failed_pre_bundle" and diagnostic.startswith(_SECRET_DIAGNOSTICS):
        # Same contract as the reply arm: name the ref, keep the value out.
        print(diagnostic, file=sys.stderr)
        return EXIT_PREFLIGHT
    return _episode_exit_code(outcome.status, outcome.score)


#: How much wall time the frontend waits past the episode's own wall budget
#: before it exits ``failed_provisional``. The owner keeps running; this is a
#: reporting bound, not a lifetime.
_FRONTEND_CLOSE_GRACE_S = 600.0

#: Non-secret environment names forwarded verbatim to the owner: the episode
#: isolation contract's own facts plus PATH/PYTHONPATH/TMPDIR. Secrets NEVER
#: travel in the environment to the owner -- there is no secret channel at all
#: (R3-S3): the owner resolves its refs from the sealed credential store
#: through the config root named here.
_OWNER_ENV_NAMES = (
    "PATH",
    "HOME",
    "PYTHONPATH",
    "TMPDIR",
    "LOCAL_OPERATOR_CONFIG_DIR",
    "LOP_RUN_SCRATCH_ROOT",
    "LOCAL_OPERATOR_HOME",
    # The resolution budget's knob travels WITH its reader: the credential
    # resolver executes in the OWNER, so an operator who exports this without
    # it here would be changing nothing -- a silent no-op inside the artifact
    # meant to end silent no-ops (review MAJOR-2, 2026-10-17).
    "LOCAL_OPERATOR_SECRET_RESOLUTION_TIMEOUT_MS",
)


def _resolve_owner_backend(args: argparse.Namespace) -> str | None:
    """The managed-owner backend for this platform, or ``None`` = refusal.

    ``auto`` and an explicit ``launchd`` both mean "the supervised backend or
    nothing": launchd exists on Darwin only, and elsewhere this repository has
    no PROVEN finite-teardown supervisor, so the frontend refuses before
    prepare rather than silently migrating (R2 decision, 2026-10-12).
    ``detached`` is explicit and rig/test-only: it proves process separation
    and pid identity, not supervision.
    """
    if args.owner_backend == "detached":
        return "detached"
    return "launchd" if sys.platform == "darwin" else None


def _owner_env_from_self() -> dict[str, str]:
    """Non-secret environment the owner needs, read from THIS process.

    Only the names the episode contract already depends on travel; nothing
    here reads or copies secrets (values take the handoff file), and nothing
    else of the frontend's environment leaks into the episode.
    """
    return {name: os.environ[name] for name in _OWNER_ENV_NAMES if name in os.environ}


def _owned_host_status_channel(args: argparse.Namespace) -> Any:
    """The channel a VERIFIED owner writes phases through; ``None`` otherwise.

    Built from the SAME environment the admission check verified, so a run
    that was admitted always writes its phases to the lease's own status
    path -- and a run that was not admitted never gets a channel at all.
    """
    if not args.owned_host:
        return None
    from local_operator import owned_process

    owner_id = os.environ.get(owned_process.ENV_OWNER_ID)
    backend = os.environ.get(owned_process.ENV_BACKEND)
    if not owner_id or not backend:
        return None
    paths = owned_process.owner_paths(args.run_root, owner_id)
    return owned_process.OwnerStatusChannel(
        paths.status_path,
        owner_id=owner_id,
        backend=backend,
        job_label=os.environ.get(owned_process.ENV_JOB_LABEL),
    )


def _owned_host_refusal(
    args: argparse.Namespace,
    *,
    required_guarantee: OwnershipGuarantee | None = None,
) -> str | None:
    """Refuse a ``--owned-host`` invocation that is not a VERIFIED owner.

    The flag is not an admission. The lease record the frontend wrote, this
    process's own pid and birth token, the recorded source pin, and (launchd)
    the OS's own answer for the job label must all agree, or the sentence for
    the mismatch is returned -- BEFORE any store, selector or adapter work,
    so a forged or stale invocation allocates nothing. ``None`` means the
    invocation is this run's owner and the episode may proceed.

    The default requirement is always production managed retention. Only the
    explicitly Python-injected fixture factory passes the weaker generic
    identity requirement; argv/env/lease/provider data never choose it. A
    requested guarantee is not evidence: the central verifier derives facts.
    """
    from local_operator import owned_process

    owner_id = os.environ.get(owned_process.ENV_OWNER_ID)
    backend = os.environ.get(owned_process.ENV_BACKEND)
    job_label = os.environ.get(owned_process.ENV_JOB_LABEL)
    if not owner_id or backend not in ("launchd", "detached"):
        return (
            "--owned-host runs only as the process a managed lease started (this "
            "environment carries no owner identity); start the episode through the "
            "managed frontend"
        )
    from local_operator.evaluation.source_pin import resolve_core_commit

    pin = resolve_core_commit() or "unavailable-test-tree"
    try:
        owned_process.verify_owned_admission(
            run_root=args.run_root,
            owner_id=owner_id,
            backend=backend,
            job_label=job_label,
            actual_source_pin=pin,
            required_guarantee=(
                owned_process.OwnershipGuarantee.MANAGED_RETENTION
                if required_guarantee is None
                else required_guarantee
            ),
        )
    except owned_process.OwnedProcessRefused as error:
        return str(error)
    # THERE IS NO SECRET HANDOFF (R3-S3): no plaintext file exists to consume,
    # unlink or leak, and nothing is injected into this process's environment.
    # The owner resolves its refs from the sealed credential store through the
    # isolated config root it inherited; the managed frontend refuses env-only
    # overrides before it starts an owner at all.
    return None


def _parse_secret_ref_name(name: str) -> str:
    """Validate ALL name-only channels using the existing SecretRef contract.

    A late build_spec validation already lost: raw argv reached a launchd
    plist and owner stderr before it failed. Argparse and programmatic/default
    startup inputs must use this same pure type BEFORE persistence or lookup.
    Never expose Pydantic input/repr in a refusal. Syntax is not payload
    detection: a valid uppercase NAME is solely a reference, even when an
    arbitrary secret could happen to have that spelling.
    """
    try:
        return SecretRef(name=name).name
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError(
            "secret refs require a valid uppercase NAME (1..256); values omitted"
        ) from None


def _validate_ref_inputs(args: argparse.Namespace) -> None:
    """Argparse is not the only entry: defaults and Namespace callers also bind.

    Do not simplify this to build_spec's late validation; managed relaunch and
    direct owning entry must fail before status/plist/auth artifacts exist.
    No lookup is allowed here: syntactic admission never proves a ref exists.
    """
    names = getattr(args, "secret", None)
    for name in (
        *(_DEFAULT_SECRET_REFS if names is None else names),
        *getattr(args, "secret_env", ()),
    ):
        _parse_secret_ref_name(name)
    refs = _parse_infra_refs(getattr(args, "infra_ref", ()), args.infra_purpose)
    inline = _parse_infra(getattr(args, "infra", ()), args.infra_purpose)
    # The fleet charges by episode. Neither the managed frontend nor the
    # direct entry may silently mint a new spend identity on replay.
    if any(item.name in _FLEET_INFRA_NAMES for item in (*refs, *inline)):
        if not (getattr(args, "episode_id", None) or "").strip():
            raise ValueError("fleet runs require an explicit stable --episode-id")


def _managed_input_refusal(args: argparse.Namespace) -> str | None:
    """The same unsupported-transport policy holds at BOTH owning entries."""
    if args.secret_env:
        return "managed owners refuse --secret-env overrides; use sealed --secret NAME refs"
    if args.infra:
        return "managed owners refuse inline --infra values; use sealed --infra-ref NAME=STORE_REF"
    return None


def _parse_infra_refs(values: Sequence[str], purpose: str) -> tuple[ScopedInfraValue, ...]:
    """Name-only refs, validated BEFORE argv can become a durable artifact.

    ScopedInfraValue accepts arbitrary values because ordinary infra inputs
    need them; a STORE_REF is different. Reuse SecretRef's existing NAME
    contract rather than let a malformed value reach a managed plist and
    discover the error only when the owner resolves it. No heuristic or
    credential lookup is involved, and refusal never echoes the raw value.
    """
    refs = _parse_infra(values, purpose)
    try:
        for ref in refs:
            _parse_secret_ref_name(ref.value)
    except argparse.ArgumentTypeError:
        raise ValueError(
            "--infra-ref requires a valid uppercase STORE_REF name; values omitted"
        ) from None
    return refs


def _owner_relaunch_argv(raw: list[str]) -> list[str]:
    """The owner's relaunch argv: the caller's own flags MINUS the internal ones.

    The owner is launched through the PRODUCTION parser -- it may outlive the
    frontend and must never be admitted through a test-only switch -- so the
    rig-only flags the internal entry accepts are stripped here, exactly the
    two that select an unmanaged composition. ``--owner-backend`` goes with
    them: the owner learns its backend from the VERIFIED lease environment
    (``owned_process.ENV_BACKEND``), never from argv (R3-S2).
    """
    out: list[str] = []
    skip_next = False
    for item in raw:
        if skip_next:
            skip_next = False
            continue
        if item == "--owner-backend":
            skip_next = True
            continue
        if item == "--in-process-host" or item.startswith("--owner-backend="):
            continue
        out.append(item)
    return out


async def _run_managed_frontend(
    args: argparse.Namespace,
    *,
    _test_owner_entry: tuple[str, ...] | None = None,
) -> int:
    """Launch the episode's managed owner and report from OUTSIDE its loop.

    The standalone entry no longer runs a session episode in its own
    ``asyncio.run``: that loop's exit cancels the episode's canonical cleanup
    (R2 rounds 1-2), which is exactly the lifetime this split removes. Here
    the frontend starts the SAME script under a managed lease (launchd on
    Darwin; a detached process for rigs), waits boundedly, and then either
    reports the owner's sealed outcome or exits ``failed_provisional`` while
    the owner keeps joining. It NEVER stops a live owner -- no path here
    touches a bound lease (detaching is not a stop); unreadable status is
    uncertainty, never permission to reap.
    """
    import uuid as _uuid

    from local_operator import owned_process

    backend = _resolve_owner_backend(args)
    if backend is None:
        print(
            "no managed-owner supervisor is available on this platform (launchd is "
            "macOS-only) and this repository has no proven whole-tree teardown "
            "elsewhere; refusing before prepare. --owner-backend detached exists for "
            "rigs/tests only, never for a paid run",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    try:
        refuse_volatile_root(Path(args.run_root), label="--run-root")
    except VolatileRootError as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT
    missing = [
        name
        for name in ("HOME", "LOCAL_OPERATOR_CONFIG_DIR", "LOP_RUN_SCRATCH_ROOT")
        if not os.environ.get(name)
    ]
    if missing:
        print(
            "the managed frontend needs " + ", ".join(missing) + " (the episode "
            "scratch the launcher sets); refusing to launch an owner against an "
            "ambient home",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT

    refusal = _managed_input_refusal(args)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return EXIT_PREFLIGHT

    try:
        _validate_ref_inputs(args)
    except (ValueError, argparse.ArgumentTypeError) as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT
    raw = _owner_relaunch_argv(list(getattr(args, "_raw_argv", [])))
    if not raw:
        print("internal error: the frontend has no raw argv to relaunch", file=sys.stderr)
        return EXIT_PREFLIGHT
    owner_id = f"ep-{_uuid.uuid4().hex[:12]}"
    episode_id = args.episode_id or f"ep-{_uuid.uuid4().hex[:12]}"
    host_argv = [*raw, "--owned-host"]
    if args.episode_id is None:
        host_argv += ["--episode-id", episode_id]
    spec = owned_process.OwnedProcessSpec(
        # Closed test composition must bind BOTH process entries. Production
        # uses this script; no CLI/env/lease/provider datum selects an entry.
        argv=(*(_test_owner_entry or (sys.executable, str(Path(__file__).resolve()))), *host_argv),
        cwd=Path.cwd(),
        env=_owner_env_from_self(),
        run_root=Path(args.run_root),
        owner_id=owner_id,
        source_pin=resolve_core_pin(),
        backend=backend,
    )
    try:
        lease = owned_process.start_owned_process(
            spec, startup_timeout_s=args.owner_startup_timeout_s
        )
    except owned_process.OwnedProcessRefused as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT

    paths = owned_process.owner_paths(Path(args.run_root), owner_id)

    def owner_status() -> Any:
        status = owned_process.read_owner_status(paths.status_path)
        if status is None or status.owner_id != lease.owner_id:
            return None
        if status.pid is not None and status.pid != lease.pid:
            # The nonce matched but the pid did not: a stale/foreign file.
            return None
        return status

    deadline = time.monotonic() + args.owner_startup_timeout_s
    status = None
    while time.monotonic() < deadline:
        status = owner_status()
        if status is not None:
            break
        await asyncio.sleep(0.1)
    if status is None:
        # NO ADMISSION READING IS NOT A PROOF OF NO ADMISSION (R3-S1). The
        # owner writes "admitted" best-effort, so a status-write fault made
        # this path reap a host that had really admitted and reset its world
        # (measured: a real reset in the journal, then the frontend killed its
        # own host while claiming "nothing was allocated"). Absence can mean a
        # failed write over live work, so NOTHING is reaped here and no claim
        # about allocation is made; the report says which of the two
        # verifiable things is true. The lease and status records are the
        # authority, and either way the retained state stays UNVERIFIED until
        # something proves otherwise.
        observed = _owner_observation(lease)
        lost = observed.state is JobState.ABSENT
        if lost:
            # The owner may have admitted and sealed while liveness was being read.
            terminal = owner_status()
            if terminal is not None and terminal.phase in owned_process.TERMINAL_PHASES:
                return _report_owner_outcome(lease, terminal)
        detail = (
            "the owner exited without admitting: no terminal status and no live holder "
            "were observable. Its retained state is UNVERIFIED (it may have admitted "
            "before dying); read the lease and status records before any teardown."
            if lost
            else "the owner's admission could not be read within "
            f"{args.owner_startup_timeout_s:g}s. Owner liveness is {observed.state.value}; "
            "nothing was reaped, and a failed status write is indistinguishable "
            "from no admission. The lease and status records are the authority."
        )
        print(
            json.dumps(
                {
                    "status": "owner_lost_unverified" if lost else "owner_start_unverified",
                    "episode_id": episode_id,
                    "owner_id": lease.owner_id,
                    "owner_pid": lease.pid,
                    "owner_backend": lease.backend,
                    "owner_liveness": observed.state.value,
                    "job_label": lease.job_label,
                    "lease_path": str(paths.lease_path),
                    "status_path": str(paths.status_path),
                    "detail": detail,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return EXIT_EPISODE

    wait_s = (
        args.frontend_wait_s
        if args.frontend_wait_s is not None
        else float(args.max_wall_s) + _FRONTEND_CLOSE_GRACE_S
    )
    wait_deadline = time.monotonic() + wait_s
    while True:
        status = owner_status() or status
        if status is not None and status.phase in owned_process.TERMINAL_PHASES:
            return _report_owner_outcome(lease, status)
        observed = _owner_observation(lease)
        if observed.state is JobState.ABSENT:
            # A terminal receipt can land between the status read and owner exit.
            terminal = owner_status()
            if terminal is not None and terminal.phase in owned_process.TERMINAL_PHASES:
                return _report_owner_outcome(lease, terminal)
            print(
                json.dumps(
                    {
                        "status": "owner_lost_unverified",
                        "episode_id": episode_id,
                        "owner_id": lease.owner_id,
                        "owner_pid": lease.pid,
                        "owner_backend": lease.backend,
                        "job_label": lease.job_label,
                        "status_path": str(paths.status_path),
                        "detail": (
                            "the owner process is gone without a terminal status; its "
                            "retained state is UNVERIFIED -- do not infer cleanup, "
                            "read the status/lease records before any teardown"
                        ),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return EXIT_EPISODE
        if time.monotonic() >= wait_deadline:
            break
        await asyncio.sleep(0.25)
    print(
        json.dumps(
            {
                "status": "failed_provisional",
                "episode_id": episode_id,
                "owner_id": lease.owner_id,
                "owner_pid": lease.pid,
                "owner_backend": lease.backend,
                "job_label": lease.job_label,
                "status_path": str(paths.status_path),
                "lease_path": str(paths.lease_path),
                "owner_liveness": observed.state.value,
                "owner_liveness_reason": observed.reason,
                "owner_phase": None if status is None else status.phase,
                "detail": (
                    "no terminal receipt was observed; this frontend stopped "
                    "WAITING, it did not stop or certify the owner. Reconnect by reading the "
                    "status/lease files; the owner seals its own outcome there"
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return EXIT_EPISODE


def resolve_core_pin() -> str:
    """The running tree's source pin, as the owner will re-derive it."""
    from local_operator.evaluation.source_pin import resolve_core_commit

    return resolve_core_commit() or "unavailable-test-tree"


def _retire_owned_registration_if_launchd() -> None:
    """R3-F3: the OWNER retires its own job once the terminal phase is on disk.

    The frontend's post-terminal cleanup runs only while the frontend is alive
    at the terminal edge; a frontend that exited provisionally left the job
    registered and the plist in the operator's LaunchAgents with nothing to
    reap them (measured: still there at t+75 s). The owner has just sealed and
    flushed, so it retires itself -- after the status write, so the outcome is
    already readable, and never before the seal. In-process/detached
    compositions carry no job label, so this is a no-op there.
    """
    from local_operator import owned_process

    job_label = os.environ.get(owned_process.ENV_JOB_LABEL)
    if job_label and os.environ.get(owned_process.ENV_BACKEND) == "launchd":
        owned_process.retire_owned_job(job_label=job_label)


def _owner_observation(lease: Any) -> JobObservation:
    """Read one owner snapshot, retaining UNKNOWN rather than inventing life.

    The boolean compatibility projection is insufficient for a frontend:
    not-proved-lost is NOT positively alive. Combine a single guarded supervisor
    snapshot with exact birth/zombie checks, not a second print or elapsed age.
    Losing the owner still says nothing about arbitrary physical descendants.
    """
    from local_operator import launchd, owned_process, procstate

    if lease.backend == "launchd":
        home = launchd.real_home()
        if home is None or not lease.job_label:
            return JobObservation(JobState.UNKNOWN, None, "supervisor address is unverified")
        observed = launchd.observe_job(
            label=lease.job_label,
            path=home / "Library" / "LaunchAgents" / f"{lease.job_label}.plist",
            run=owned_process.launchctl_runner,
        )
        if observed.state is not JobState.LIVE:
            return observed
        if observed.pid != lease.pid:
            return JobObservation(
                JobState.ABSENT, None, "registration no longer identifies this owner"
            )
    elif lease.backend != "detached":
        return JobObservation(JobState.UNKNOWN, None, "owner backend is unverified")
    alive = procstate.pid_liveness(lease.pid)
    birth = procstate.same_birth(lease.birth_scheme, lease.birth, lease.pid)
    if alive is False or birth is False or procstate.is_zombie(lease.pid):
        return JobObservation(JobState.ABSENT, None, "exact owner process is gone or settled")
    if alive is not True or birth is not True:
        return JobObservation(
            JobState.UNKNOWN, None, "owner process identity/liveness is unreadable"
        )
    return JobObservation(JobState.LIVE, lease.pid, "exact owner process is live")


def _owner_lost(lease: Any, status: Any) -> bool:
    """Legacy projection: uncertainty is not owner loss or cleanup proof."""
    return _owner_observation(lease).state is JobState.ABSENT


def _report_owner_outcome(lease: Any, status: Any) -> int:
    """Print the owner's sealed outcome (or the best reading of it).

    Terminal status is written AFTER the seal on a completed close-out, so
    the outcome file is the answer; when it cannot be read the status itself
    is printed so the caller still gets a truthful shape. The exit contract is
    the foreground's (``_episode_exit_code``: 0 only for a scored
    ``completed``/``truncated``/``agent_stop`` outcome), read from the sealed
    outcome's own ``status`` and ``score``.
    """
    if status.phase == "ended" and status.receipt.get("session_effort_preflight_refused") is True:
        # An invalid effort has no outcome bundle to read. Keep the foreground
        # refusal contract instead of reporting an unreadable terminal outcome.
        print(status.detail, file=sys.stderr)
        return EXIT_PREFLIGHT
    if status.outcome_path:
        try:
            body = Path(status.outcome_path).read_text()
        except OSError:
            body = None
        if body is not None:
            print(body.rstrip("\n"))
            try:
                final = json.loads(body)
            except ValueError:
                final = {}
            return _episode_exit_code(final.get("status"), final.get("score"))
    print(
        json.dumps(
            {
                "status": "owner_terminal_unreadable",
                "owner_id": lease.owner_id,
                "owner_phase": status.phase,
                "status_path": str(lease.run_root),
                "detail": status.detail,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return EXIT_EPISODE


def _usd_micros(value: float, *, flag: str) -> int:
    # A finite USD input can still overflow when converted to micros.
    micros = value * 1_000_000
    if not math.isfinite(micros):
        raise ValueError(f"{flag} must be finite when expressed in USD micros")
    return round(micros)


def _session_budget_disclosure(
    args: argparse.Namespace,
    *,
    configured_usd_micros: int,
    max_cycle_usd_micros: int | None,
    enforced_usd_micros: int | None = None,
) -> dict[str, int | float | None]:
    """Preflight record shared by the frontend and the Session episode spec."""
    return {
        "provider_usd_cap_micros": enforced_usd_micros,
        "per_cycle_usd_cap_micros": None,
        "guest_actions_limit": None,
        "model_cycles_limit": None,
        "session_turn_wall_s": args.session_wall_s,
        "decision_groups_limit": args.max_steps,
        "requested_provider_usd_micros": configured_usd_micros,
        "requested_per_cycle_usd_micros": max_cycle_usd_micros,
        "lease_and_frontend_wall_basis_s": args.max_wall_s,
    }


async def run(
    args: argparse.Namespace,
    *,
    _test_owner_entry: tuple[str, ...] | None = None,
    _test_owner_admission: Callable[[argparse.Namespace], str | None] | None = None,
) -> int:
    try:
        _validate_ref_inputs(args)
    except (ValueError, argparse.ArgumentTypeError) as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT
    # ``getattr``: programmatic callers hand in a hand-built Namespace (the
    # owned-process tests do), and an absent flag means the default, off.
    if getattr(args, "progress_guards", False) and args.engagement != "session":
        # The reply arm ALWAYS runs these guards (``default_guards``); accepting
        # the flag there would read as a switch it does not have.
        print("--progress-guards applies only to --engagement session", file=sys.stderr)
        return EXIT_PREFLIGHT
    enforce_recorded_spend = bool(getattr(args, "enforce_recorded_spend", False))
    if enforce_recorded_spend and args.engagement != "session":
        # The reply arm ALWAYS enforces --max-usd; accepting the opt-in flag
        # there would misstate its semantics.
        print(  # i18n: ignore benchmark CLI preflight error
            "--enforce-recorded-spend applies only to --engagement session",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    if args.engagement == "session" and (args.owned_host or not args.in_process_host):
        refusal = _managed_input_refusal(args)
        if refusal is not None:
            print(refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
    try:
        configured_usd_micros = _usd_micros(args.max_usd, flag="--max-usd")
        max_cycle_usd_micros = (
            _usd_micros(args.max_cycle_usd, flag="--max-cycle-usd")
            if args.max_cycle_usd is not None
            else None
        )
        # The old one-micro reservation rejected zero after rounding.
        # Price-basis scaling cannot rescue a nonpositive request.
        if args.engagement == "session" and configured_usd_micros <= 0:
            raise ValueError("--max-usd must authorize at least one USD micro after rounding")
        if args.session_wall_s is not None and not math.isfinite(args.session_wall_s):
            raise ValueError("--session-wall-s must be finite")
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT
    if args.engagement == "session":
        from local_operator.evaluation.source_pin import (
            SourcePinError,
            verify_core_source,
        )

        try:
            selected = AdapterSelector.model_validate(json.loads(args.selector.read_text()))
            if selected.core_source is None:
                raise SourcePinError("selector has no core_source pin; rebuild before launch")
            verify_core_source(selected.core_source)
        except (OSError, ValueError, SourcePinError) as error:
            print(str(error), file=sys.stderr)
            return EXIT_PREFLIGHT
    usd_cap: _UsdCapScale | None = None
    session_budget = None
    if args.engagement == "session":
        if enforce_recorded_spend:
            try:
                usd_cap = _scale_usd_cap(
                    configured_usd_micros, route=args.route, basis=args.max_usd_at
                )
            except ValueError as error:
                print(str(error), file=sys.stderr)
                return EXIT_PREFLIGHT
        session_budget = _session_budget_disclosure(
            args,
            configured_usd_micros=configured_usd_micros,
            max_cycle_usd_micros=max_cycle_usd_micros,
            enforced_usd_micros=usd_cap.effective_micros if usd_cap is not None else None,
        )
        # The frontend does not relay the owner's stderr, so disclose before
        # launching it as well as in the owner log. Stdout remains the outcome.
        print(  # i18n: ignore structured benchmark preflight diagnostic
            "session budget preflight (null limits are not enforced): "
            f"session_budget={json.dumps(session_budget, sort_keys=True, allow_nan=False)}",
            file=sys.stderr,
            flush=True,
        )
    if args.engagement == "session" and not args.owned_host and not args.in_process_host:
        # The session arm's ONLY standalone path is the managed frontend: the
        # bare foreground loop is the lifetime defect (R2), and the rig's
        # in-process mode must say so explicitly.
        return await _run_managed_frontend(args, _test_owner_entry=_test_owner_entry)
    if args.owned_host:
        # Explicit Python fixture composition, not identity/argv/env inference.
        # Production's default stays strong even for genuine detached leases.
        refusal = (_test_owner_admission or _owned_host_refusal)(args)
        if refusal is not None:
            print(refusal, file=sys.stderr)
            return EXIT_PREFLIGHT
    owner_status = _owned_host_status_channel(args)
    if owner_status is not None:
        owner_status.phase("admitted", detail="managed owner verified before prepare")
    effort = getattr(args, "reasoning_effort", None)
    if args.engagement == "session" and effort is not None:
        try:
            _, roots = _session_roots()
            _validate_session_effort(args, roots, effort)
        except ValueError as error:
            if owner_status is not None:
                owner_status.phase(
                    "ended", detail=str(error), receipt={"session_effort_preflight_refused": True}
                )
            print(str(error), file=sys.stderr)
            return EXIT_PREFLIGHT
    try:
        infra_refs = _parse_infra_refs(args.infra_ref, args.infra_purpose)
        if infra_refs:
            if args.no_store:
                raise ValueError("--infra-ref requires the sealed credential store")
            from local_operator.evaluation.runner.host_secrets import (
                CredentialStoreResolver,
            )

            config_root = args.config_dir or Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
            values = {
                value.name: value.value
                for value in CredentialStoreResolver(config_root).resolve(
                    [ref.value for ref in infra_refs]
                )
            }
            for ref in infra_refs:
                if not values.get(ref.value):
                    raise ValueError(f"missing sealed infrastructure ref {ref.value}")
                if args.engagement == "reply" and ref.name == "OSWORLD_RUN_ID":
                    # Reply's canonical action batch carries the episode ID.
                    # A public run ID supplied by ref is still a secret canary:
                    # check the same encodings now, never exempt it after spend.
                    canaries = RedactionSet.from_resolved_values((values[ref.value],))
                    try:
                        canaries.assert_clear(args.episode_id)
                    except ValueError:
                        raise ValueError(
                            "--episode-id conflicts with the OSWORLD_RUN_ID ref; "
                            "use an independent arm/task/repeat ID"
                        ) from None
            infra_values = tuple(
                ScopedInfraValue(name=ref.name, purpose=ref.purpose, value=values[ref.value])
                for ref in infra_refs
            ) + _parse_infra(args.infra, args.infra_purpose)
        else:
            infra_values = _parse_infra(args.infra, args.infra_purpose)
        infra_values = _ensure_action_settle_policy(infra_values, args.infra_purpose)
        # Resolved HERE, in the same handler as the parse that fed it: an
        # unsupported policy is operator input error, and every other ``--infra``
        # error exits as EXIT_PREFLIGHT from this block. Resolved later -- in the
        # ``build_config`` argument list below, whose ``try`` catches only
        # ``VolatileRootError`` -- a bad value escaped as an uncaught ValueError
        # traceback from a plain command-line flag.
        settle_policy = _effective_action_settle_policy(infra_values)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT
    infra_values = _ensure_lease_outlasts_wall(infra_values, args)
    selector = AdapterSelector.model_validate(json.loads(args.selector.read_text()))
    provider, model = args.route
    route = _route_identity(provider, model)
    episode_id = args.episode_id or f"ep-{uuid.uuid4().hex[:12]}"
    ref_names = tuple(args.secret) if args.secret is not None else _DEFAULT_SECRET_REFS
    secret_refs = tuple(dict.fromkeys((*ref_names, *(ref.value for ref in infra_refs))))
    if usd_cap is None:
        try:
            usd_cap = _scale_usd_cap(
                configured_usd_micros, route=(provider, model), basis=args.max_usd_at
            )
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return EXIT_PREFLIGHT
    usd_metadata = _usd_cap_metadata(usd_cap)
    if session_budget is not None and not enforce_recorded_spend:
        # Preserve the requested value and price-basis arithmetic, but do not
        # call the resulting reference figure an enforced limit on this arm.
        usd_metadata["usd_cap_reference_micros"] = usd_metadata.pop("usd_cap_effective_micros")

    try:
        config = build_config(
            args.run_root,
            episode_id=episode_id,
            max_steps=args.max_steps,
            max_cycle_usd_micros=max_cycle_usd_micros if args.max_cycle_usd else None,
            execution_overhead_seconds_per_action=(
                _ACTION_SETTLE_SECONDS if settle_policy == "paper" else 0.0
            ),
            completion_gate=not args.no_completion_gate,
            premature_terminal_gate=not args.no_premature_terminal_gate,
            completion_verifier_rounds=getattr(args, "completion_verifier_rounds", 0),
        )
    except VolatileRootError as error:
        print(str(error), file=sys.stderr)
        return EXIT_PREFLIGHT

    auth_store: Any = None
    manager: Any = None
    store_resolver: SecretResolver | None = None
    if not args.no_store:
        from local_operator.evaluation.runner.host_secrets import (
            CredentialStoreResolver,
        )

        auth_store, manager = _open_store(args.config_dir)
        store_resolver = CredentialStoreResolver(manager)
    resolver = _LayeredResolver(args.secret_env, store_resolver)

    spec = build_spec(
        episode_id=episode_id,
        selector=selector,
        task_id=args.task_id,
        route=route,
        benchmark_id=args.benchmark_id,
        benchmark_release=args.benchmark_release,
        secret_refs=secret_refs,
        infra_values=infra_values,
        # Price-basis-scaled cap for Reply (and Session with --enforce-recorded-spend);
        # a reporting reference for Session otherwise.
        max_usd_micros=usd_cap.effective_micros,
        max_wall_ms=args.max_wall_s * 1000,
        max_steps=args.max_steps,
        session_budget=session_budget,
        enforce_recorded_spend=enforce_recorded_spend,
        metadata={
            "harness_version": _harness_version(),
            # The unfolded route, verbatim, beside the folded identity the
            # manifest seals: ``route_model_id`` is the exact id the provider
            # was asked for.
            "route": f"{provider}/{model}",
            "route_provider_id": provider,
            "route_model_id": model,
            # Which model client produced the decisions. A ``scripted-finish``
            # bundle verifies exactly like a real one; this stamp plus the
            # runner's ``synthetic_model`` label are what keep it from being
            # read as a result.
            "model_client": args.model_client,
            # Whether this episode challenged its first `done` declaration.
            # The gate changes what the model is ASKED, so an arm that ran with
            # it off is a different condition and not a comparable run: a score
            # has to carry which arm produced it, the same way it carries the
            # effort it was made at and any requested infra override. Stamped
            # unconditionally, because a run that did NOT challenge would
            # otherwise be indistinguishable from one whose stamp was lost.
            "completion_gate": not args.no_completion_gate,
            # Whether a failed/infeasible finish declared before any action
            # executed was challenged once. Same reasoning as the stamp above:
            # it changes what the model is asked, so the arm rides the score.
            "premature_terminal_gate": not args.no_premature_terminal_gate,
            # The completion verifier changes what the model is told after a
            # `done` claim, so it is an arm. Stamped only when ON: rounds=0 is
            # today's arm, and its manifest stays byte-identical to one written
            # before the flag existed (absent == 0).
            **(
                {"completion_verifier": config.completion_verifier.stamp()}
                if config.completion_verifier.enabled
                else {}
            ),
            # Whether the session arm ran the runner's no-progress guards. Like
            # the completion gate it changes how an episode can END, so a score
            # must carry it; the reply arm always runs them. Stamped
            # unconditionally for the same lost-stamp reason.
            "progress_guards": bool(getattr(args, "progress_guards", False))
            or args.engagement != "session",
            **({"enforce_recorded_spend": True} if enforce_recorded_spend else {}),
            # The requested effort override, not an observation of any wire
            # request. A score is not comparable across effort levels, so the
            # bundle carries the flag when supplied without guessing defaults.
            **(
                {"reasoning_effort": args.reasoning_effort}
                if args.reasoning_effort is not None
                else {}
            ),
            "script": "scripts/run_episode.py",
            # Price arithmetic is useful even when it describes a reference
            # rather than a cap. The Session stamp names the actual limits.
            **usd_metadata,
            # Apparatus disclosure: the infra overrides REQUESTED for this run
            # (instance type, root volume size, system proxy policy). A score on
            # non-default apparatus is not comparable to one produced on the
            # release default, so the bundle has to say so on its own --
            # reading it must not depend on operator memory of which --infra
            # flags were passed. Only OVERRIDES are stamped, and only when
            # supplied: with one absent the effective value is fully determined
            # by the hash-pinned task file plus the documented default, so the
            # disclosure is complete in both directions. The adapter cannot
            # report this itself -- ``ObservationPayload`` carries no metadata
            # field, so nothing the worker resolves reaches the bundle except
            # through the manifest. Requested can only differ from applied on
            # an episode that produced no bundle: the runner refuses an
            # override an adapter build does not declare.
            **_infra_disclosure_metadata(infra_values),
        },
    )

    if args.engagement == "session":
        try:
            return await _run_session_arm(
                args=args,
                spec=spec,
                config=config,
                selector=selector,
                resolver=resolver,
                route=(provider, model),
                owner_status=owner_status,
            )
        finally:
            if auth_store is not None:
                auth_store.close()

    if args.model_client == "scripted-finish":
        model_client: Any = _ScriptedFinish(route)
    else:
        if auth_store is None:
            print(
                "--model-client provider needs the credential store (drop --no-store)",
                file=sys.stderr,
            )
            return EXIT_PREFLIGHT
        try:
            model_client = _model_client(
                auth_store=auth_store,
                settings={},
                provider=provider,
                model=model,
                route=route,
                artifact_root=config.artifact_root,
                episode_id=episode_id,
                task_id=args.task_id,
                keep_recent_frames=args.keep_recent_frames,
                reasoning_effort=args.reasoning_effort,
                action_binding=args.action_binding,
            )
        except ValueError as error:
            # An unusable effort level is the operator's to fix before anything
            # is allocated, which is exactly what EXIT_PREFLIGHT means here.
            print(str(error), file=sys.stderr)
            return EXIT_PREFLIGHT

    # Either gate being on means the manifest claims a gate, and one shared
    # method feeds both.
    any_terminal_gate = config.completion_gate or config.premature_terminal_gate
    if any_terminal_gate and not _can_challenge_completion(model_client):
        # A DEAD INSTRUMENT MUST NOT RETURN A READING. Both terminal-claim gates
        # refuse to fire for a client that cannot re-present the end state (one
        # shared ``CompletionChallenger`` method feeds both), so carrying on
        # would seal a bundle whose manifest says a gate was on while no
        # challenge was ever made -- a run that cannot be told apart from a
        # gate-off run by anything except reading its code. Fail with the
        # remedy named instead; the corresponding ``--no-…-gate`` flag is how an
        # operator says they meant it. The condition names BOTH gates, because a
        # run with ``--no-completion-gate`` still stamps
        # ``premature_terminal_gate: true`` and would be sealed claiming a gate
        # that could never fire.
        flags = [
            flag
            for flag, enabled in (
                ("--no-completion-gate", config.completion_gate),
                ("--no-premature-terminal-gate", config.premature_terminal_gate),
            )
            if enabled
        ]
        print(
            f"--model-client {args.model_client} cannot re-present the end state "
            "(no challenge_completion), so no terminal-claim gate can fire and "
            "this bundle would claim a gate that never ran; pass "
            f"{' or '.join(flags)} to run without it deliberately",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT

    runner = EpisodeRunner(
        spec,
        config,
        selector=selector,
        model=model_client,
        secrets=resolver,
        # Anything but the real provider client seals ``synthetic_model``
        # rather than ``reportable``.
        synthetic_model=args.model_client != "provider",
        launch=AdapterSupervisor.launch,
    )
    try:
        outcome = await runner.run()
    finally:
        if auth_store is not None:
            auth_store.close()

    print(json.dumps(_outcome_json(outcome), indent=2, sort_keys=True))
    diagnostic = outcome.diagnostic or ""
    if outcome.status == "failed_pre_bundle" and diagnostic.startswith(_SECRET_DIAGNOSTICS):
        # The runner's diagnostic already names only the ref; both a missing
        # and an unusable (over-long) secret are the operator's to fix before
        # anything can run, hence the preflight exit code.
        print(diagnostic, file=sys.stderr)
        return EXIT_PREFLIGHT
    return _episode_exit_code(outcome.status, outcome.score)


def main(
    argv: Sequence[str] | None = None,
    *,
    internal_test_support: bool = False,
    _test_owner_entry: tuple[str, ...] | None = None,
    _test_owner_admission: Callable[[argparse.Namespace], str | None] | None = None,
) -> int:
    """Parse argv and run one episode.

    ``internal_test_support`` is the INJECTED internal entry (R3-S2): offline
    rigs import this module and pass it to reach the in-process/detached
    compositions. Nothing reachable from a command line sets it.
    """
    if not internal_test_support and (
        _test_owner_entry is not None or _test_owner_admission is not None
    ):
        raise ValueError("test owner composition requires an injected internal entry")
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser(internal_test_support=internal_test_support).parse_args(raw)
    # The frontend relaunches THIS SAME invocation under a managed lease; the
    # raw argv is what makes "the same invocation" exact, including flags this
    # process resolved and flags it must not reinterpret.
    args._raw_argv = raw
    # THE EPISODE OWNS THE BROKER IT STARTS. Resolving the store (infra refs,
    # secret refs, the session's own registration) lazily starts a DETACHED
    # ``secrets.brokerd`` for the episode's config root, and nothing ever
    # stopped it: one orphan per episode, alive until its 30-minute idle timer.
    # The scope stops only a broker THIS process spawned while it was open --
    # never one it merely attached to (the operator's own) -- and it wraps the
    # whole ``asyncio.run`` so every exit of ``run`` (preflight refusals
    # included, which resolve infra refs first) is covered, and the blocking
    # stop runs after the episode's loop has closed rather than on it.
    from local_operator.evaluation.runner.host_secrets import owned_broker_scope

    broker_scope = None
    try:
        with owned_broker_scope() as broker_scope:
            result = asyncio.run(
                run(
                    args,
                    _test_owner_entry=_test_owner_entry,
                    _test_owner_admission=_test_owner_admission,
                )
            )
    finally:
        # ONE LINE PER BROKER THE EPISODE STARTED, successes included. The
        # scope itself warns only about a broker it could NOT stop, so a clean
        # stop left no trace and a campaign could not confirm from its own
        # logs that its episodes stopped leaking daemons (PR #4236 review m5).
        # Read after the ``with`` because the outcomes are filled in by the
        # scope's exit, and in a ``finally`` because an episode that RAISES
        # out of ``run`` stopped its broker just the same and owes the line.
        for broker_pid, broker_outcome in broker_scope.outcomes if broker_scope else ():
            print(
                f"episode-started secret broker pid={broker_pid} outcome={broker_outcome}",
                file=sys.stderr,
            )
    sys.stdout.flush()
    sys.stderr.flush()
    if args.owned_host:
        _retire_owned_registration_if_launchd()
    return result


if __name__ == "__main__":
    sys.exit(main())
