"""ProvisioningPlan: pure resolution of what reset_start will allocate.

The whole point of ``prepare`` being declarative (runner/episode.py:289-292)
is that this module performs NO I/O. ``resolve()`` takes the task descriptor
and the infra values the host supplied, and returns a fully-described plan.
No boto3 client is constructed; not even a read-only ``describe_images`` is
issued. The one OSWorld call that wants to happen before launch —
``resolve_aws_root_volume_size`` — is left inside ``reset_start``'s allocation
path, where OSWorld itself already puts it (manager.py:105-128).

Every rule traces to a task field or an infra value; there is no "latest"
fallback and no ambient default, because an episode that provisioned the
wrong AMI is a result nobody can reproduce.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from typing import Literal

from lop_osworld_v2_adapter import fleet
from lop_osworld_v2_adapter.taskfile import TaskDescriptor

from local_operator.evaluation.adapters.api import ScopedInfraValue

_AMI_RE = re.compile(r"^ami-[a-f0-9]{8,17}$")
# ``<family>.<size>``, lowercase, both halves allowed internal hyphens so the
# real oddballs still parse: ``u-6tb1.metal``, ``m7i.metal-24xl``, ``c5n.18xlarge``.
# Shape borrowed from _AMI_RE on purpose -- a malformed value must fail in
# ``resolve`` (prepare time, nothing allocated) rather than as an opaque
# botocore InvalidParameterValue midway through a paid run_instances.
#
# SHAPE ONLY, deliberately: 'zz99.megahuge' is well-formed and nonexistent, and
# still reaches run_instances. Confirming a type EXISTS needs a live
# describe-instance-types call, and ``resolve`` performs no I/O by contract --
# that is the whole reason ``prepare`` can be declarative. So this narrows the
# failure window rather than closing it: a typo in the FORM of the value fails
# free, a plausible-but-fictional type still costs a launch attempt.
_INSTANCE_TYPE_RE = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*\.[a-z0-9]+(?:-[a-z0-9]+)*$")

# The V2 release manifest pins exactly one AMI for the 1920x1080 Ubuntu guest
# in us-east-1. Stated identically in benchmark_releases/osworld-v2-2026.08.08.json
# and docs/PUBLIC_EVALUATION_GUIDELINE.md. A task may override it with its own
# ``image`` field when that field is a valid AMI id.
_DEFAULT_AMI = "ami-01017272139e01feb"
_DEFAULT_INSTANCE_TYPE = "t3.xlarge"

#: Where a plan's root volume size came from; see ``_resolve_root_volume``.
VolumeSource = Literal["task", "override"]

# Root volume bounds for AWS_ROOT_VOLUME_SIZE, checked at prepare time.
#
# The UPPER bound is AWS's own hard ceiling for a gp3 volume (16 TiB); the
# provider pins VolumeType "gp3", so anything above this is refused by
# run_instances no matter what. The LOWER bound is 1 because that is the
# smallest positive size the API accepts -- the value that actually matters is
# the AMI's own snapshot size, which is strictly larger and cannot be known
# here, since establishing it costs the describe_images call ``resolve`` is
# forbidden to make. That floor is enforced at launch instead (see
# ``AwsProvider._run_instance``). Bounding the obviously absurd is still worth
# doing at prepare time: it is free, and it catches a fat-fingered value
# before anything is allocated.
_MIN_ROOT_VOLUME_GB = 1
_MAX_ROOT_VOLUME_GB = 16384
# Public: the adapter's rescue path needs the same default when a descriptor
# predates AWS_REGION being supplied.
DEFAULT_REGION = "us-east-1"
_DEFAULT_REGION = DEFAULT_REGION
# The only screen geometry the V2 AMI map and the released IMAGE_ID_MAP carry.
_SCREEN = (1920, 1080)

# A proxy-pool config is a short JSON list of endpoints; anything larger is a
# mistyped path (a log, a dataset) and is refused before it is parsed. This
# bounds the READ, not the parse: a file just under the ceiling is still handed
# to json.loads, and deeply nested JSON inside that budget still costs CPU. The
# path is operator-supplied and parsed on the operator's own machine before any
# cloud call, so the residual is self-inflicted rather than a exposure.
_PROXY_CONFIG_MAX_BYTES = 1 << 20


class ProvisioningError(ValueError):
    """A required infra value was absent or a task field was unresolvable.

    Raised from ``resolve`` so ``prepare`` fails before persisting a plan the
    host cannot satisfy — cheap, and exactly what preflight is for.
    """


@dataclass(frozen=True)
class ProvisioningPlan:
    """What reset_start will allocate. Pure data; nothing has been created."""

    ami_id: str
    instance_type: str
    volume_gb: int | None  # None = resolve at launch from the AMI's own BDM
    screen: tuple[int, int]
    region: str
    subnet_id: str
    security_group_id: str
    scheduler_role_arn: str
    enable_proxy: bool
    client_password: str
    file_base_url: str
    tags: tuple[tuple[str, str], ...]
    client_token: str
    # WHERE ``volume_gb`` came from: ``"task"`` (the task file's own
    # ``volume_size``, which upstream honours first), ``"override"`` (the
    # ``AWS_ROOT_VOLUME_SIZE`` default, filling a task that declares none -- extra
    # disk upstream's documented run never grants, so a disclosed deviation), or
    # None (nothing requested). Recorded in ``guest-preparation.json`` so a
    # bundle shows which grows were faithful. Defaulted only so hand-built plans
    # in tests stay terse; ``resolve`` always sets it.
    volume_source: VolumeSource | None = None
    # Cloud-free plans need no budget. AwsProvider never accepts an absent one.
    fleet_policy: fleet.Fleet | None = None

    def tag_dict(self) -> dict[str, str]:
        return dict(self.tags)


def _infra(infra_values: tuple[ScopedInfraValue, ...], name: str) -> str:
    for value in infra_values:
        if value.name == name:
            return value.value
    raise ProvisioningError(f"required infra value {name!r} was not supplied")


def resolve_fleet(infra_values: tuple[ScopedInfraValue, ...]) -> fleet.Fleet | None:
    # The stripped worker must use the scoped RPC values, never ambient env.
    values: dict[str, str] = {}
    for item in infra_values:
        if item.name in (fleet.RUN, fleet.LEDGER, fleet.HOURS, fleet.TRIAL):
            if item.purpose != "benchmark_compute" or item.name in values:
                raise ProvisioningError(f"{item.name} requires one benchmark_compute value")
            values[item.name] = item.value
    return fleet.Fleet.parse(values) if values else None


def resolve(
    task: TaskDescriptor,
    *,
    episode_id: str,
    infra_values: tuple[ScopedInfraValue, ...],
) -> ProvisioningPlan:
    """Resolve the full plan from the task plus declared infra values.

    Pure: this function is the entire content of ``prepare``'s provisioning
    work, and it is total — it either returns a complete plan or raises before
    anything exists.
    """

    ami_id = (
        task.image if task.image is not None and _AMI_RE.fullmatch(task.image) else _DEFAULT_AMI
    )
    instance_type = _resolve_instance_type(task, infra_values)
    volume_gb, volume_source = _resolve_root_volume(task, infra_values)

    region = (
        _infra(infra_values, "AWS_REGION") if _has(infra_values, "AWS_REGION") else _DEFAULT_REGION
    )
    subnet_id = _infra(infra_values, "AWS_SUBNET_ID")
    security_group_id = _infra(infra_values, "AWS_SECURITY_GROUP_ID")
    scheduler_role_arn = _infra(infra_values, "AWS_SCHEDULER_ROLE_ARN")
    client_password = _infra(infra_values, "OSWORLD_CLIENT_PASSWORD")
    file_base_url = _infra(infra_values, "OSWORLD_FILE_BASE_URL")

    # The client token is the idempotency key for run_instances. Minting it
    # from the episode ID keeps SDK retries idempotent inside a reservation
    # (a second reset is refused), and makes the resource_ref self-describing
    # for a rescue worker that has only the descriptor.
    client_token = hashlib.sha256(f"lop-osworld-v2|{episode_id}".encode()).hexdigest()[:32]

    policy = resolve_fleet(infra_values)
    tags = (
        ("Name", f"lop-ep-{episode_id}"),
        ("lop:episode", episode_id),
        ("lop:adapter", "osworld-v2"),
        *(policy.tags().items() if policy else ()),
    )

    return ProvisioningPlan(
        ami_id=ami_id,
        instance_type=instance_type,
        volume_gb=volume_gb,
        screen=_SCREEN,
        region=region,
        subnet_id=subnet_id,
        security_group_id=security_group_id,
        scheduler_role_arn=scheduler_role_arn,
        enable_proxy=resolve_proxy_policy(infra_values, task_proxy=bool(task.proxy)),
        client_password=client_password,
        file_base_url=file_base_url,
        tags=tags,
        client_token=client_token,
        volume_source=volume_source,
        fleet_policy=policy,
    )


def resolve_proxy_policy(
    infra_values: tuple[ScopedInfraValue, ...], *, task_proxy: bool = False
) -> bool:
    """Resolve the upstream system switch without changing the pinned task.

    Omission preserves the adapter's legacy task-derived switch, not upstream's
    default False. Validate even before a task is loaded: malformed policy must
    never survive prepare and reach the allocation boundary.
    """

    policies = [item for item in infra_values if item.name == "OSWORLD_ENABLE_PROXY"]
    if not policies:
        return task_proxy
    if (
        any(
            item.purpose != "benchmark_compute" or item.value not in {"true", "false"}
            for item in policies
        )
        or len({item.value for item in policies}) != 1
    ):
        # Infra can be mistyped secret material; never echo rejected values.
        raise ProvisioningError(
            "OSWORLD_ENABLE_PROXY requires benchmark_compute scope and exactly true or false"
        )
    return policies[0].value == "true"


def validate_proxy_config_file(
    infra_values: tuple[ScopedInfraValue, ...], *, enable_proxy: bool = False
) -> str | None:
    """Validate the upstream proxy-pool config path, or explain its absence.

    Upstream resolves ``PROXY_CONFIG_FILE`` through ``os.getenv`` with a
    CWD-RELATIVE default and loads it at module import, swallowing every
    failure into a log line: a missing or malformed file yields an EMPTY pool
    and the episode dies at ``reset_start`` with "No proxy available from proxy
    pool" -- after the VM is allocated and billed. So this validates before
    allocation, where a failure costs nothing, and requires an ABSOLUTE path:
    a relative one would be resolved against whatever CWD the ``-I`` worker
    happens to inherit, which is exactly the bug being fixed.

    NOT a guarantee about the bytes upstream will load. This checks a PATH, and
    upstream re-reads that path later, so the file can be replaced, truncated,
    or chmod-ed in between; upstream also loads a MIXED file partially, leaving
    a silently degraded pool rather than an empty one. Closing that window
    would mean passing contents rather than a path, which upstream's
    import-time ``os.getenv`` read gives us no way to do. What this does buy is
    that the ordinary failures -- wrong path, unreadable file, wrong shape --
    stop being discovered after the VM is billed.

    Returns the validated path, or None when the input is absent. Absence is
    only an error when the episode actually needs a proxy; that check belongs
    to the caller, which knows the task's proxy hint and the policy override.
    """

    entries = [item for item in infra_values if item.name == "PROXY_CONFIG_FILE"]
    if not entries:
        if enable_proxy:
            raise ProvisioningError(
                "this task needs a system proxy but PROXY_CONFIG_FILE was not supplied; "
                "pass an absolute path to an upstream proxy-pool JSON file, or set "
                "OSWORLD_ENABLE_PROXY=false to select upstream's system-disabled mode"
            )
        return None
    if len({item.value for item in entries}) != 1:
        raise ProvisioningError("PROXY_CONFIG_FILE was supplied with conflicting values")
    if any(item.purpose != "benchmark_compute" for item in entries):
        raise ProvisioningError("PROXY_CONFIG_FILE requires benchmark_compute scope")

    path = entries[0].value
    if not os.path.isabs(path):
        # Never echo the value: an operator can mistype a credentialed URL here.
        raise ProvisioningError("PROXY_CONFIG_FILE must be an absolute path")
    # Refuse a non-regular file WITHOUT a TOCTOU window, using the same idiom
    # as ``ecosystem_instructions._read_instruction_file`` and
    # ``evidence/store.py`` rather than inventing a second one. A plain
    # ``isfile`` then ``open`` still races: a regular file swapped for a FIFO
    # in between reaches the blocking open, and an ``O_RDONLY`` open on a FIFO
    # blocks in the kernel until a writer appears -- so ``prepare`` hangs with
    # no timeout above it, which is a strictly worse failure than a refusal and
    # far harder to attribute. ``O_NONBLOCK`` is load-bearing, not tidiness: it
    # makes the open return a descriptor immediately so ``S_ISREG`` is
    # reachable at all. Regular files are unaffected by the flag, and it
    # follows symlinks, so a symlink TO a regular file still works.
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as exc:
        raise ProvisioningError(
            f"PROXY_CONFIG_FILE is not readable ({exc.__class__.__name__})"
        ) from None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ProvisioningError("PROXY_CONFIG_FILE must name a regular file")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(_PROXY_CONFIG_MAX_BYTES + 1)
    except OSError as exc:
        raise ProvisioningError(
            f"PROXY_CONFIG_FILE is not readable ({exc.__class__.__name__})"
        ) from None
    finally:
        os.close(descriptor)
    if len(raw) > _PROXY_CONFIG_MAX_BYTES:
        raise ProvisioningError("PROXY_CONFIG_FILE is larger than the supported ceiling")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProvisioningError("PROXY_CONFIG_FILE is not valid UTF-8 JSON") from None
    # Mirror ProxyPool.load_proxies_from_file: a list of objects with host+port.
    # Upstream would accept the file and silently load zero usable proxies; the
    # whole point of validating here is to refuse what it would swallow.
    if not isinstance(parsed, list) or not parsed:
        raise ProvisioningError("PROXY_CONFIG_FILE must be a non-empty JSON list")
    for entry in parsed:
        if not isinstance(entry, dict) or "host" not in entry or "port" not in entry:
            raise ProvisioningError("PROXY_CONFIG_FILE entries need 'host' and 'port'")
    return path


def resolve_evaluator_tool_path(
    infra_values: tuple[ScopedInfraValue, ...],
    *,
    forbidden_roots: tuple[str, ...],
) -> tuple[str, ...] | None:
    """``EVALUATOR_TOOL_PATH`` as the directories to append, or ``None`` when unset.

    WHY IT EXISTS. The worker's environment is constructed from a closed
    allowlist and has no PATH, so an evaluator that shells out to a host tool
    finds only what the interpreter's default search path holds. This is the
    declared way to widen that -- deliberately not a PATH passthrough, which
    would make the tool set depend on whichever shell launched the run and
    leave nothing in the bundle to say so.

    THE RULES, each for a reason:

    * every entry is absolute and already normalised (no ``..``, no trailing
      slash). The manifest stamps the value as REQUESTED -- there is no channel
      to read the applied one back -- so the only honest stamp is one where
      the two cannot differ;
    * every entry is an existing directory. A typo would otherwise be applied,
      stamped and silently contribute nothing, which is the failure this value
      exists to remove;
    * no entry is, or sits under, a ``forbidden_roots`` directory (the adapter
      workspace and the episode's own artifact root), compared after resolving
      symlinks. Those are where an episode's files land: a tool directory
      there would let a run's own output be executed as its evaluator's tool;
    * no empty entry. POSIX reads an empty PATH element as the current
      directory, and the worker's cwd is the episode scratch.

    Tool NAMES are deliberately not this function's business: which tools an
    evaluator wants is the task's affair, and the operator names directories.
    """

    entries = [item.value for item in infra_values if item.name == "EVALUATOR_TOOL_PATH"]
    if not entries:
        return None
    if len(entries) > 1:
        raise ProvisioningError("EVALUATOR_TOOL_PATH was supplied more than once")
    directories = tuple(entries[0].split(os.pathsep))
    roots = [os.path.realpath(root) for root in forbidden_roots]
    for directory in directories:
        if not directory:
            raise ProvisioningError(
                "EVALUATOR_TOOL_PATH has an empty entry (an empty PATH element means the "
                f"current directory); give {os.pathsep!r}-separated absolute directories"
            )
        if not os.path.isabs(directory) or os.path.normpath(directory) != directory:
            raise ProvisioningError(
                f"EVALUATOR_TOOL_PATH entry {directory!r} is not an absolute, normalised path"
            )
        if not os.path.isdir(directory):
            raise ProvisioningError(
                f"EVALUATOR_TOOL_PATH entry {directory!r} is not an existing directory"
            )
        real = os.path.realpath(directory)
        for root in roots:
            if os.path.commonpath([real, root]) == root:
                raise ProvisioningError(
                    f"EVALUATOR_TOOL_PATH entry {directory!r} is inside {root!r}, where this "
                    "episode's own files are written; name a directory outside it"
                )
    return directories


def _has(infra_values: tuple[ScopedInfraValue, ...], name: str) -> bool:
    # Delegates to _get so this module has ONE lookup rule: a second scan with
    # its own matching logic is how "present" and "readable" drift apart.
    return _get(infra_values, name) is not None


def _resolve_instance_type(
    task: TaskDescriptor,
    infra_values: tuple[ScopedInfraValue, ...],
) -> str:
    """``AWS_INSTANCE_TYPE`` > the task's own pin > the release default.

    WHY THIS EXISTS. Five paid episodes died on
    ``ObservationError: environment returned no screenshot frame``. The cause
    was measured, not guessed: the default ``t3.xlarge`` is a BURSTABLE
    instance, and at the failure moment CloudWatch reported CPUCreditBalance
    4.2 with CPUSurplusCreditBalance 0.0 while CPU sat at 10.3% -- throttled
    to its baseline, not idle. A starved guest cannot answer its screenshot
    HTTP server, so the episode dies at step 9-32 having already spent
    $0.12-$0.32, and AWS status checks stay "ok" throughout because from the
    hypervisor's side nothing is wrong. Swapping to a non-burstable family
    (m5/c5) is the fix, and it has to be reachable WITHOUT editing task files:
    those are content-hash verified against the release pin, so editing one
    invalidates the very digest that makes a score reproducible.

    WHY THE OVERRIDE BEATS A TASK'S OWN PIN. A task pins ``instance_type``
    for a task-specific reason (a heavy build wants more cores), which argues
    for deferring to it. It loses anyway, because the two knobs answer
    different questions: the task author chose a SIZE against hardware they
    could reach, while the operator is working around an INFRASTRUCTURE
    failure that author never saw and cannot fix from inside a hash-pinned
    file. An override that a task pin could veto would silently fail exactly
    on the tasks most likely to be starved -- the ones heavy enough to pin a
    bigger box -- which is the opposite of the intent. The override is opt-in
    and absent by default, so this precedence is unreachable unless an
    operator deliberately supplied it; omitting the value reproduces the
    previous behaviour exactly, which is what keeps a default run comparable.

    Because the override changes the hardware a score was produced on, the
    host stamps it into the evidence manifest's metadata (see
    ``scripts/run_episode.py``), so a run on non-default hardware is
    disclosable from the bundle alone rather than only from operator memory.
    """

    override = _get(infra_values, "AWS_INSTANCE_TYPE")
    if override is not None:
        # Rejected, never ignored -- the asymmetry with ``image`` above is
        # deliberate. An invalid ``task.image`` falls back to the manifest AMI
        # because the task file is hash-pinned and the adapter cannot correct
        # it. An invalid override is something the operator typed seconds ago
        # and can fix; quietly discarding it would launch the burstable
        # default they were trying to escape and destroy more paid episodes
        # with no signal that the knob never took effect.
        if not _INSTANCE_TYPE_RE.fullmatch(override):
            raise ProvisioningError(
                f"AWS_INSTANCE_TYPE {override!r} is not a valid EC2 instance type "
                "(expected '<family>.<size>', e.g. 'm5.xlarge')"
            )
        return override
    return task.instance_type or _DEFAULT_INSTANCE_TYPE


def _resolve_root_volume(
    task: TaskDescriptor,
    infra_values: tuple[ScopedInfraValue, ...],
) -> tuple[int | None, VolumeSource | None]:
    """Root volume size in GiB and its source: the task's pin, else the override.

    Returns ``(size, source)``: ``(task.volume_size, "task")`` when the task
    declares one, else ``(override, "override")`` when ``AWS_ROOT_VOLUME_SIZE``
    is set, else ``(None, None)``.

    WHY THIS KNOB EXISTS. Every OSWorld episode died at roughly the same
    WALL-CLOCK time -- 7 of 8 runs first failed in a 424-466s window --
    regardless of how much work the agent had done (16-32 steps) and on both
    t3.xlarge and m5.xlarge. Instrumenting the guest's own control server
    showed the root filesystem filling on a clock rather than on workload:

        t+54s .. t+342s : 93% used, 2.2 GB free   (stable)
        t+363s          : 95%
        t+383s          : 100% used, 0 bytes free
        t+424s          : first ObservationPhaseError, "no screenshot frame"

    OSWorld starts an ``x11grab`` ffmpeg screen recorder in the guest on reset.
    Its measured fill rate is ~6.8 MB/s (~410 MB/min) against only ~2.2 GB free
    at launch, so the disk exhausts in ~330s on every run. A disk at 0 bytes
    cannot write a screenshot, which is exactly the observed failure. This also
    explains why AWS_INSTANCE_TYPE changed nothing: the recorder's rate does not
    depend on CPU, and the volume is identical on either instance type.

    WHY IT IS INFRA RATHER THAN A TASK FIELD. Same reason as AWS_INSTANCE_TYPE:
    task files are content-hash verified against the release pin, so growing
    ``volume_size`` there invalidates the very digest that makes a score
    reproducible. The operator needs a knob reachable from outside the pin.

    THE TASK'S OWN PIN WINS; THE OVERRIDE ONLY FILLS TASKS THAT DECLARE NONE.
    This is upstream's precedence exactly, and it differs from
    ``_resolve_instance_type`` on purpose. The pinned release (OSWorld-V2.1 @
    3d778a3) resolves ``example.get("volume_size")`` first and falls back to
    the run-level ``--volume_size`` only when that is None
    (``scripts/python/run_multienv_gpt_response_api.py:430-432``; the flag's
    help text is "Default root volume size in GB for tasks without their own
    volume_size"), and since ``guest_disk`` now GROWS the filesystem into the
    requested volume, the size is a resource the agent can use: an override
    that beat a task's pin would hand that task a disk upstream never would
    (task_033 declares 50 GiB; an override of 120 would have granted 120). An
    earlier revision let the override win, reasoning that it worked around an
    infrastructure failure; that reasoning held only while the volume was
    inert (the filesystem never grew, so the size changed nothing the agent
    could reach).

    THE FAITHFUL CONFIGURATION SETS NO OVERRIDE: upstream's documented run
    passes no ``--volume_size`` (default None), so 18 of v2.1's 108 tasks get
    their declared size and the other 90 the AMI default, ungrown. Setting the
    override grants extra disk to the non-declaring tasks; ``run_episode.py``
    stamps it as ``aws_root_volume_size_override`` and ``guest_disk`` records
    the source per episode, and a run that sets it must disclose it as a
    deviation.

    The override is VALIDATED even when the task's pin wins: a malformed value
    is something the operator typed and can fix, and accepting it silently
    because this particular task happened not to read it would leave the
    typo to surface on the next task that does.
    """

    override = _get(infra_values, "AWS_ROOT_VOLUME_SIZE")
    size = _parse_root_volume_override(override) if override is not None else None
    if task.volume_size is not None:
        return task.volume_size, "task"
    if size is not None:
        return size, "override"
    return None, None


def _parse_root_volume_override(override: str) -> int:
    """``AWS_ROOT_VOLUME_SIZE`` as a whole number of GiB, or ProvisioningError."""

    # Rejected, never ignored -- the same asymmetry with ``image`` that
    # _resolve_instance_type documents. Quietly discarding a malformed value
    # would launch the 2.2 GB-free default the operator was escaping and lose
    # another paid episode at t+424s with no signal the knob never took effect.
    #
    # Validated by PARSING rather than by a regex: for an integer the parser is
    # the validator, and a bare int() is too permissive on its own -- it accepts
    # "+40", " 40 ", "4_0" and non-ASCII digits, none of which an operator meant
    # to type. Requiring the string to be exactly its own ASCII digits rejects
    # those along with "40.5", "1e3", "0x28" and "-1", and leaves int() total.
    if not (override.isascii() and override.isdigit()):
        raise ProvisioningError(
            f"AWS_ROOT_VOLUME_SIZE {override!r} is not a whole number of GiB "
            "(expected a plain positive integer, e.g. '80')"
        )
    size = int(override)
    if not _MIN_ROOT_VOLUME_GB <= size <= _MAX_ROOT_VOLUME_GB:
        raise ProvisioningError(
            f"AWS_ROOT_VOLUME_SIZE {size} GiB is out of range "
            f"({_MIN_ROOT_VOLUME_GB}-{_MAX_ROOT_VOLUME_GB} GiB); the provider pins "
            "gp3, whose maximum volume size is 16384 GiB"
        )
    return size


def _get(infra_values: tuple[ScopedInfraValue, ...], name: str) -> str | None:
    for value in infra_values:
        if value.name == name:
            return value.value
    return None
