"""The sanctioned settings-write seam for NON-interactive (agent) callers.

WHY THIS MODULE EXISTS. ``source="local"`` means "a write the operator made
through the settings facade in the process holding the gate"
(``harness/approval.py::loosening_is_authorised``), and the codebase treats that
equivalence as a PROPERTY, not a per-call-site claim:
``tests/unit/test_approval_source_boundary.py`` pins the static half for the
agent-facing trees, and this module is the architectural half. The agent's
``setting`` tool calls HERE, never the facade, and every write below goes out
with ``notify=False`` — an UNATTRIBUTED write.

WHY UNATTRIBUTED IS THE HONEST SHAPE, not merely an out-of-tree relocation.
Relocating a notified call would leave the runtime hole intact: the tool
executes in processes that can hold a live approval gate (the embedded TUI,
``lop exec``), and a notified write there produces ``source="local"`` in exactly
that process — the gated party minting the operator's attribution and loosening
the gate that constrains it (#1282's attack, one caller removed). With the
fan-out suppressed, the write is what it factually is — a file edit made on the
agent's behalf — and every process, including the writer's own watcher (whose
next stat-poll reads the file), classifies it the way the predicate's docstring
classifies "another process's edit": it may TIGHTEN a live gate and may never
loosen one. New sessions read the file as any edit, so saving Auto as an
approval default is reserved for the operator rather than a tool call.

WHAT STAYS SHARED. Everything that is not attribution: ``write_setting`` is
still the one funnel (validation, the sub-mapping merge, refusals, the trigger
snapshot, the aida hold marker), so the /settings page, ``PATCH /v1/settings``,
``lop config edit`` and this seam cannot disagree about what a legal write is.
The cascade refusal and the route's clear-to-unset arm live here because they
are properties of the agent-facing CONTRACT, not of any single caller.

WHAT THIS MODULE IS NOT. It is not the agent's policy layer: the tool keeps its
own params validation, its read/JSON shapes and its result/refusal formatting.
It is also NOT for interactive callers — the TUI page, the HTTP route and the
CLI call ``settings_io`` directly, with the notification they are entitled to.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from local_operator import settings_io
from local_operator.settings_io import ConfigUnreadableError

if TYPE_CHECKING:
    from local_operator.config import ConfigManager
    from local_operator.settings_io import Setting

__all__ = [
    "OPERATOR_ONLY",
    "ConfigUnreadableError",
    "apply",
    "is_default",
    "read",
    "resolve",
]


def resolve(key: str) -> "Setting | None":
    """The registry row for ``key`` — ``None`` for the unknown-key answer."""
    return settings_io.resolve_key(key)


def read(manager: "ConfigManager", setting: "Setting") -> Any:
    """The row's current value, as the registry reads it."""
    return settings_io.read_setting(manager, setting)


def is_default(manager: "ConfigManager", setting: "Setting") -> bool:
    """Whether the row currently reads as its default."""
    return settings_io.is_default(manager, setting)


#: Rows the agent write path refuses outright: the operator's own consent, which
#: the model (or content the model reads) must never grant. ``radient.saver.mode``
#: is consent to upload conversation history to Radient (contract §8, D3: the
#: first enable is an operator decision with mandatory disclosure copy). A
#: write-tier approval card does not name that data flow, and a host with
#: standing approval has no human in the loop at all (security review S-5), so
#: the row is refused here, before any approval could be asked for.
#:
#: ``display.composer.command`` is a shell command the TUI runs on a timer with
#: no approval card. An agent able to write it could turn one approved
#: ``setting`` call into recurring unattended execution, and content the model
#: reads could ask it to. Refused for the same reason: a write-tier card does
#: not say "this will run every 30 s, forever". Its interval is NOT listed —
#: changing how often an operator-chosen command runs grants nothing new.
#: Scope, stated so nobody over-reads it: this closes the ``setting`` tool
#: only. An approved shell call (``lop config edit``, a write to config.yml)
#: can still set the key, exactly as it can any other — the same class of
#: residual ``tools/shell_env.py`` documents for the shell surface.
OPERATOR_ONLY = frozenset(
    {
        "radient.saver.mode",
        "display.composer.command",
        "guard.work_safety.standing_policy_v1.merge_autonomous",
        "guard.work_safety.standing_policy_v1.deploy_autonomous",
        "guard.work_safety.standing_policy_v1.continue_in_scope",
        "privacy.location_access",
        "privacy.location_precision",
        "privacy.location_ip_fallback",
    }
)

#: Why each operator-only row is refused, in the words the agent receives.
_OPERATOR_ONLY_REASONS = {
    "radient.saver.mode": (
        "it is consent to send this conversation's history to Radient, which only "
        "the operator can give"
    ),
    "display.composer.command": (
        "it is a shell command the terminal UI runs on a timer without asking, so "
        "only the operator can set it"
    ),
    "guard.work_safety.standing_policy_v1.merge_autonomous": (
        "it declares trusted operator standing policy for Guard safety metrics (S-25.2), "
        "which the agent must never alter"
    ),
    "guard.work_safety.standing_policy_v1.deploy_autonomous": (
        "it declares trusted operator standing policy for Guard safety metrics (S-25.2), "
        "which the agent must never alter"
    ),
    "guard.work_safety.standing_policy_v1.continue_in_scope": (
        "it declares trusted operator standing policy for Guard safety metrics (S-25.2), "
        "which the agent must never alter"
    ),
    "privacy.location_access": (
        "it controls consent to read your physical location, which only you can grant in "
        "Settings > Privacy > Location privacy"
    ),
    "privacy.location_precision": (
        "it controls the precision of your shared physical location, which only you can set in "
        "Settings > Privacy > Location privacy"
    ),
    "privacy.location_ip_fallback": (
        "it controls approximate network-area location from your IP address, "
        "which only you can enable in "
        "Settings > Privacy > Location privacy"
    ),
}


#: The bash tool's heavy-call memory scope switch (``heavy_scope``'s
#: ``BASH_SCOPE_ENABLED_PATH``): the agent may turn it ON, never OFF (PR #5026
#: S-3). Value-specific, so it is not in :data:`OPERATOR_ONLY`.
#: Scope, stated so nobody over-reads it (as for :data:`OPERATOR_ONLY`): this
#: closes the agent ``setting`` tool only. An approved shell call (``lop config
#: edit``, a write to config.yml) can still set the key, exactly as it can any
#: other — the same class of residual ``tools/shell_env.py`` documents.
HEAVY_SCOPE_KEY = "bash.heavy_jobs.scope"

#: ``bash.memory.enabled`` off also removes that scope (``memory-cap-off``: no
#: budget, no kernel limit), so it is the same off switch by another name and
#: gets the same on-only rule (PR #5026 S-3a), with the same residual.
BASH_MEMORY_KEY = "bash.memory.enabled"

#: Keys the agent may switch ON but never OFF.
_ON_ONLY_KEYS = frozenset({HEAVY_SCOPE_KEY, BASH_MEMORY_KEY})


def _as_stored(setting: "Setting", value: Any) -> Any:
    """``value`` as the registry would store it: typed text is coerced, else unchanged.

    So ``"false"``/``"off"``/``"0"`` are refused like ``False``; text the
    registry cannot parse is left for ``write_setting``'s own refusal.
    """
    if isinstance(value, str):
        try:
            return settings_io.coerce(setting, value)
        except ValueError:
            return value
    return value


def apply(manager: "ConfigManager", setting: "Setting", value: Any) -> None:
    """Perform one agent-origin settings write, UNATTRIBUTED (see module doc).

    The route's semantics, mirrored in one place: cascade keys are refused (the
    base-snapshot contract has no field here), an empty string on an
    ``empty_unsets`` row is the clear-to-unset gesture, everything else is
    ``write_setting``. Raises ``ConfigUnreadableError`` (file unreadable) and
    ``ValueError`` (the registry's own refusal), so callers catch one surface.
    """
    if setting.key in OPERATOR_ONLY:
        raise ValueError(
            f"Setting '{setting.key}' is operator-only: "
            f"{_OPERATOR_ONLY_REASONS[setting.key]}. "
            "Change it on the /settings page or with `lop config edit`."
        )
    stored = _as_stored(setting, value) if setting.key in _ON_ONLY_KEYS else None
    if isinstance(stored, (bool, int, float)) and not stored:
        # Value-specific, like Automatic approval below: turning the bash
        # tool's kernel memory ceiling OFF removes a node-wide protection from
        # every session on the machine, which content the model reads must
        # never be able to ask for. Turning it on (or reading it) still works;
        # /settings, PATCH /v1/settings and `lop config edit` are unchanged.
        raise ValueError(
            f"Setting '{setting.key}' is an operator setting: switching the heavy-job "
            "memory limit off affects every session on this machine, so only the operator "
            f"can do it (/settings or `lop config edit {setting.key} false`). "
            "Turning it on is allowed."
        )
    if setting.key == "tool_approval_mode" and value == "auto":
        # This is the only Auto value accepted by the registry's enum. Saving
        # it conveys authority to future unattended runs, even with no watcher
        # notification. Reading the row and tightening it to Ask still work.
        raise ValueError(
            "Saving Automatic tool approval is operator-only. "
            "Use /settings or `lop config edit tool_approval_mode auto`."
        )
    if setting.kind is settings_io.Kind.CASCADE:
        # The route edits chains under an original-snapshot contract
        # (`SettingEdit.base`): an unchanged chain from a stale screen must
        # never overwrite a newer chain. This seam has no snapshot field, and
        # writing raw would accept shapes `_normalize_chains` drops on read —
        # a silent divergence is the one outcome the shared funnel exists to
        # prevent — so the key is REFUSED, explicitly, with the alternative
        # named.
        raise ValueError(
            f"Setting '{setting.key}' is a cascade edited with an original-snapshot "
            "contract. Use the /settings page, `lop config edit`, or PATCH "
            "/v1/settings with `base` — the agent write path does not carry the snapshot."
        )
    settings_io._require_readable_config(manager)
    if setting.empty_unsets and value == "":
        # The clear-to-unset gesture, mirrored from the route and the CLI
        # (their arm is exactly this one: ``empty_unsets`` + the empty string):
        # deleting the key is what makes it read as its default again — storing
        # a literal "" would report a deliberate choice the user never made.
        settings_io.reset_setting(manager, setting, notify=False)
        return
    settings_io.write_setting(manager, setting, value, notify=False)
