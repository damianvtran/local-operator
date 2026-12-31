"""Which provider a remote run declares, and why it is not this device's choice.

A REMOTE RUN ALWAYS DECLARES ``radient`` HOSTING. The far end runs the task under
a run token Radient issues to a host RADIENT OPERATES: a hosting value is the
token's destination as much as the model's, so naming any other provider would
address that token to a third party. Radient's own deployment enforces this at
admission (its remote-compute server admits only the ``radient`` hosting), and
the refusal there is a 400 ``invalid_request`` that reads like a client bug —
which is exactly what filling the field from this device's local model config
used to produce. So the field is decided here, once, for every surface.

THE DEVICE'S CONFIG IS NOT AN INPUT. ``hosting``/``model_name`` in
``config.yml`` describe what THIS machine runs locally and which provider keys it
holds; a remote run inherits neither. Reading them here is how a device set to
``anthropic``/``claude-opus-5-5`` sent a body Radient refused.

THE MODEL IS THE OPERATOR'S OR ``auto``. ``--model`` is a real choice about the
work and travels as given; everything else is left to the far end, which knows
which models it serves.

WHY A REFUSAL AND NOT A SILENT REWRITE. An explicit ``--hosting anthropic`` is
an instruction this surface cannot follow, and quietly running the job on a
different provider than the one asked for is the failure mode the CLI's
``LOCAL_ONLY_FLAGS`` list exists to avoid. It is refused before a request is
composed, with the remedy in the sentence the caller owns (i18n key
``wire.remote_compute.hosting_radient_only``).

IMPORTS ARE STDLIB ONLY, beside ``arguments.py``: this is imported by the exec
entry path's remote branch and by the desktop route.
"""

from __future__ import annotations

#: The one hosting a remote run may declare; see the module docstring.
REMOTE_HOSTING = "radient"

#: What the far end runs when the operator names no model.
REMOTE_DEFAULT_MODEL = "auto"

#: Provider ids whose ``ModelSpec.model_id`` IS a Radient Pass ``/v1/models`` id.
#: ``radient`` is the browser sign-in, ``radient-key`` its API-key flavour; both
#: address the same catalogue, so a session on either names a model a Radient
#: Cloud session can actually run.
RADIENT_MODEL_PROVIDERS: tuple[str, ...] = ("radient", "radient-key")

#: ``ModelSpec.model_id`` a cloud facade shows when the session summary carries no
#: usable model. A display stand-in, never a ``/v1/models`` id and never a create
#: model: sending it would be the same class of defect as ``radient/<leaf>``.
CLOUD_MODEL_UNKNOWN = "radient-cloud"


class RemoteHostingRefused(ValueError):
    """An explicit hosting this surface cannot send a remote run to.

    Carries the offered value so the caller can name it back to the operator: the
    sentence itself belongs to the surface (the CLI's keyed message), not here.

    A ``ValueError`` so existing ``except ValueError`` refusals on the remote path
    keep reporting this as a refused invocation rather than a crash.
    """

    def __init__(self, hosting: str) -> None:
        self.hosting = hosting
        super().__init__(
            f"a remote run uses {REMOTE_HOSTING} hosting, so {hosting!r} cannot be sent"
        )


def remote_hosting_model(
    *, hosting: str | None = None, model: str | None = None
) -> tuple[str, str]:
    """The ``(hosting, model)`` pair a remote run declares.

    ``hosting`` may be absent or ``radient`` and nothing else. Comparison is
    case-insensitive after stripping: ``--hosting Radient`` names the same
    provider, and refusing it would be a spelling lesson rather than a rule. An
    empty string is treated as absent — it names no provider — matching how the
    exec parser's other optional strings read "not passed".

    ``model`` is stripped and passed through, with
    :data:`REMOTE_DEFAULT_MODEL` when it is absent or empty.
    """
    offered = (hosting or "").strip()
    if offered and offered.lower() != REMOTE_HOSTING:
        raise RemoteHostingRefused(offered)
    return REMOTE_HOSTING, (model or "").strip() or REMOTE_DEFAULT_MODEL


def _strip_radient_namespace(value: str) -> str:
    model_id = value.strip()
    for provider in RADIENT_MODEL_PROVIDERS:
        prefix = f"{provider}/"
        while model_id.casefold().startswith(prefix):
            model_id = model_id[len(prefix) :].strip()
    return model_id


def radient_model_id(value: str | None) -> str | None:
    """A Radient Pass ``/v1/models`` id with no provider namespace in front.

    A namespace (``radient/deepseek/deepseek-v4-pro``) is how THIS device spells
    a selector; the catalogue id it names (``deepseek/deepseek-v4-pro``) carries
    none of ours, and a slash inside it belongs to the id itself
    (``anthropic/claude-sonnet-5.6`` is one id, not a prefix). Cloud sessions an
    older build created stored the prefixed spelling verbatim, so the namespace
    is stripped rather than trusted. Empty and the facade's display placeholder
    name no model at all and answer ``None``.
    """
    model_id = _strip_radient_namespace(value or "")
    if not model_id or model_id.casefold() == CLOUD_MODEL_UNKNOWN.casefold():
        return None
    return model_id


def is_radient_namespaced(value: str | None) -> bool:
    """Whether ``value`` carries our own provider namespace in front.

    Only an older build's cloud create ever wrote that spelling into a stored
    cloud model; it is not a catalogue id, so the cloud facade degrades it like
    any other unreadable model instead of mistaking its leaf for a model.
    """
    lowered = (value or "").strip().casefold()
    return any(lowered.startswith(f"{provider}/") for provider in RADIENT_MODEL_PROVIDERS)


def cloud_session_model(
    *,
    chosen: str | None = None,
    provider: str | None = None,
    model_id: str | None = None,
) -> str | None:
    """The model a Radient Cloud create declares, or ``None`` for the server default.

    ``chosen`` is the operator's explicit choice on the create command and
    travels as given (normalised). With no choice, the model of the session the
    command was typed in is carried over ONLY when that session runs on Radient
    Pass: for any other provider ``provider/model_id`` is a local selector, not
    a catalogue id, and a cloud session created with it fails every turn on a
    provider 500 (``deepseek/deepseek-flash``, measured E2E-P6). ``None`` omits
    the field, which the server resolves to its cloud default (``auto``, itself
    a catalogue id).
    """
    explicit = radient_model_id(chosen)
    if explicit:
        return explicit
    if (provider or "").strip().casefold() not in RADIENT_MODEL_PROVIDERS:
        return None
    return radient_model_id(model_id)


__all__ = [
    "CLOUD_MODEL_UNKNOWN",
    "RADIENT_MODEL_PROVIDERS",
    "REMOTE_DEFAULT_MODEL",
    "REMOTE_HOSTING",
    "RemoteHostingRefused",
    "cloud_session_model",
    "is_radient_namespaced",
    "radient_model_id",
    "remote_hosting_model",
]
