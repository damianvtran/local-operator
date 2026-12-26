"""Built-in agent role display labels for ephemeral human-facing paint.

Only the thirteen built-in delegation role identifiers translate, and only at
the render point: canonical IDs stay English on the wire, in ``task(agent=...)``,
slash command tokens and stored profile ``label`` values, while custom profile
names (``changelog-writer``), team launch prefixes (``team:pod``) and unknown
strings pass through byte-identical.

Resolution is dynamic per call through :mod:`local_operator.i18n.text` (never
materialised into module-level string constants), so a live locale switch or the
``LOP_I18N=0`` kill switch is honoured on the next paint. Raw helpers return
un-isolated text; :func:`role_paint_text` projects bidi isolates from actual
source provenance only at a plain-text TUI paint boundary (English fallback
stays un-isolated and byte-identical even under an RTL preference).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from rich.cells import cell_len

from .display import isolated_status_text
from .keys import tui_roles
from .messages import Msg, RenderedMessage
from .text import tr, tr_record

_NAMESPACE = "tui.roles"

#: Canonical role ID -> generated zero-arg ``Msg`` factory. Static callable
#: references (never hand-written message-key strings) so typecheckers reject a
#: renamed or removed generated function and string IDs never reach ``t`` raw.
BUILTIN_ROLE_IDS: dict[str, Callable[[], Msg]] = {
    "task": tui_roles.task,
    "aida": tui_roles.aida,
    "architect": tui_roles.architect,
    "coder": tui_roles.coder,
    "copy-reviewer": tui_roles.copy_reviewer,
    "designer": tui_roles.designer,
    "librarian": tui_roles.librarian,
    "manager": tui_roles.manager,
    "qa-tester": tui_roles.qa_tester,
    "reviewer": tui_roles.reviewer,
    "scout": tui_roles.scout,
    "tui-designer": tui_roles.tui_designer,
    "ux-reviewer": tui_roles.ux_reviewer,
}

_resolve = tr(_NAMESPACE)
_resolve_record = tr_record(_NAMESPACE)


def role_display_label(role_id: str) -> str:
    """Raw localized display label for a built-in role, else ``role_id`` itself.

    No bidi controls are added here; use :func:`role_paint_text` for a terminal
    paint slot. Never raises on any input and never returns an empty label in
    place of a non-empty ``role_id``.
    """
    factory = BUILTIN_ROLE_IDS.get(role_id) if isinstance(role_id, str) else None
    if factory is None:
        return role_id
    try:
        rendered = _resolve(factory())
    except Exception:  # noqa: BLE001 — display labels must never break a render
        return role_id
    return rendered or role_id


def role_rendered(role_id: str) -> RenderedMessage | None:
    """``tr_record`` result (text + actual source locale) for a built-in role.

    Returns ``None`` for non-built-in IDs so callers keep their literal string
    (or ``source_locale=None`` opaque treatment) untouched.
    """
    factory = BUILTIN_ROLE_IDS.get(role_id) if isinstance(role_id, str) else None
    if factory is None:
        return None
    try:
        return _resolve_record(factory())
    except Exception:  # noqa: BLE001 — never raise into a paint loop
        return None


def role_paint_text(role_id: str) -> str:
    """Paint-ready role text with RLI/PDI only when source provenance is RTL.

    English fallback under an Urdu/Arabic preference carries ``source_locale``
    ``"en"`` and therefore stays byte-identical. Catalogue text carrying control
    sequences fails projection closed back to the safe ASCII ``role_id``.
    """
    record = role_rendered(role_id)
    if record is None:
        return role_id
    try:
        return isolated_status_text(record) or role_id
    except ValueError:
        return role_id


def capped_role_text(role_id: str, cap: int) -> str:
    """Fixed-cell role label bounded by ``cap`` cells, falling back to the key.

    Mirrors :func:`local_operator.display_labels.capped_display_form`'s rule for
    fixed cells that truncate rather than wrap: an over-cap label falls back to
    the raw key rather than being cut mid-word. Zero-width bidi isolates cost no
    cells under :func:`rich.cells.cell_len`. Non-built-in IDs return unchanged.
    """
    if not isinstance(role_id, str) or role_id not in BUILTIN_ROLE_IDS:
        return role_id
    painted = role_paint_text(role_id)
    if cell_len(painted) <= cap:
        return painted
    return role_id


@lru_cache(maxsize=32)
def _seed_label(role_id: str) -> str:
    """Packaged canonical English seed label (immutable package metadata).

    Caches only the English frontmatter ``label`` — never localized output — so
    repeated listing paints do not re-glob and re-parse seed files every frame.
    """
    # Lazy import: eager display_labels pulls the org_chart closure onto tui.app.
    from local_operator.display_labels import default_label

    if role_id not in BUILTIN_ROLE_IDS:
        return ""
    try:
        from local_operator.agent_profiles import load_seed

        seed = load_seed(role_id)
        if seed is not None and seed.label:
            return str(seed.label)
    except Exception:  # noqa: BLE001 — seed metadata is a best-effort hint
        pass
    return default_label(role_id)


def is_unretitled_role_label(role_id: str, label: str) -> bool:
    """Whether ``label`` is empty or still the built-in canonical English label.

    A user-retitled built-in role (``label`` naming something else) returns
    ``False`` so its chosen label keeps the existing ``display_form`` behaviour.
    """
    if not isinstance(role_id, str) or role_id not in BUILTIN_ROLE_IDS:
        return False
    if not label:
        return True
    from local_operator.display_labels import default_label

    folded = label.casefold()
    return folded in {
        _seed_label(role_id).casefold(),
        default_label(role_id).casefold(),
    }


def localized_role_form(name: str, label: str) -> str:
    """TUI-local display form for an agent row, localizing unretitled built-ins.

    For an unretitled built-in role, pairs the localized label with the raw key
    (``label (name)``) so the addressable key stays visible in listings (N1).
    Custom-retitled and non-built-in rows delegate to the shared frozen
    :func:`local_operator.display_labels.display_form` untouched.
    """
    if is_unretitled_role_label(name, label):
        # Paint-ready form isolates an RTL label (RLI…PDI) without touching
        # ``(name)``, which stays outside the isolate for LTR readers and bidi.
        localized = role_paint_text(name)
        if localized and localized != name:
            return f"{localized} ({name})"
        return name
    from local_operator.display_labels import display_form

    return display_form(name, label)


def localized_role_listing_form(name: str, label: str, *, cap: int | None = None) -> str:
    """``bounded_form`` over :func:`localized_role_form` keeping ``(name)`` on the line."""
    from local_operator.display_labels import AGENT_LISTING_CAP, bounded_form

    if cap is None:
        cap = AGENT_LISTING_CAP
    bounded = bounded_form(localized_role_form(name, label), name, cap=cap)
    # ``bounded_form`` slices ``form[:room]`` by code point and can cut an RTL
    # label between RLI and PDI. Close only a cut isolate (net open depth) before
    # the ellipsis so the pair stays balanced and ``(name)`` stays outside it.
    net = sum(bounded.count(c) for c in ("\u2066", "\u2067", "\u2068")) - bounded.count("\u2069")
    if net > 0 and "…" in bounded:
        head, sep, tail = bounded.partition("…")
        closing = "\u2069" * net
        return f"{head}{closing}{sep}{tail}"
    return bounded


class LocalizedRoleText(str):
    """A ``str`` display form carrying its raw ``(name, label)`` pair.

    Settings keeps one agent snapshot list identity across language switches
    without re-enumerating the registry (an explicit no-registry-I/O contract).
    Carrying the raw pair on the string keeps every ``str`` comparison and type
    check identical while letting settings re-compose at paint time.
    """

    role_name: str
    role_label: str

    def __new__(cls, rendered: str, name: str, label: str) -> LocalizedRoleText:
        obj = super().__new__(cls, rendered)
        obj.role_name = name
        obj.role_label = label
        return obj

    def __getnewargs__(self) -> tuple[str, str, str]:
        # str subclasses need __getnewargs__ to reconstruct via __new__ on
        # copy.deepcopy / pickle instead of failing on __new__'s extra args.
        return (str(self), self.role_name, self.role_label)


def relocalized_agent_display(value: str) -> str:
    """Re-compose a :class:`LocalizedRoleText` in the active locale, else pass through."""
    if isinstance(value, LocalizedRoleText):
        return localized_role_form(value.role_name, value.role_label)
    return value
