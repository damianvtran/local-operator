"""Locale resolution: config -> ``LOP_LANG`` -> OS -> ``en`` (RFC §2.5, §6).

One function answers "what language is this process in", and every surface that
reads it — the capabilities route now; the TUI, `lop exec` and the SDK next —
must call THIS function rather than re-spelling the chain. The chain, highest
wins:

1. an explicit ``language`` config tag (``auto`` means "keep looking");
2. ``LOP_LANG`` — the per-call override for tests and `exec`;
3. the operating system;
4. ``en``.

Two filters apply to whatever the chain finds. A tag is first normalised to the
supported set (`fr-CA` -> `fr`; `zh*` -> `zh-CN`; `zh-TW`/`Hant` -> unsupported,
i.e. falls back to `en` per the RFC; anything else -> unsupported), and then
checked against the SHIPPED set — the locales the translation ledger has passed
(§6). A locale that exists but is not audited must never key a live surface, so
an unshipped candidate resolves to ``en``. Today the shipped set is ``en``
alone: the mechanism ships dark and a user cannot surprise themselves.

The OS readers are injectable so the truth table is testable without a
subprocess or a real preferences file: ``system``/``environ``/``home`` select
the branch inputs, and the macOS reader falls back to ``defaults read -g`` only
when the preferences plist itself is absent (a GUI-login read via `plistlib`
measures 1.8 ms against 290 ms for the subprocess — RFC §12 probe 13).
"""

from __future__ import annotations

import functools
import json
import os
import platform
import plistlib
import subprocess
from pathlib import Path
from typing import Any, Mapping, cast

#: The consumer default for the ``language`` config key. Lives HERE, beside the
#: resolver that reads the key, and is what `_consumer_defaults` in
#: `tests/unit/test_settings_io.py` compares the registry row against.
DEFAULT_LANGUAGE = "auto"

#: The config key itself (top-level scalar in `config.yml`).
CONFIG_KEY = "language"

#: The full supported value space, in the RFC's order. Membership here is
#: NECESSARY for a tag to survive normalisation; SHIPMENT (the ledger) decides
#: whether it can be selected — see :func:`shipped_locales`.
SUPPORTED_LOCALES = ("en", "fr", "es", "zh-CN", "ru", "vi", "ur", "hi", "ar", "ko", "pt", "uk")

#: Right-to-left scripts among the supported locales. Consumers that project
#: bidi isolates or choose page direction key off this set (or
#: :func:`locale_direction`) rather than naming ``ur`` alone, which left Arabic
#: rendering without isolates once Arabic joined the supported set.
RTL_LOCALES: frozenset[str] = frozenset({"ur", "ar"})


def _data_path(name: str) -> Path:
    return Path(__file__).with_name("data") / name


@functools.lru_cache(maxsize=1)
def shipped_locales() -> tuple[str, ...]:
    """Locales the ledger has passed, from the generated ``data/shipped.json``.

    `en` is always shipped: it is the source locale and every fallback lands on
    it, so a missing or unreadable file degrades to ``("en",)`` rather than to
    an empty set that would make every resolution fail. Package data is immutable
    in a running generation: cache this hot-path input once; fixture tests that
    replace it can call ``shipped_locales.cache_clear()``.
    """
    try:
        data: Any = json.loads(_data_path("shipped.json").read_text(encoding="utf-8"))
        listed = data.get("locales", []) if isinstance(data, dict) else []
        picked = {loc for loc in listed if loc in SUPPORTED_LOCALES}
    except (OSError, ValueError):
        picked = set()
    picked.add("en")
    return tuple(locale for locale in SUPPORTED_LOCALES if locale in picked)


def is_shipped(locale: str) -> bool:
    """Exact generated membership, independent of disk availability or the kill switch."""
    return locale in shipped_locales()


def eligible_locale(locale: str | None) -> str:
    """Coerce public render/activation requests to English when not eligible.

    The operational kill switch applies even to explicitly pinned callers; it
    does not rewrite the generated ship set used by offline tooling.
    """
    if _kill_switch(None) or not locale or not is_shipped(locale):
        return "en"
    return locale


def normalise_locale(tag: str | None) -> str | None:
    """Map a locale tag to a supported locale, or None when unsupported.

    Region, script, encoding and modifier are stripped to the language
    (`en_US.UTF-8` -> `en`, `fr-CA` -> `fr`). Chinese maps to `zh-CN` except
    Traditional script and Taiwan, which v1 does not ship and which fall back
    to `en` by the RFC. (Hong Kong/Macau preferences ride the `zh*` branch
    under that literal rule; the wave review revisits them with the style
    guides.)
    """
    if not tag or not isinstance(tag, str):
        return None
    cleaned = tag.strip().split(".", 1)[0].split("@", 1)[0].replace("_", "-")
    if not cleaned:
        return None
    parts = cleaned.split("-")
    language = parts[0].lower()
    if language in ("c", "posix"):
        return None
    if language == "zh":
        modifiers = {part.lower() for part in parts[1:]}
        if "hant" in modifiers or "tw" in modifiers:
            return None
        return "zh-CN"
    return language if language in SUPPORTED_LOCALES else None


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def config_value() -> str | None:
    """Best-effort read of the ``language`` key, without destructiveness.

    Prefers a RUNNING config watcher's already-validated snapshot (dict access),
    mirroring ``tui.settings._load``. Otherwise reads the file through
    ``config.read_config_values`` — stat-memoised and side-effect-free, the same
    reader ``i18n.boot`` uses — and never builds a ``ConfigManager`` here: its
    constructor can move a malformed ``config.yml`` aside, and a resolution read
    must never be what renames a user's file (nor create the config directory).

    WHY ``is_polling`` AND NOT ``existing_watcher(...) is not None``. The server
    creates watchers it never starts (``process_watcher()`` at the settings
    route, the team bridge, the COS-name read: ``poll_now()`` once, no
    ``start()``). An unstarted watcher's ``values`` only moves on a local
    ``notify_local()`` (the in-process PATCH fast path), so a language change
    from the CLI/TUI/another client left every server surface — the
    ``/v1/capabilities`` language, the desktop feed ``config`` event, the
    sessions-list wake label — painting the old language until restart. Do NOT
    "fix" it with ``poll_now()`` here: ``_tick`` fans out to listeners and this
    is reached via ``asyncio.to_thread``.

    An unreadable/torn file reads as ``None`` -> "no language configured", so the
    chain falls through to ``LOP_LANG``/OS rather than raising.
    """
    try:
        from local_operator.config import read_config_values
        from local_operator.config_watch import existing_watcher
        from local_operator.paths import config_dir

        directory = config_dir()
        watcher = existing_watcher(directory)
        if watcher is not None and watcher.is_polling:
            value = watcher.values.get(CONFIG_KEY)
            return value if isinstance(value, str) else None
        values = read_config_values(directory)
        value = values.get(CONFIG_KEY) if isinstance(values, dict) else None
        return value if isinstance(value, str) else None
    except Exception:
        return None


def env_value(environ: Mapping[str, str] | None = None) -> str | None:
    """``LOP_LANG`` normalised, or None. Read per call so tests can flip it."""
    environ = os.environ if environ is None else environ
    return normalise_locale(environ.get("LOP_LANG"))


def os_language(
    *,
    system: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> str | None:
    """The OS language, or None when unsupported/undetectable.

    Injectable inputs keep the per-platform truth table testable: `system`
    selects the branch, `environ`/`home` feed it. The Windows reader is
    documented but unmeasured on this fleet (RFC §12's "uncertainties").
    """
    system = system if system is not None else platform.system()
    if system == "Darwin":
        return _macos_language(home if home is not None else Path.home())
    if system == "Windows":
        return _windows_language()
    return _posix_language(environ if environ is not None else os.environ)


def _posix_language(environ: Mapping[str, str]) -> str | None:
    """Linux/POSIX: ``LC_ALL`` > ``LC_MESSAGES`` > ``LANG`` > ``LANGUAGE`` list.

    A variable that does not normalise (e.g. ``LANG=de_DE``) falls THROUGH to
    the next source rather than stopping the chain — an unsupported preference
    should not silence a supported one behind it.
    """
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        tag = normalise_locale(environ.get(var))
        if tag is not None:
            return tag
    language = environ.get("LANGUAGE")
    if language:
        for entry in language.split(":"):
            tag = normalise_locale(entry)
            if tag is not None:
                return tag
    return None


def _macos_language(home: Path) -> str | None:
    """macOS: ``AppleLanguages`` from ``.GlobalPreferences.plist``.

    The plist is read with `plistlib` (stdlib); only its ABSENCE falls back to
    the ``defaults read -g`` subprocess. Entries are a preference LIST — the
    first supported one wins, so a user whose first language is unsupported
    (``de-DE``, then ``en-US``) still resolves to ``en``.
    """
    plist = home / "Library" / "Preferences" / ".GlobalPreferences.plist"
    try:
        with plist.open("rb") as handle:
            data = plistlib.load(handle)
        entries = data.get("AppleLanguages") if isinstance(data, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                tag = normalise_locale(entry if isinstance(entry, str) else None)
                if tag is not None:
                    return tag
            return None
    except (OSError, plistlib.InvalidFileException, ValueError):
        pass
    return _macos_defaults_language()


def _macos_defaults_language() -> str | None:
    """``defaults read -g AppleLanguages`` fallback: parse the quoted list."""
    try:
        result = subprocess.run(
            ["defaults", "read", "-g", "AppleLanguages"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        candidate = line.strip().rstrip(",").strip()
        if candidate.startswith('"') and candidate.endswith('"'):
            tag = normalise_locale(candidate[1:-1])
            if tag is not None:
                return tag
    return None


def _windows_language() -> str | None:
    """Windows: ``GetUserPreferredUILanguages``, then ``locale.getlocale()``.

    ctypes in the function body (never at import) so this module imports on
    every platform; the reader is documented but not exercised on our CI (RFC
    §12), which is exactly why the fallback chain is kept simple.
    """
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        flags = ctypes.c_ulong(0x8)  # MUI_LANGUAGE_NAME
        count = ctypes.c_ulong(0)
        size = ctypes.c_ulong(0)
        # First call measures the UTF-16, NUL-separated buffer (pcch in WCHARs
        # including terminators); the second fills it. BOOL false means no
        # preferred languages are configured, which falls to getlocale().
        if kernel32.GetUserPreferredUILanguages(
            flags, ctypes.byref(count), None, ctypes.byref(size)
        ):
            buffer = ctypes.create_unicode_buffer(size.value)
            if kernel32.GetUserPreferredUILanguages(
                flags, ctypes.byref(count), buffer, ctypes.byref(size)
            ):
                # ctypes' stubs type a buffer slice as a list; at runtime it is
                # the str the API wrote, so the cast is the honest annotation.
                for entry in cast(str, buffer[: size.value]).split("\x00"):
                    tag = normalise_locale(entry)
                    if tag is not None:
                        return tag
    except Exception:
        pass
    try:
        import locale as _locale

        tag = normalise_locale(_locale.getlocale()[0])
        if tag is not None:
            return tag
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------


def _kill_switch(environ: Mapping[str, str] | None) -> bool:
    """``LOP_I18N=0`` forces ``en`` — the RFC §9 operational control.

    Checked BEFORE every other source so a deployment can pin English without
    editing config, and independent of `language:` so it wins over it. The
    catalogue route keeps serving whatever it serves; this governs resolution.
    """
    source = environ if environ is not None else os.environ
    return source.get("LOP_I18N") == "0"


def _resolve_candidate(
    config: str | None,
    environ: Mapping[str, str] | None,
    system: str | None,
    home: Path | None,
) -> str:
    """The chain's winner, normalised; ``en`` when nothing qualifies (no filter).

    The shared front half of :func:`resolve_language` and
    :func:`resolve_preference` — they differ ONLY in the final acceptance
    filter, and splitting that is what keeps the chain itself single-sourced.
    """
    if _kill_switch(environ):
        return "en"
    if config is None:
        config = config_value()
    candidate: str | None = None
    if isinstance(config, str) and config != DEFAULT_LANGUAGE:
        # An explicit tag wins over everything below it. `auto` (and anything
        # that does not normalise) falls through.
        candidate = normalise_locale(config)
    if candidate is None:
        candidate = env_value(environ)
    if candidate is None:
        candidate = os_language(system=system, environ=environ, home=home)
    if candidate is None:
        return "en"
    return candidate


def resolve_language(
    config: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    system: str | None = None,
    home: Path | None = None,
) -> str:
    """Resolve the active locale for this process/call (never raises).

    ``config=None`` reads the config file; pass ``"auto"`` to exercise the
    chain without a config read (tests, `exec`). The result is always a
    SHIPPED locale — today that means ``"en"`` — so every consumer can treat
    it as renderable.
    """
    candidate = _resolve_candidate(config, environ, system, home)
    return candidate if candidate in shipped_locales() else "en"


def resolve_preference(
    config: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    system: str | None = None,
    home: Path | None = None,
) -> str:
    """The user's EXPRESSED language preference; the SUPPORTED set, never raises.

    :func:`resolve_language` filters the chain's candidate through the SHIPPED
    ledger because live surfaces may only render audited catalogues. The
    model-facing preference line asks a different question — which language
    does this user prefer? — and must answer truthfully for a SUPPORTED locale
    whose translation wave has not shipped yet: a user whose OS is French gets
    ``en`` UI copy today, but the model can already reply in French. The chain
    is shared with :func:`resolve_language`; only this final filter differs.
    Unknown/unsupported values and any read failure resolve to ``en``.
    """
    candidate = _resolve_candidate(config, environ, system, home)
    return candidate if candidate in SUPPORTED_LOCALES else "en"


#: English display names for the supported set. The model-facing sentence in
#: the stable prefix names the language in ENGLISH by design (RFC §10: prompt
#: text stays English so the prefix cache is stable across locales); this is
#: naming the code-owned vocabulary, not rendering locale data, so it is a
#: static table rather than a generated one — and a test pins that every
#: :data:`SUPPORTED_LOCALES` member has an entry, so the set cannot grow
#: without this table following.
_LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "zh-CN": "Chinese (Simplified)",
    "ru": "Russian",
    "vi": "Vietnamese",
    "ur": "Urdu",
    "hi": "Hindi",
    "ar": "Arabic",
    "ko": "Korean",
    "pt": "Portuguese",
    "uk": "Ukrainian",
}


#: Each supported locale's OWN name in its OWN script (autoglossonym).
#:
#: WHY NOT A TRANSLATED CATALOGUE KEY: a language's native name is data, not
#: prose — "Français" is "Français" in every interface language — and it is
#: what a language picker should show so a user stranded in a language they
#: cannot read can still recognise theirs. `/language` receipts used to name the
#: language with :func:`language_name` (English), which put an English word in
#: the middle of a localized sentence ("langue : fr enregistrée (French)").
#: Mirrors `native` in `i18n/languages.json`; `tests/unit/i18n` pins the two so
#: a locale added to the manifest cannot be missing here.
_NATIVE_NAMES = {
    "en": "English",
    "fr": "Français",
    "es": "Español",
    "zh-CN": "简体中文",
    "ru": "Русский",
    "vi": "Tiếng Việt",
    "ur": "اردو",
    "hi": "हिन्दी",
    "ar": "العربية",
    "ko": "한국어",
    "pt": "Português",
    "uk": "Українська",
}


def locale_direction(locale: str | None) -> str:
    """Recognized text direction, not permission to render or mirror a client.

    Use the same normalization vocabulary as language resolution so OS aliases
    cannot disagree with their canonical tag. ``RTL_LOCALES`` (Urdu and Arabic)
    are RTL; unknown tags safely inherit English's LTR.
    Callers negotiating live copy must pass the SHIPPED resolved language, not
    the raw preference: held RTL locales still render English, whose direction
    is LTR. This metadata does not claim TUI shaping or client RTL layout is
    implemented.
    """
    return "rtl" if normalise_locale(locale) in RTL_LOCALES else "ltr"


def language_name(locale: str) -> str:
    """The English display name for a supported locale (falls back to ``en``)."""
    return _LANGUAGE_NAMES.get(locale, _LANGUAGE_NAMES["en"])


def language_native_name(locale: str) -> str:
    """A supported locale's name in its own language (falls back to English).

    Display-only data for receipts and pickers; never an identifier — the tag
    (`fr`, `zh-CN`) stays the token anything compares or stores.
    """
    return _NATIVE_NAMES.get(locale, _NATIVE_NAMES["en"])


def preferred_language_line(
    config: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    system: str | None = None,
    home: Path | None = None,
) -> str:
    """The model-facing sentence about the user's language (stable prefix).

    English wording, parameterised by the ONE backend language setting — the
    same chain and normalisation as :func:`resolve_language`, accepting the
    SUPPORTED set rather than the shipped one (see :func:`resolve_preference`).
    Uniform for every locale INCLUDING ``en``, so the prefix's SHAPE does not
    change when the language does. Computed once at session start and never
    re-read mid-session (the head block is cache-anchored; a language change
    takes effect at the next session / stable-prefix rebuild).
    """
    try:
        resolved = resolve_preference(config, environ=environ, system=system, home=home)
    except Exception:  # noqa: BLE001 — never block session assembly
        resolved = "en"
    return (
        f"The user's preferred language is {language_name(resolved)} ({resolved}). "
        "Reply in that language by default; if the conversation context clearly "
        "establishes another language, follow that instead."
    )


def language_options() -> tuple[tuple[str, str], ...]:
    """``(value, label)`` pairs for the `/settings` row: ``auto`` + shipped.

    The picker lists only shipped locales (RFC §3.1: unaudited locales are
    not offered), so this tuple grows automatically when a wave's ledger
    entries pass and ``data/shipped.json`` is regenerated — no code change.
    """
    options: list[tuple[str, str]] = [(DEFAULT_LANGUAGE, DEFAULT_LANGUAGE)]
    options.extend((locale, locale) for locale in shipped_locales())
    return tuple(options)
