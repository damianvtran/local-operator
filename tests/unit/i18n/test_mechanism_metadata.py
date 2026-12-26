"""Recognition, negotiation and the shipped filter across the active set.

Every supported tag must normalise to its canonical locale, and the shipped
filter must admit exactly the locales the ledger passed. Chinese was the
long-held example here; its disposition is released (2026-10-24), so the held
case these tests still exercise is a locale the SUPPORTED set does not carry
at all (zh-Hant/unknown), not zh-CN.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from local_operator.i18n import catalogues, locale_direction, resolve
from local_operator.i18n.format import format_number, plural_category
from local_operator.server.routes import capabilities, i18n
from tests.unit.i18n import locale_coverage


@pytest.mark.parametrize(
    "tag, canonical, direction, expected",
    [
        ("zh_CN.UTF-8", "zh-CN", "ltr", "zh-CN"),
        ("zh-Hans", "zh-CN", "ltr", "zh-CN"),
        ("zh-cn", "zh-CN", "ltr", "zh-CN"),
        ("ur_PK.UTF-8", "ur", "rtl", "ur"),
        ("ur_IN", "ur", "rtl", "ur"),
        ("zh-Hant", None, "ltr", "en"),
        ("unknown", None, "ltr", "en"),
        (None, None, "ltr", "en"),
    ],
)
def test_recognition_direction_and_shipped_filter(tag, canonical, direction, expected) -> None:
    assert resolve.normalise_locale(tag) == canonical
    assert locale_direction(tag) == direction
    assert resolve.resolve_language(tag, environ={}, system="Linux") == expected
    # Both audited waves are in the generated set; the filter, not recognition,
    # is what decides eligibility.
    assert "zh-CN" in resolve.shipped_locales()
    assert "ur" in resolve.shipped_locales()
    options = {value for value, _ in resolve.language_options()}
    assert "zh-CN" in options
    assert "ur" in options


@pytest.mark.parametrize("count", [0, 1, 2, 11, 101, 1.5])
def test_existing_wave_plural_rules(count) -> None:
    assert plural_category("zh-CN", count) == "other"
    assert plural_category("ur", count) == ("one" if count == 1 else "other")


@pytest.mark.parametrize(
    "tag, canonical, direction, plural_samples",
    [
        (
            "ar_SA.UTF-8",
            "ar",
            "rtl",
            {0: "zero", 1: "one", 2: "two", 3: "few", 11: "many", 100: "other"},
        ),
        ("ar-EG", "ar", "rtl", {0: "zero", 2: "two", 103: "few"}),
        ("ko_KR.UTF-8", "ko", "ltr", {0: "other", 1: "other", 2: "other"}),
        ("pt_BR.UTF-8", "pt", "ltr", {0: "one", 1: "one", 2: "other", 1000000: "many"}),
        ("pt-PT", "pt", "ltr", {0: "one", 1: "one", 2: "other"}),
        (
            "uk_UA.UTF-8",
            "uk",
            "ltr",
            {
                0: "many",
                1: "one",
                2: "few",
                5: "many",
                11: "many",
                21: "one",
                22: "few",
                1.5: "other",
                1000000: "many",
            },
        ),
        ("uk-UA", "uk", "ltr", {3: "few", 25: "many"}),
    ],
)
def test_new_wave_recognition_direction_plurals_and_ship_gate(
    tag, canonical, direction, plural_samples, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resolve.normalise_locale(tag) == canonical
    assert locale_direction(tag) == direction
    for count, category in plural_samples.items():
        assert plural_category(canonical, count) == category
    # Audit receipts have passed for ar/ko/pt/uk: they are shipped, so live
    # resolution and picker options admit them and direction metadata matches.
    assert canonical in resolve.shipped_locales()
    assert canonical in {value for value, _ in resolve.language_options()}
    assert resolve.resolve_language(tag, environ={}, system="Linux") == canonical
    assert locale_direction(canonical) == direction
    # English metadata itself stays LTR regardless of a tag's direction.
    assert locale_direction("en") == "ltr"
    # Negative ship gate: if a locale's ledger pass is absent, live resolution
    # falls back to English and picker options omit it again.
    monkeypatch.setattr(
        resolve,
        "shipped_locales",
        lambda: tuple(
            loc
            for loc in ("en", "fr", "es", "zh-CN", "ru", "vi", "ur", "hi", "ar", "ko", "pt", "uk")
            if loc != canonical
        ),
    )
    assert resolve.resolve_language(tag, environ={}, system="Linux") == "en"
    assert canonical not in {value for value, _ in resolve.language_options()}


@pytest.mark.parametrize("tag", ["ur_PK", "ur_IN", "zh_CN", "zh-Hans"])
def test_existing_formats_use_rfc_latin_digits(tag) -> None:
    # ur-IN's regional Intl default differs; v1 intentionally normalizes to ur
    # and uses Latin digits, not a new unreviewed regional numeral override.
    locale = resolve.normalise_locale(tag)
    assert locale is not None
    assert format_number(1234567.5, locale) == "1,234,567.5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tag, expected, direction",
    [("ur_PK", "ur", "rtl"), ("zh-Hans", "zh-CN", "ltr"), ("fr", "fr", "ltr")],
)
async def test_mounted_capabilities_metadata_and_catalogue_gate(
    monkeypatch, tag, expected, direction
) -> None:
    monkeypatch.setattr(resolve, "config_value", lambda: tag)
    app = FastAPI()
    app.include_router(capabilities.router)
    app.include_router(i18n.router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://isolated"
    ) as client:
        response = await client.get("/v1/capabilities")
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["language"] == expected
        assert result["language_direction"] == direction
        # Exercise both raw-file outcomes without requiring translation debt
        # to exist. Full coverage is a healthy tree, not lost test coverage.
        for locale in locale_coverage.supported_targets():
            for namespace in catalogues.namespaces("en"):
                path = catalogues.catalogue_root() / locale / f"{namespace}.json"
                response = await client.get(
                    f"/v1/i18n/catalogues/{locale}/{namespace}",
                    headers={"If-None-Match": "*"},
                )
                # Unshipped locales 404 BEFORE disk reads even if catalogue
                # files have started landing on disk ahead of audit receipts.
                served = path.is_file() and locale in resolve.shipped_locales()
                assert response.status_code == (304 if served else 404), (locale, namespace)
        for shipped in ("ur", "zh-CN", "en"):
            control = await client.get(
                f"/v1/i18n/catalogues/{shipped}/wire.errors", headers={"If-None-Match": "*"}
            )
            assert control.status_code == 304
        # The relay.asks slice's own namespace is served from the locale that
        # carries it: a shipped locale's committed catalogue revalidates. The
        # approvals slice added `relay.approvals` to every locale, so the 404
        # case it used to probe here is now covered by the two genuinely
        # absent namespaces in the loop above; this asserts the new fact
        # instead of the retired one.
        served = await client.get(
            "/v1/i18n/catalogues/ur/relay.asks", headers={"If-None-Match": "*"}
        )
        assert served.status_code == 304
        served_approvals = await client.get(
            "/v1/i18n/catalogues/ur/relay.approvals", headers={"If-None-Match": "*"}
        )
        assert served_approvals.status_code == 304


@pytest.mark.asyncio
async def test_capabilities_resolves_once_for_consistent_direction(monkeypatch) -> None:
    # The production Urdu path above returns ur/rtl and Chinese returns
    # zh-CN/ltr. This synthetic sequence isolates the double-read race: capabilities
    # must derive language and direction from one resolution snapshot.
    calls = []

    def changing_language():
        calls.append(None)
        return "ur" if len(calls) == 1 else "en"

    monkeypatch.setattr(capabilities, "resolve_language", changing_language)
    from starlette.requests import Request

    response = await capabilities.capabilities(Request({"type": "http", "headers": []}))
    result = response.result
    assert result is not None
    assert result["language"] == "ur"
    assert result["language_direction"] == "rtl"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "tag, canonical, expected",
    [
        ("zh-cn", "zh-CN", "zh-CN"),
        ("zh-Hans", "zh-CN", "zh-CN"),
        ("zh_CN.UTF-8", "zh-CN", "zh-CN"),
        ("ur_PK", "ur", "ur"),
        ("ur_IN", "ur", "ur"),
    ],
)
def test_os_alias_resolves_through_shipped_filter(tag, canonical, expected) -> None:
    environ = {"LANG": tag}
    assert resolve.os_language(system="Linux", environ=environ) == canonical
    assert resolve.resolve_language("auto", system="Linux", environ=environ) == expected
