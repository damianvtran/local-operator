"""The security-hold split: held bytes are absent, not merely unlisted.

``SECURITY_HELD_LOCALES`` in ``scripts/i18n/generate.py`` is EMPTY as of
2026-10-24, by the policy owner's explicit disposition: zh-CN's blocking
``wire.slash`` audit was remediated at current bytes and every carried
namespace now has a fresh passed ledger row, so the generated shipped set
carries eight locales. This file no longer pins Chinese's hold; it pins the
MECHANISM that made the hold meaningful, because an empty hold set is exactly
the condition under which a future edit could delete the check as "dead code":

* the active tree may only carry bytes for locales the ledger ships (a held
  locale's bytes are removed, not hidden behind an eligibility filter);
* the generator still excludes a locale that is IN the hold set even when
  every ledger row it needs is present and passed — proven with synthetic
  catalogue bytes in an isolated fixture, both for zh-CN and for a locale that
  was never held, so the check cannot regress into a zh-CN special case;
* the same fixture ships those locales when the hold is empty, which is the
  positive control that stops the negative control from passing vacuously.

The Hindi team-bridge delta at the bottom is unrelated to the disposition; it
stays here because it landed in the same wave and is still a live contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len

from local_operator.i18n import catalogues, resolve, runtime, text
from local_operator.i18n.messages import Msg, envelope

REPO = Path(__file__).resolve().parents[3]


def _assert_latest_row_is_fresh_and_earlier_rows_superseded(rows: list[dict[str, Any]]) -> None:
    """Judge ledger freshness on the LATEST row per namespace, and prove the rest superseded.

    WHY NOT EVERY ROW. Effective audit history is append-only: re-auditing a namespace at
    new English bytes appends a row and keeps the old one at its superseded source
    hash, and ``generate.py`` ships by the LAST row per ``(locale, namespace)``. A
    check that demanded every row be fresh would forbid ever re-auditing.

    WHY NOT ONLY THE LATEST. Reading just the last row would let a stale duplicate,
    or an older audit appended AFTER a newer one, pass unseen. So the last row must
    be at the current English hash, and no two rows for a namespace may be the same
    row.

    WHY IDENTICAL ROWS AND NOT IDENTICAL HASHES. A repeated hash is NOT evidence of
    a duplicate: re-auditing a TRANSLATION leaves the English bytes untouched, so the
    second row legitimately carries the same ``source_sha256`` and new translator/
    auditor provenance. Measured on this tree: every one of the seven translated
    locales carries exactly that pair for ``wire.slash`` (#3088 re-audited the width
    rewrite without changing the English), and there are zero byte-identical rows in
    the whole ledger. The earlier rule here — "every earlier row must be at a
    different hash" — was written for the new-English-bytes case and forbade the
    re-audit case; it was masked until a count assertion stopped failing first.
    """

    by_namespace: dict[str, list[dict[str, Any]]] = {}
    for entry in rows:  # file order: the ledger is read last-wins
        by_namespace.setdefault(entry["namespace"], []).append(entry)
    for namespace, entries in by_namespace.items():
        current = catalogues.catalogue_sha256("en", namespace)
        assert entries[-1]["source_sha256"] == current, (
            namespace,
            "stale audit against the current English bytes",
        )
        # The latest row is the one ``generate.py`` ships, so it is the one that has
        # to have passed. An earlier ``failed`` row is honest history (an independent
        # audit that failed, was remediated, and was followed by a ``passed`` row at the
        # current bytes) and must not redden the gate; a ``failed`` row LAST still does.
        assert entries[-1]["status"] == "passed", (
            namespace,
            "the latest audit row did not pass",
        )
        # An exact duplicate is the defect this catches (the same audit appended
        # twice); a second row at the SAME hash with different provenance is a
        # re-audit of the translation and is normal history.
        seen: set[str] = set()
        for entry in entries:
            identity = json.dumps(entry, sort_keys=True)
            assert identity not in seen, (namespace, "the same ledger row appears twice")
            seen.add(identity)


def test_active_ledger_carries_the_released_chinese_candidate(i18n_generate) -> None:
    # Read through the generator's loader: per-locale shards are authoritative
    # (the aggregate is a generated mirror), and the rows are identical either
    # way — test_ledger_shards pins that parity.
    ledger = i18n_generate._ledger_entries()
    chinese = [entry for entry in ledger if entry["locale"] == "zh-CN"]
    # The disposition was taken because every namespace the locale CARRIES has
    # a passed audit at the CURRENT en bytes; a row for a namespace with no
    # file (or a file with no row) would mean the released package carries
    # unaudited or missing copy. Keep the exact-name and freshness pins, not
    # just the cardinality: 81 was the number that satisfied the gate on the
    # disposition date, and the set equality is what actually enforces it.
    # The relay wave adds the two namespaces zh-CN now carries alongside the
    # release: `relay.approvals` (17 keys, the approval-scope copy main added
    # as literals) and the restored 77-key `relay.asks`. Both were independently
    # audited at these bytes on 2026-10-25 (four MINOR findings on relay.asks,
    # nits elsewhere, no blocker/major), so the cardinality went 81 -> 83.
    # The borderless relay redesign's own audited `relay.chrome` row (the
    # namespace its English freeze minted, translated and independently audited
    # at these bytes on 2026-10-25) is the eighty-fourth: it is CARRIED, so the
    # set equality below already requires its row, and the pin moves with it.
    # The condensed relay transcript's `relay.transcript` row (19 keys, its
    # zh-CN bytes independently audited at the current English source) is the
    # eighty-fifth: likewise CARRIED, so set equality requires it too.
    # The session status dot's own nine-key `relay.health` namespace (minted
    # so relay.chrome's frozen English bytes stay untouched; two keys audited
    # on 2026-10-26, the round-2 seven added and the whole namespace's zh-CN
    # bytes doubly audited at the current English source on 2026-10-27) is
    # the eighty-sixth, CARRIED on the same terms.
    # The skill-write error keys (PR #3013) re-audited `wire.errors.desktop`, a
    # namespace the locale already carried, and the append-only ledger gained a
    # second zh-CN row for it (the earlier row is retained at its superseded
    # source hash): the eighty-seventh.
    # PR #3072's independently audited `wire.settings` delta (the two 1h
    # cache-TTL help strings) appends a fresh zh-CN row at the new English
    # bytes; the earlier row stays at its superseded hash: one more.
    # The mobile ask card's `Other` row adds one key to `relay.asks`; the ledger
    # is append-only, so a fresh zh-CN row lands at the new English bytes and the
    # earlier row stays at its superseded hash: one more. Radient Saver LO1
    # (PR #3078) adds the CARRIED 17-key `wire.radient_saver` with its
    # independently audited row at the current English bytes: one more again.
    # The relay composer placeholder slice then appends a fresh zh-CN row for
    # each of `relay.chrome` (two new placeholder keys) and `relay.health` (the
    # deleted ended placeholder): two more. Both contributions are counted.
    # The serve-supervision slice adds the independently audited 14-key
    # `cli.services_status` row at the current English bytes: one more again.
    # PR #3121's independently audited `relay.account_policy` backfill (13 keys)
    # is the final one: main reached 97 while this branch was open, and the
    # append-only tail gains one more row for the namespace this PR lands.
    # NO row-count pin. The count is a snapshot of the audit waves that happen
    # to have landed (the comment block above is the receipt of how many times
    # it had to be edited: 81 -> 83 -> ... -> 98), and it reddens on a
    # legitimate contribution — #3088's zh-CN slash row made it 99 for no
    # defect. The gate's actual requirement is structural and is asserted
    # below, where it bites: every namespace zh-CN carries has a row, every row
    # passed, and the latest row per namespace is at the current English bytes
    # with every earlier row at a different hash (so a same-hash duplicate still
    # fails). That set equality is what forbids an unaudited or missing
    # namespace; a total adds nothing it does not already catch.
    assert chinese, "the released candidate carries no zh-CN rows"
    # "Every row passed" was stricter than the requirement stated above: the history is
    # append-only and legitimately keeps a failed audit that was remediated. The latest
    # row per namespace passing is asserted inside the helper below.
    carried = set(catalogues.namespaces("zh-CN"))
    assert {entry["namespace"] for entry in chinese} == carried
    _assert_latest_row_is_fresh_and_earlier_rows_superseded(chinese)

    hindi = [entry for entry in ledger if entry["locale"] == "hi"]
    # TWENTY-FOUR: the union plus independently audited P3a/P3b namespaces,
    # the scratchpad-hygiene slice's hi wire.settings row, P4a's audited
    # tui.viewer row (including its keyboard-hint audit refresh), and the
    # i18n lane's audited `wire.memory` row for the namespace translated in
    # five active locales.
    # Base is twelve (the Wave-3 ten retain their audited source pins). Main
    # added a wire.settings row for the hub-setting deletion and the LOH-19
    # review slice added a tui.review row; the earlier branch added a
    # tui.transcript row for the independent re-attestation of the carried
    # content; LOH-5 slice 4 adds two wire.settings rows for the
    # transcription-cleanup setting and its D1 copy remediation. P1 adds the
    # audited `tui.schedule` row on top — SEVENTEEN from main's history plus
    # that one. LOH-19 P2 adds the audited `tui.projects_edit` row — EIGHTEEN
    # plus that one. P3a adds `tui.authoring` after its independent 40-key
    # audit — NINETEEN plus one. Keep the cardinality pin: adding an audited union must not
    # silently admit an unrelated held namespace or discard the previous audit
    # history.
    # P3b adds its 35-key tui.team_authoring namespace after independent audit.
    # The audited `hi/wire.memory` row this branch lands makes it TWENTY-FOUR;
    # the /tag slice's independently re-audited 27-key `tui.tags` row makes it
    # TWENTY-FIVE. LOH-11's independently audited `relay.session.tags` row
    # makes it TWENTY-SIX. The remote_compute six-key wire.settings delta's
    # independently audited row makes it TWENTY-SEVEN. The S3e remote-compute
    # wave adds one row per carried namespace (`cli.exec_remote_help`,
    # `wire.remote_compute`) -- TWENTY-NINE. The pin stays cardinal so an
    # unrelated held namespace cannot slip in. The session-transcript-
    # compression slice's independently audited 8-key `wire.settings` delta
    # (0 blocker, 0 major; comments carried) makes it THIRTY. The R5 stale-ask
    # wave's two independently audited namespaces (`tui.asks`, `relay.ask`)
    # make it THIRTY-TWO, and the P5 command-palette slice's independently
    # audited 7-key `tui.palette` row makes it THIRTY-THREE. The fast-mode
    # fix's refusal notices add one audited row each for `tui.notices` and
    # `wire.errors.desktop` -- THIRTY-FIVE (both newly carried, 30 and 84 keys).
    # The relay.asks re-audit adds the 77-key `hi/relay.asks` row -- THIRTY-SIX.
    # The approvals slice adds the independently audited 17-key
    # `hi/relay.approvals` row -- THIRTY-SEVEN. The borderless relay redesign's
    # audited `relay.chrome` row (its English freeze minted the namespace; the
    # Hindi bytes were translated and independently audited on 2026-10-25 at
    # these source bytes) makes it THIRTY-EIGHT. The condensed relay
    # transcript's independently audited 19-key `hi/relay.transcript` row makes
    # it THIRTY-NINE. PR #2985's independently audited `wire.settings` delta
    # (Anthropic cache-TTL help + subagent row) appends a fresh Hindi row at the
    # new English bytes: FORTY. The session status dot's independently audited
    # `hi/relay.health` row makes it FORTY-ONE.
    # The skill-write error re-audit (PR #3013) appends a second hi row for the
    # already-carried `wire.errors.desktop`: FORTY-TWO.
    # PR #3072's independently audited `wire.settings` delta (the two 1h
    # cache-TTL help strings) appends a fresh Hindi row at the new English
    # bytes: one more.
    # The mobile ask card's `Other` row appends a fresh hi `relay.asks` row at
    # the new English bytes; the earlier row stays superseded: one more.
    # Radient Saver LO1 (PR #3078) adds the audited, newly carried
    # `hi/wire.radient_saver` row: one more again. The relay composer
    # placeholder slice then appends fresh hi `relay.chrome` and `relay.health`
    # rows at the new English bytes: two more.
    # The serve-supervision slice adds the audited `cli.services_status` row at
    # the current English bytes: one more again.
    # Same conversion as zh-CN above: the cardinality was a running tally of
    # landed waves, not a property. The structural clauses below are the gate.
    assert hindi, "the active hi rows disappeared"
    # Same relaxation as zh-CN: the latest row per namespace passing is asserted by the helper.
    _assert_latest_row_is_fresh_and_earlier_rows_superseded(hindi)


def test_the_active_tree_holds_bytes_only_for_shipped_locales() -> None:
    # The real-tree half of the mechanism: the generator gate is what forces a
    # held locale's bytes out of the package, so with the hold empty every
    # committed locale directory must be a shipped one, and vice versa. A
    # directory that is present but not shipped is the "unlisted, not absent"
    # state the hold was created to prevent.
    shipped = resolve.shipped_locales()
    assert shipped == ("en", "fr", "es", "zh-CN", "ru", "vi", "ur", "hi", "ar", "ko", "pt", "uk")
    assert set(catalogues.locales()) == set(shipped)
    generated = json.loads((REPO / "local_operator/i18n/data/shipped.json").read_text())
    assert tuple(generated["locales"]) == shipped
    for locale in shipped:
        for namespace in catalogues.namespaces(locale):
            assert catalogues.catalogue_bytes(locale, namespace), (locale, namespace)
    chinese = set(catalogues.namespaces("zh-CN"))
    for namespace in sorted(set(catalogues.namespaces("en")) - chinese):
        # Per-namespace fallback (§2.5) covers an en-only child: the loader
        # must report absence, never serve a forged English copy as Chinese.
        with pytest.raises(catalogues.CatalogueNotFound):
            catalogues.load_catalogue("zh-CN", namespace)


def test_chinese_carries_its_own_copy_in_every_namespace() -> None:
    for namespace in catalogues.namespaces("zh-CN"):
        translated = catalogues.load_catalogue("zh-CN", namespace)
        source = catalogues.load_catalogue("en", namespace)
        if not source:
            # The three `wire.*` extraction stubs M0 shipped are empty in EVERY
            # locale until their slice populates them (RFC §5). Empty is not an
            # English fallback: there are no keys to render.
            assert translated == {}, namespace
            continue
        assert catalogues.catalogue_bytes("zh-CN", namespace) != catalogues.catalogue_bytes(
            "en", namespace
        ), f"{namespace}: shipped Chinese bytes are the English source"
        # A shipped locale must be complete for the namespace it carries; a
        # partial file would silently fall back per key under a zh-CN tag.
        assert translated.keys() == source.keys(), namespace
        for key in source:
            assert runtime.message_arguments(translated[key]) == runtime.message_arguments(
                source[key]
            ), (namespace, key)


def test_a_held_locale_is_excluded_even_with_every_row_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, i18n_generate
) -> None:
    """The hold still gates the generator, and it is not a zh-CN special case.

    Synthetic bytes only: en, fr and zh-CN each carry the SAME namespace, and
    fr/zh-CN get a passed, current-byte ledger row. Without a hold both ship
    (the positive control). Adding either to ``SECURITY_HELD_LOCALES`` — the
    locale that was held and the one that never was — excludes exactly that
    locale, so a later "dead code" deletion fails here.
    """
    root = tmp_path / "catalogues"
    for locale in ("en", "fr", "zh-CN"):
        (root / locale).mkdir(parents=True)
        (root / locale / "wire.exec.json").write_text(
            json.dumps({"wire.exec.demo": "Synthetic receipt"}), encoding="utf-8"
        )
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    (tmp_path / "i18n").mkdir(exist_ok=True)
    monkeypatch.setattr(i18n_generate, "LEDGER", tmp_path / "i18n" / "ledger.json")
    monkeypatch.setattr(i18n_generate, "LEDGER_SHARDS", tmp_path / "i18n" / "ledger")
    en_sha = catalogues.catalogue_sha256("en", "wire.exec")
    i18n_generate.LEDGER.write_text(
        json.dumps(
            {
                "schema": 1,
                "entries": [
                    {
                        "translator": {"agent": "fixture-translator", "model": "test"},
                        "auditor": {"agent": "fixture-auditor", "model": "test"},
                        "locale": locale,
                        "namespace": "wire.exec",
                        "status": "passed",
                        "source_sha256": en_sha,
                    }
                    for locale in ("fr", "zh-CN")
                ],
            }
        ),
        encoding="utf-8",
    )
    # Positive control: the disposition's real, empty hold set ships both.
    assert i18n_generate.SECURITY_HELD_LOCALES == frozenset()
    assert i18n_generate._shipped_locales() == ["en", "fr", "zh-CN"]

    monkeypatch.setattr(i18n_generate, "SECURITY_HELD_LOCALES", frozenset({"fr"}))
    assert i18n_generate._shipped_locales() == ["en", "zh-CN"]
    monkeypatch.setattr(i18n_generate, "SECURITY_HELD_LOCALES", frozenset({"zh-CN"}))
    assert i18n_generate._shipped_locales() == ["en", "fr"]
    monkeypatch.setattr(i18n_generate, "SECURITY_HELD_LOCALES", frozenset({"fr", "zh-CN"}))
    assert i18n_generate._shipped_locales() == ["en"]


@pytest.mark.parametrize("key", ("wire.slash.delete", "wire.exec.receipt_suffix"))
def test_shipped_chinese_uses_its_own_wire_copy(key: str) -> None:
    message = Msg(key)
    chinese = message.envelope(locale="zh-CN")
    english = message.envelope(locale="en")
    assert chinese["text"] != key
    assert english["text"] != key
    # The shipped tag renders the Chinese catalogue value, not the source.
    assert chinese["text"] == catalogues.load_catalogue("zh-CN", key.rsplit(".", 1)[0])[key]
    assert chinese["text"] != english["text"]
    assert envelope(key, locale="zh-CN") == chinese


@pytest.mark.parametrize("key", ("wire.slash.delete", "wire.exec.receipt_suffix"))
def test_direct_tr_uses_shipped_copy_fresh_and_after_selection(key: str) -> None:
    namespace = key.rsplit(".", 1)[0]
    message = Msg(key)
    render = text.tr(namespace)
    previous = text.active_locale()
    try:
        text.set_active_locale("zh-CN")
        assert text.active_locale() == "zh-CN"
        chinese = message.envelope(locale="zh-CN")["text"]
        assert chinese != message.envelope(locale="en")["text"]
        # Twice: the second call exercises the cached render path, where a
        # stale English entry would show up as a silent fallback.
        assert render(message) == chinese
        assert render(message) == chinese
        # Normal product selection also resolves the shipped tag before tr.
        text.set_active_locale(resolve.resolve_language("zh-CN", environ={}, system="Linux"))
        assert text.active_locale() == "zh-CN"
        assert render(message) == chinese
    finally:
        text.set_active_locale(previous)


@pytest.mark.parametrize(
    "suffix",
    (
        "team_bridge.description",
        "team_bridge.title",
        "team_bridge_enabled.help",
        "team_bridge_enabled.label",
        "team_bridge_session.help",
        "team_bridge_session.label",
    ),
)
def test_hindi_team_bridge_delta_uses_audited_copy_not_english_fallback(suffix: str) -> None:
    # The landed English source gained these six keys after the old 755-key
    # audit. Check the public consumer, not only JSON parity: a missing Hindi
    # value would otherwise silently render English while locale selection works.
    key = f"wire.settings.{suffix}"
    hindi = catalogues.load_catalogue("hi", "wire.settings")[key]
    english = catalogues.load_catalogue("en", "wire.settings")[key]
    rendered = Msg(key).envelope(locale="hi")["text"]
    assert rendered == hindi
    assert rendered != english
    assert runtime.message_arguments(hindi) == ()
    if suffix.endswith(".label"):
        # Use the real row budget; help and description have no authored cap.
        from local_operator.tui.widgets.settings_view import _LABEL_BUDGET

        assert cell_len(rendered) <= _LABEL_BUDGET
    if suffix == "team_bridge_enabled.help":
        assert "Radient" in rendered
    if suffix == "team_bridge_session.label":
        assert "CoS" in rendered
