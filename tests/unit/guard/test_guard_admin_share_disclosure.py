"""The admin-visibility consent copy says what admins can see (Guard disclosure correction).

Why this file exists: the member-facing card for the ``admin_share`` scope used
to promise "totals only" plus "your own timing". The security reviewer's
inventory of agent-server ``origin/main`` ``f750e232`` found that, for a member
who shares the admin view, admins also get the name and email on every
individual security event (with team, model, app, version and the exact receive
time), per-person usage and diagnostics pages (tokens, cost, last active day,
error causes, stale team and skill names, unhealthy MCP server names,
guardrails off or overridden), NO minimum group size on any of those named
views, read access for an AI assistant an admin connects, and 14/90/180-day
retention. For a member who is NOT offered the admin view, admins still see
anonymous event rows with no minimum group size; "never your own numbers" and
"only how many of each kind" were false. A consent screen that under-describes
the data flow is a defect in the consent, so the copy-reviewer's final wording
is pinned here byte for byte and its false predecessors are pinned as
forbidden.

Exact times belong to the security events ONLY: admin trace rows carry the day,
never the time of day, so no copy may promise or imply an exact time for the
timing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from textual.widgets import Button, Static

from local_operator.guard import consent as C
from local_operator.guard import surface
from local_operator.hub_org.eligibility import OrgRef
from local_operator.i18n import resolve as i18n_resolve
from local_operator.i18n import text as i18n_text
from local_operator.tui.widgets import guard_view
from local_operator.tui.widgets.guard_view import GuardScreen
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse
from tests.unit.guard.test_guard_screen import _Clock, _Styled

TENANT = "ten_acme"
ORG = "Acme Robotics"
CATALOGUES = Path(guard_view.__file__).resolve().parents[2] / "i18n" / "catalogues"

#: The final English (copy-reviewer, 2026-12-06), byte for byte. Changing a
#: character here is changing consent copy: it restarts translation and audit.
EXPECTED = {
    "scope_admin_share": (
        "{org} admins can see your step-by-step timing and each security event (a "
        "guardrail warning, block or error, or a report you send) with your name and "
        "email, plus team, model, app and version when recorded. Events show the "
        "exact time."
    ),
    "prompt_visibility_admin_share": (
        "Admins also get per-person pages with your tokens, cost, last active day, "
        "error causes, out-of-date team and skill names, unhealthy MCP server names, "
        "and whether your guardrails are off or overridden. These named views have "
        "no minimum group size; only group-total charts hide groups under 5. An AI "
        "assistant an admin connects can read the same data. Timing is kept 14 days, "
        "security events about 90 days and report events 180 days."
    ),
    "prompt_visibility_admin_share_posture": (
        "Admins also get per-person pages with your tokens, cost, last active day, "
        "error causes, out-of-date team and skill names, unhealthy MCP server names, "
        "and whether your guardrails are off or overridden. These named views have "
        "no minimum group size; only group-total charts hide groups under 5, and "
        "setup-check estimates appear only when at least 20 people contributed. An "
        "AI assistant an admin connects can read the same data. Timing is kept 14 "
        "days, security events about 90 days and report events 180 days."
    ),
    "scope_label_admin_share": (
        "admin view of your timing and security events with your name and email"
    ),
    "scope_reports": (
        "Reports you choose to send, such as a suspected exposed key or too much "
        "blocking. {org} admins see that a report of that kind was sent, and on "
        "which day, with no minimum group size. If you also share the admin view of "
        "your timing, they see who sent the report, with your name, email and exact "
        "time. No one at {org} can open your report. Radient staff open a report only "
        "when you ask us for help with it or the law requires it."
    ),
    "report_body": (
        "Only the kind of report is sent. Nothing from your work is attached. {org} "
        "admins see that a report of that kind was sent, and on which day, with no "
        "minimum group size. If you also share the admin view of your timing, they "
        "see who sent the report, with your name, email and exact time."
    ),
    "prompt_visibility": (
        "Admins do not see your name. They see group totals only when at least 5 "
        "people contributed. Any guardrail events or reports you share are listed "
        "one by one, without your name and with no minimum group size."
    ),
    "prompt_visibility_posture": (
        "Admins do not see your name. They see group totals only when at least 5 "
        "people contributed, and setup-check estimates only when at least 20 did. "
        "Any guardrail events or reports you share are listed one by one, without "
        "your name and with no minimum group size."
    ),
}

#: Every scope the card can offer, in the card's own order (the longest card).
ALL_SCOPES = [
    "decisions",
    "posture",
    "task_time",
    "review_cycles",
    "reports",
    "trace_detail",
    "admin_share",
]
LOCALES = ["en", "fr", "es", "zh-CN", "ru", "vi", "ur", "hi"]
NON_ENGLISH = LOCALES[1:]
SLOTS = tuple(EXPECTED)
NAMED_FOOTERS = ("prompt_visibility_admin_share", "prompt_visibility_admin_share_posture")
UNNAMED_FOOTERS = ("prompt_visibility", "prompt_visibility_posture")
BULLET = EXPECTED["scope_admin_share"]

#: The sentence audit finding A1 replaced. "they see it" has two candidate
#: antecedents (Guard also "sends" the timing), so it could be read as the
#: timing being shown with the name. The noun "the report" removes the choice.
NAMED_REPORT_SENTENCE = (
    "If you also share the admin view of your timing, "
    "they see who sent the report, with your name, email and exact time."
)
RETIRED_REPORT_SENTENCE_TAIL = "they see it with"

#: Phrases the inventory proved false, or that promised less than the data
#: flow. No English value may carry them again (case-insensitive).
FALSE_PHRASES = (
    "never your own numbers",
    "only how many of each kind",
    "your own timing",
    "let {org} admins see",
    "beyond that, admins see totals",
    "admins see totals",
    # Audit finding A1: a pronoun that could be the timing, not the report.
    "they see it with",
)

#: First 16 hex digits of the SHA-256 (UTF-8) of every locale's value for the
#: seven slots BEFORE the correction, i.e. the translations of the false copy.
#: A ledger row can be appended against the new English hash without anyone
#: re-translating (the generator compares only the English hash), so the
#: consent meaning is pinned by content here, not only by process.
OLD_TRANSLATION_SHA256_PREFIX = {
    "fr": {
        "scope_admin_share": "f23e5cb19e2b8eb6",
        "prompt_visibility_admin_share": "33b7bdb14ae23ce6",
        "prompt_visibility_admin_share_posture": "a4261ca74a15b923",
        "scope_label_admin_share": "5b7f5f039b8664d1",
        "scope_reports": "40d7328798f71287",
        "report_body": "9a647cb72564b054",
        "prompt_visibility": "755f5881fd4375d1",
        "prompt_visibility_posture": "248a06c825aeab66",
    },
    "es": {
        "scope_admin_share": "45e245062d12dc44",
        "prompt_visibility_admin_share": "fe373c92fb3a22a9",
        "prompt_visibility_admin_share_posture": "0478c52333d770f3",
        "scope_label_admin_share": "f1d7e8262fa64748",
        "scope_reports": "c9ba7f344d1291bb",
        "report_body": "c819a09c5b567033",
        "prompt_visibility": "ab91415411224420",
        "prompt_visibility_posture": "e35d2162d5daf0b7",
    },
    "zh-CN": {
        "scope_admin_share": "96561b66e80a6a44",
        "prompt_visibility_admin_share": "c955e74277186e11",
        "prompt_visibility_admin_share_posture": "101fffeddbca6f16",
        "scope_label_admin_share": "7681e88306d43110",
        "scope_reports": "6479980b8e39a8ac",
        "report_body": "37e337256791b65c",
        "prompt_visibility": "9c56290b5cb94041",
        "prompt_visibility_posture": "6d71d4625b7b3813",
    },
    "ru": {
        "scope_admin_share": "03cf96438d034ede",
        "prompt_visibility_admin_share": "6401a1c5dc636e48",
        "prompt_visibility_admin_share_posture": "5585ea15b5b8cb3e",
        "scope_label_admin_share": "869ed86fe226cfe8",
        "scope_reports": "4c21278b0a410c63",
        "report_body": "026205ef57396a61",
        "prompt_visibility": "af52929db0ed4f6e",
        "prompt_visibility_posture": "56e594cd12be009a",
    },
    "vi": {
        "scope_admin_share": "391b3b553809e48c",
        "prompt_visibility_admin_share": "88ee8ea716d7f639",
        "prompt_visibility_admin_share_posture": "4db0b2cb2f98259a",
        "scope_label_admin_share": "6845961b7f6bfeb3",
        "scope_reports": "a4a4e6d984622fca",
        "report_body": "e78c26741ee29e88",
        "prompt_visibility": "d3752d8175de84d0",
        "prompt_visibility_posture": "2f1e054cd63870a0",
    },
    "ur": {
        "scope_admin_share": "332d027a6acf65da",
        "prompt_visibility_admin_share": "2c7791ceca731856",
        "prompt_visibility_admin_share_posture": "c9458707f22d803e",
        "scope_label_admin_share": "b5fea7e754dd98ca",
        "scope_reports": "8f022554cb2d69af",
        "report_body": "a354cf89371ad38c",
        "prompt_visibility": "f442d1872328b102",
        "prompt_visibility_posture": "5cae1329e77c4ae6",
    },
    "hi": {
        "scope_admin_share": "d28b5bafdb9b8491",
        "prompt_visibility_admin_share": "7115c302889414e2",
        "prompt_visibility_admin_share_posture": "05f7efa7b8a22831",
        "scope_label_admin_share": "7895eca033d32fc0",
        "scope_reports": "b857e2aa504a2fd2",
        "report_body": "ce63be60b29128f0",
        "prompt_visibility": "dc3c7de085c031de",
        "prompt_visibility_posture": "bb10cbfd181f264c",
    },
}


#: First 16 hex digits of the SHA-256 (UTF-8) of every locale's value for the two
#: report slots as the first audited translation shipped them (they render
#: "they see it with your name, email and time"). Audit finding A1 changed the
#: English sentence, so those translations are now stale. The generator compares
#: only the English hash, so a ledger row could be appended without anyone
#: re-translating; this pins the meaning by content instead.
SUPERSEDED_TRANSLATION_SHA256_PREFIX = {
    "fr": {
        "scope_reports": "056c8d4781d32e0a",
        "report_body": "35959a62277a1345",
    },
    "es": {
        "scope_reports": "7a5cbd4bd5511bac",
        "report_body": "cdf6689d064ef9d4",
    },
    "zh-CN": {
        "scope_reports": "c12f15279956126c",
        "report_body": "a57e2b5f91b10c96",
    },
    "ru": {
        "scope_reports": "b1df80db3459957e",
        "report_body": "1ad95287d7c0d59b",
    },
    "vi": {
        "scope_reports": "0cd26961f645dcf5",
        "report_body": "96d38f960861dcde",
    },
    "ur": {
        "scope_reports": "3084ada40445182f",
        "report_body": "617900f631e03cad",
    },
    "hi": {
        "scope_reports": "4b2e042f7f830224",
        "report_body": "1aa28a667ff3b4b5",
    },
}


@pytest.fixture(autouse=True)
def _a_person_at_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows run as a person (pytest may itself run in an agent's shell)."""

    for name in ("LOCAL_OPERATOR_AGENT_SHELL", "LOCAL_OPERATOR_CONSOLE_SURFACE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(surface, "_team_orgs", lambda _r: [OrgRef(TENANT, ORG, "member")])
    return tmp_path


@pytest.fixture
def english():
    before = i18n_text.active_locale()
    i18n_text.set_active_locale("en")
    yield
    i18n_text.set_active_locale(before)


def _queue(root: Path, scopes: list[str], **extra: object) -> C.GuardConsentHost:
    host = C.GuardConsentHost(root, transport=None, mirror=False)
    host.offer(
        C.ConsentOffer.from_wire(
            {
                "tenant": TENANT,
                "org_display_name": ORG,
                "collection_rev": 1,
                "revocation_gen": 0,
                "scopes": scopes,
                "added_scopes": [],
                "rendered_terms_digest": "sha256:" + "ab" * 32,
                "reason": "new_org",
                **extra,
            }
        )
    )
    return host


def _card(root: Path, scopes: list[str], **extra: object) -> list[str]:
    row = _queue(root, scopes, **extra).prompt(TENANT, 1)
    assert row is not None
    return guard_view.prompt_lines(row)[1]


def _catalogue(locale: str) -> dict[str, str]:
    path = CATALOGUES / locale / "tui.guard.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _en() -> dict[str, str]:
    return _catalogue("en")


def _shown(slot: str, **params: str) -> str:
    """The English value as the card paints it: ``{org}`` filled in."""

    return EXPECTED[slot].replace("{org}", params.get("org", "{org}"))


# -- the English source ------------------------------------------------------


def test_the_english_catalogue_carries_the_final_copy_byte_for_byte() -> None:
    en = _en()
    for slot, text in EXPECTED.items():
        assert en[f"tui.guard.{slot}"] == text, slot


def test_the_sidecar_briefs_the_translator_on_every_changed_slot() -> None:
    sidecar = json.loads((CATALOGUES / "en" / "tui.guard.context.json").read_text(encoding="utf-8"))
    for slot in SLOTS:
        entry = sidecar[f"tui.guard.{slot}"]
        assert entry["note"].strip(), slot
        # Sidecars hold the width/role facts the card really has; a cell cap
        # is invented here only if the card has one, and these body lines scroll.
        assert "maxCells" not in entry, slot
    assert "{org}" in sidecar["tui.guard.scope_admin_share"]["note"]
    assert "{org}" in sidecar["tui.guard.scope_reports"]["note"]
    # The named-event sentence is briefed with its referent and the exact-time rule, so a
    # translator cannot read "they see who sent the report" as being about the timing.
    for slot in ("scope_reports", "report_body"):
        note = sidecar[f"tui.guard.{slot}"]["note"]
        assert "'they' = the {org} admins" in note, slot
        assert "never the report's contents" in note or "never see the report's contents" in note
        assert "exact time" in note, slot


def test_no_english_value_carries_a_false_or_understated_promise() -> None:
    en = _en()
    # Scoped to the eight corrected slots: tui.guard.card_body and scope_decisions have
    # named follow-ups and are deliberately not part of this change.
    for slot in SLOTS:
        folded = en[f"tui.guard.{slot}"].casefold()
        for phrase in FALSE_PHRASES:
            assert phrase not in folded, (slot, phrase)
    # The named-admin footers must not open with, or fall back to, "totals only".
    for slot in NAMED_FOOTERS:
        assert "totals only" not in en[f"tui.guard.{slot}"].casefold(), slot
    # "step-by-step timing" alone was the whole admin_share promise.
    assert BULLET != "Let {org} admins see your step-by-step timing"
    for slot in ("scope_admin_share", "scope_label_admin_share"):
        value = EXPECTED[slot]
        assert "security event" in value, slot
        assert "name and email" in value, slot


def test_exact_time_is_claimed_for_security_events_only() -> None:
    """Admin trace rows carry the day, never the time of day (inventory, claim 4)."""

    assert BULLET.count("exact") == 1
    assert BULLET.endswith(" Events show the exact time.")
    assert "security event" in BULLET.partition("exact")[0]
    # A report is a security event too: agent-server stamps it OccurredAt=now and the admin
    # read shows that second with the name when the member shares the admin view
    # (guard_report_service.go:745-760, guard_admin_observability.go:1983-1990). So the two
    # report slots may say "exact time", but only inside the named-event sentence, and
    # never anywhere that describes the step-by-step timing.
    for slot, text in EXPECTED.items():
        if slot == "scope_admin_share":
            continue
        if slot in ("scope_reports", "report_body"):
            assert text.count("exact") == 1, slot
            assert NAMED_REPORT_SENTENCE.endswith("exact time."), slot
            assert NAMED_REPORT_SENTENCE in text, slot
            continue
        assert "exact" not in text, slot


def test_the_bullet_names_who_sees_which_fields() -> None:
    assert BULLET.startswith(
        "{org} admins can see your step-by-step timing and each security event"
    )
    assert "(a guardrail warning, block or error, or a report you send)" in BULLET
    # The producer only emits warn/block/error outcomes (the server stores warn as
    # guardrail_ask), so "ask" is an outcome no shipped client can send, and an
    # exposed credential is only ever a member REPORT: naming it beside "block"
    # would tell members Guard scans for keys.
    assert "ask" not in BULLET.partition(")")[0].casefold().replace("task", "")
    assert "credential" not in BULLET
    assert " with your name and email, plus team, model, app and version when recorded." in BULLET


def test_the_named_admin_footers_disclose_what_the_inventory_found() -> None:
    for slot in NAMED_FOOTERS:
        text = EXPECTED[slot]
        for fact in (
            "per-person pages with your tokens, cost, last active day, error causes,",
            "out-of-date team and skill names, unhealthy MCP server names,",
            "whether your guardrails are off or overridden",
            "These named views have no minimum group size; "
            "only group-total charts hide groups under 5",
            "An AI assistant an admin connects can read the same data.",
            "Timing is kept 14 days, security events about 90 days and report events 180 days.",
        ):
            assert fact in text, (slot, fact)
    assert "setup-check" not in EXPECTED["prompt_visibility_admin_share"]
    assert (
        "setup-check estimates appear only when at least 20 people contributed"
        in EXPECTED["prompt_visibility_admin_share_posture"]
    )


def test_the_unnamed_footers_say_what_admins_still_see_without_the_admin_view() -> None:
    for slot in UNNAMED_FOOTERS:
        text = EXPECTED[slot]
        assert text.startswith(
            "Admins do not see your name. They see group totals only when at least 5"
        )
        assert "Any guardrail events or reports you share are listed one by one," in text
        assert text.endswith("without your name and with no minimum group size.")
    assert "setup-check" not in EXPECTED["prompt_visibility"]
    assert (
        "setup-check estimates only when at least 20 did" in EXPECTED["prompt_visibility_posture"]
    )


def test_the_reports_line_names_the_named_event_and_has_no_group_floor() -> None:
    text = EXPECTED["scope_reports"]
    kind_and_day = "{org} admins see that a report of that kind was sent, and on which day, "
    assert kind_and_day + "with no minimum group size." in text
    assert NAMED_REPORT_SENTENCE in text
    # The noun, not a pronoun: "they see it" could refer to the timing.
    assert RETIRED_REPORT_SENTENCE_TAIL not in text
    assert "exact time" in NAMED_REPORT_SENTENCE
    # The last two sentences are unchanged from the audited text: translators keep them.
    assert text.endswith(
        "No one at {org} can open your report. Radient staff open a report only when you ask us "
        "for help with it or the law requires it."
    )


def test_the_report_card_no_longer_promises_counts_only() -> None:
    """``report_body`` said "admins see only how many of each kind were sent": false.

    Report events are listed one by one without a name (and with the name, email
    and time when the member also shares the admin view), with no group floor.
    """

    text = EXPECTED["report_body"]
    assert "only how many of each kind" not in _en()["tui.guard.report_body"]
    assert text.startswith("Only the kind of report is sent. Nothing from your work is attached. ")
    # Sentences 3 and 4 are sentences 2 and 3 of scope_reports word for word, and the
    # translators are told to keep them identical: the same fact, the same words.
    reports = EXPECTED["scope_reports"]
    shared = reports.split("No one at {org}")[0].partition("blocking. ")[2].strip()
    assert shared.startswith("{org} admins see that a report") and shared in text
    assert text.endswith(NAMED_REPORT_SENTENCE)
    assert RETIRED_REPORT_SENTENCE_TAIL not in text
    assert "with no minimum group size." in text


def test_the_report_card_paints_the_corrected_line(english: None) -> None:
    painted = i18n_text.tr("tui.guard")(guard_view._keys.report_body(org=ORG))
    assert painted == _shown("report_body", org=ORG)
    assert f"{ORG} admins see that a report of that kind was sent" in painted


# -- the card, through the real builder --------------------------------------


@pytest.mark.parametrize("scopes", [["trace_detail", "admin_share"], ALL_SCOPES])
def test_the_admin_share_card_names_the_member_and_the_inventory(
    root: Path, english: None, scopes: list[str]
) -> None:
    lines = _card(root, scopes)
    bullets = [ln.strip() for ln in lines if ln.strip().startswith("• ")]
    assert f"• {_shown('scope_admin_share', org=ORG)}" in bullets
    footer_slot = (
        "prompt_visibility_admin_share_posture"
        if "posture" in scopes
        else "prompt_visibility_admin_share"
    )
    never_sent = next(i for i, ln in enumerate(lines) if ln.startswith("Never sent:"))
    assert lines[never_sent + 1] == EXPECTED[footer_slot], lines
    # Neither unnamed footer leaks into an admin-view card.
    assert not [ln for ln in lines if ln in (EXPECTED[s] for s in UNNAMED_FOOTERS)]
    label = i18n_text.tr("tui.guard")(guard_view._keys.scope_label_admin_share())
    assert label == EXPECTED["scope_label_admin_share"]


@pytest.mark.parametrize(
    "scopes", [["decisions"], ["decisions", "posture"], ["decisions", "trace_detail"]]
)
def test_a_card_without_the_admin_view_says_admins_see_no_name(
    root: Path, english: None, scopes: list[str]
) -> None:
    """The correction is scoped: only the admin-view card names the member."""

    lines = _card(root, scopes)
    text = "\n".join(lines)
    footer = "prompt_visibility_posture" if "posture" in scopes else "prompt_visibility"
    assert EXPECTED[footer] in lines
    assert "name and email" not in text
    assert "per-person pages" not in text


def test_the_reports_bullet_is_the_corrected_one(root: Path, english: None) -> None:
    lines = _card(root, ["decisions", "reports"])
    assert f"  • {_shown('scope_reports', org=ORG)}" in lines


def test_a_widened_offer_names_the_admin_view_with_the_identity_in_its_label(
    root: Path, english: None
) -> None:
    lines = _card(
        root,
        ["decisions", "trace_detail", "admin_share"],
        added_scopes=["admin_share"],
        reason="widened",
    )
    assert EXPECTED["scope_label_admin_share"] in lines[0], lines[0]


# -- rendered frames: the longest card at the two small sizes, per locale ----


@pytest.mark.parametrize("size", [(80, 24), (60, 20)])
@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.asyncio
async def test_the_admin_share_card_reads_in_full_and_keeps_its_buttons(
    root: Path, locale: str, size: tuple[int, int]
) -> None:
    """The longest card: every scope offered, at the two small sizes, per locale.

    The body is a scroller (the buttons are what must never leave the screen),
    so the disclosure may be below the fold but must be IN the body, in this
    locale's own words, with the org name verbatim. ``eligible_locale`` reads the
    generated shipped set, so a locale that is not shipped would silently render
    English here: the assertion keeps the frame honest about WHICH locale it
    painted. It is not translation coverage; the ledger and the content pins
    below are.
    """

    before = i18n_text.active_locale()
    i18n_text.set_active_locale(locale)
    try:
        assert i18n_resolve.eligible_locale(locale) == locale == i18n_text.active_locale()
        _queue(root, ALL_SCOPES)
        screen = GuardScreen(root, clock=_Clock())
        app = _Styled(screen)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await pilot.pause()
            width, height = size
            for button in screen.query(Button):
                region = button.region
                assert region.height > 0, button.id
                # Vertical is what a longer body could break: the buttons must
                # never be pushed off the bottom by the disclosure.
                assert region.bottom <= height, (button.id, region)
                # Horizontal fit is a property of the BUTTON labels, which this
                # copy does not touch: at 60 columns fr, es and ur already
                # overflow the three-button row before this change (measured with
                # a decisions-only card, so no changed key is rendered), so only
                # English is held to it here, as the existing
                # test_the_buttons_stay_on_screen_at_every_size does.
                if locale == "en":
                    assert region.right <= width, (button.id, region)
            from local_operator.tui.i18n_status import strip_display_controls

            _t = i18n_text.tr("tui.guard")
            painted = [
                strip_display_controls(str(w.render()))
                for w in screen.query(Static)
                if "guard-line" in w.classes
            ]
            expected = _t(guard_view._keys.scope_admin_share(org=ORG))
            assert expected in painted, (locale, painted)
            assert ORG in expected
            assert _t(guard_view._keys.prompt_visibility_admin_share_posture()) in painted, locale
            # The body must scroll to reach the end of the disclosure: that is
            # the designed behaviour at these sizes, not a clipped card.
            assert screen.query_one("#guard-body").max_scroll_y > 0
    finally:
        i18n_text.set_active_locale(before)


# -- the seven locales: re-translated, not merely re-hashed -----------------


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("locale", NON_ENGLISH)
def test_no_locale_still_ships_the_pre_correction_translation(locale: str, slot: str) -> None:
    """Every non-English slot was re-translated from the corrected English."""

    value = _catalogue(locale)[f"tui.guard.{slot}"]
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    assert not digest.startswith(OLD_TRANSLATION_SHA256_PREFIX[locale][slot]), (
        f"{locale} tui.guard.{slot} still carries the pre-correction translation: it needs an "
        "independent re-translation and audit (docs/I18N.md) before this can ship"
    )
    # The two report slots were translated once already, from the sentence audit finding A1
    # replaced. That translation is stale too, and only a new one clears this.
    superseded = SUPERSEDED_TRANSLATION_SHA256_PREFIX.get(locale, {}).get(slot)
    if superseded is not None:
        assert not digest.startswith(superseded), (
            f"{locale} tui.guard.{slot} still carries the translation of 'they see it with your "
            "name, email and time': re-translate 'they see who sent the report, with your name, "
            "email and exact time' and re-audit it (docs/I18N.md, audit finding A1)"
        )
    assert value != EXPECTED[slot], f"{locale} {slot} is untranslated English"


#: Facts a translation can drop without any placeholder check noticing: the
#: org name, the literal thresholds and retention, and the Latin MCP token (the
#: style guides keep Latin digits in v1). A MECHANICAL floor only: the disclosed
#: facts themselves are judged by the two independent auditors.
LITERALS = {
    "scope_admin_share": ("{org}",),
    "scope_reports": ("{org}",),
    "report_body": ("{org}",),
    "prompt_visibility_admin_share": ("MCP", "5", "14", "90", "180"),
    "prompt_visibility_admin_share_posture": ("MCP", "5", "14", "20", "90", "180"),
    "prompt_visibility": ("5",),
    "prompt_visibility_posture": ("5", "20"),
}


@pytest.mark.parametrize("slot", sorted(LITERALS))
@pytest.mark.parametrize("locale", NON_ENGLISH)
def test_translations_keep_the_org_name_thresholds_retention_and_mcp(
    locale: str, slot: str
) -> None:
    value = _catalogue(locale)[f"tui.guard.{slot}"]
    for literal in LITERALS[slot]:
        assert literal in value, f"{locale} {slot} lost {literal!r}"
    if "{org}" in LITERALS[slot]:
        # "{org} admins see ..." and "No one at {org} can open your report" both name it.
        assert value.count("{org}") == EXPECTED[slot].count("{org}"), (locale, slot)
