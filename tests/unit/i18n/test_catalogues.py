"""Catalogue loader: names, hashes, traversal refusal, shape validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from local_operator.i18n import catalogues, runtime

#: The generated CLDR table the catalogue checker reads; the parity test passes
#: it to `arguments_match` so the `number -> plural` upgrade is judged by the
#: same losslessness rule as `check_catalogues`.
_PLURAL_RULES = json.loads(
    (Path(runtime.__file__).with_name("data") / "plural_rules.json").read_text(encoding="utf-8")
)

#: The `wire.*` namespaces still awaiting their extraction slice: stub files
#: that M0 shipped and no slice has populated yet (RFC §5: later slices
#: populate them). An extraction slice removes its namespace from this tuple
#: in its own PR, so the set shrinks until P5 and the file-list assertion
#: below stays the part that must never change.
_PENDING_EXTRACTION = (
    "wire.errors",
    "wire.incidents",
    "wire.notices",
)


def test_shipped_wire_namespaces_exist() -> None:
    # M0 shipped the six `wire.*` namespace files as STUBS (RFC §5): the files
    # exist so later slices populate them. `wire.slash` was populated by the S2
    # extraction slice, `wire.settings` by S1, and `wire.errors.settings` (a
    # CHILD of `wire.errors`, RFC §2.2) by the E1 slice; E2 added
    # `wire.errors.desktop` (also a child of `wire.errors`) the same way,
    # `wire.exec` by E2b, `wire.errors.agents` by E2c, and `wire.errors.media`
    # by E2d; the files slice adds populated `wire.errors.files`. The rest stay empty
    # until their own slices land. The console-capacity slice adds populated
    # `wire.console` (its `wire.console.context` is an en-only context SIDECAR,
    # not a namespace, so it is absent from `namespaces()` by construction).
    # The TUI wave writes `tui.*` files instead —
    # the first (`tui.welcome`, T1) is checked by PRESENCE here and by content
    # in its own slice test, so this list does not churn per TUI slice.
    # Chinese shipped once the policy owner lifted its security hold on
    # 2026-10-24: the blocking wire.slash audit was remediated at current bytes
    # and every carried namespace has a fresh passed ledger row. Pin the whole
    # set so a partial restoration cannot admit a locale without its complete
    # audit chain, and so a disposition cannot silently drop a shipped wave.
    # The ar/ko/pt/uk wave has likewise passed audit and shipped (12 active
    # catalogue directories in sorted order).
    assert catalogues.locales() == (
        "ar",
        "en",
        "es",
        "fr",
        "hi",
        "ko",
        "pt",
        "ru",
        "uk",
        "ur",
        "vi",
        "zh-CN",
    )
    assert {name for name in catalogues.namespaces("en") if name.startswith("wire.")} == {
        # A settled ask's state phrase ("Answered, delivering"), painted by the
        # terminal, the phone projection and the desktop bridge: the ID and the
        # ask's own few words are composed around it in code, so the phrase
        # cannot be translated client-side. Carried by every translated
        # locale; each needs its own passed ledger row before it may ship.
        "wire.ask_receipts",
        # Agent badges are now fully audited in every supported locale; pin
        # this single admitted namespace without admitting future wire slices.
        "wire.agent_badges",
        # Terminal results for the dedicated Computer app shortcut.
        "wire.computer",
        # Exact credential deletion consent carried by every supported locale.
        "wire.credential_delete",
        "wire.errors",
        "wire.errors.agents",
        "wire.errors.approval",
        # Local signer/gesture/challenge refusals on approvals (this PR): all 7
        # translated locales carry passed audit ledger rows for all 6 keys.
        "wire.errors.approval_signing",
        "wire.errors.auth",
        "wire.errors.desktop",
        # Receipt-bound skill adoption owns its preview/consent vocabulary.
        "wire.skill_adoption",
        "wire.errors.files",
        # The phone access settings section (`tunnel.auto_setup_after_login`):
        # the post-sign-in no-spend reconnect's reversible switch.
        "wire.phone_access",
        # Radient Guard work-safety standing policy settings section
        # (`guard.work_safety.standing_policy_v1`): local-only defaults; own child
        # namespace so `wire.settings`' audited source hash stays untouched.
        "wire.guard_work_safety",
        # The owned "hosting is not configured" cause clause, composed INTO the
        # startup refusals above: without its own key a locale that translates
        # the frame still inherits that one English sentence mid-sentence.
        "wire.errors.hosting",
        "wire.errors.media",
        # Amazon Bedrock connect/credential refusals (`providers/bedrock/errors.py`),
        # rendered verbatim by the desktop's provider-connect surface.
        "wire.errors.bedrock",
        # The Bedrock sign-in flow's progress/prompt copy (`providers/bedrock/login.py`,
        # `sso_login.py`) shown by `lop login bedrock`, the TUI and desktop connect.
        "wire.login.bedrock",
        # Connect-provider copy finished in-process: API-key check verdicts and
        # the router suggestion's display name (desktop fr census, 2026-11).
        "wire.providers.connect",
        # A refused-for-good OAuth sign-in (Google Cloud session control): the
        # failover notice and the `lop login-status` state words. DEFERRED.
        "wire.providers.reauth",
        # Agent profile pictures: the refusals `PUT /v1/agents/{id}/avatar` returns
        # (unsupported_type, too_large, too_many_pixels, undecodable, not_found,
        # imaging_unavailable, empty_body), rendered by the desktop and phone
        # surfaces from the reason word the envelope carries as `code`.
        "wire.errors.agent_avatar",
        "wire.errors.sdk_spec",
        "wire.errors.sdk_startup",
        # Host-start refusals cross the real cold-facade boundary; they must
        # not be mistaken for a runtime reconnecting (#3222 R2-1/Q1).
        "wire.errors.session_host",
        "wire.errors.settings",
        "wire.exec",
        "wire.incidents",
        "wire.notices",
        # The session row's armed-wake status label (this PR). It is a
        # BACKEND-GENERATED label the desktop prints verbatim — its contract
        # forbids the client re-deriving status — so it cannot be translated
        # client-side and must render here (docs/I18N.md, RFC §2.6). Its own
        # namespace is the English-only-child pattern above: the copy is one
        # row label, not an edit to an audited `wire.settings`/`wire.slash`
        # hash.
        "wire.session",
        # Census-found backend English the desktop prints verbatim. Each is its
        # own English-only child so no audited locale hash moves; all are
        # DEFERRED (in-process render, never an envelope identity).
        "wire.session_status",
        "wire.language_receipts",
        "wire.voice_availability",
        # Radient Voice Lock Stage A speaker-isolated dictation settings section
        # (`stt.voice_lock.*`): dedicated child namespace so `wire.settings`
        # stays byte-identical.
        "wire.voice_lock",
        "wire.harness_import_detail",
        "wire.wakes_supervisor",
        "wire.settings",
        "wire.settings.keymap",
        "wire.settings.hub_defaults",
        # The transcript layout switch (`display.transcript_display`) is its own
        # child for the same reason: its six keys never move wire.settings'
        # audited source hash.
        "wire.settings.transcript_display",
        # The org Agent Hub section (Radient Team only) is its own child so its
        # copy never moves the audited wire.settings locale hashes.
        "wire.settings.hub_org",
        # Account-routing policy copy is an approved English-only child, not
        # an edit to the already-audited wire.settings or translated ledgers.
        "wire.settings.account_policy",
        # Git through another device's bot accounts: a child so the audited parent
        # stays byte-identical and hi stays under its size ceiling.
        "wire.settings.network_forge",
        # Only the two new relay controls are here; existing settings copy
        # keeps the audited parent catalogue and its own message IDs.
        "wire.settings.network_preauth",
        # The heavy-job memory scope switch (PR #5026): a child so the audited
        # parent stays byte-identical and hi stays under its size ceiling.
        "wire.settings.heavy_jobs_scope",
        # Failover recovery-probe controls (`retry.recoveryProbe*`): a child so
        # the audited parent stays byte-identical and hi stays under its ceiling.
        "wire.settings.recovery_probe",
        "wire.slash",
        # The Library slice's two slash doors (`/library`, `/librarian`)
        # resolve through this English-only CHILD of `wire.slash`, the
        # `wire.settings.account_policy` shape: their copy must not move the
        # already-audited `wire.slash` locale hashes.
        "wire.slash.library",
        "wire.aida_cadence",
        # The OpenRouter host-speed settings row (English-only, own namespace so
        # the audited wire.settings hash is untouched).
        "wire.host_speed",
        # The per-runtime memory guard's settings rows and the sessions tool's
        # force-stop copy (runtime memory-runaway incident, 2026-11-24): own
        # namespace so the audited wire.settings and wire.sessions hashes stay put;
        # carried by the seven locales, each needing its own passed ledger row.
        "wire.runtime_memory",
        # The sessions tool's idle-only REMOTE stop receipts and approval prompt:
        # own namespace so the audited wire.sessions hash stays put; carried by the
        # seven locales, each needing its own passed ledger row.
        "wire.sessions_remote_stop",
        # Audit pull/push copy separately so the audited wire.sessions hashes stay intact.
        "wire.sessions_files",
        # Radient Saver's settings row and fail-open notices (own namespace so the
        # audited wire.settings hash is untouched).
        "wire.radient_saver",
        # Populated by the console-capacity slice (this PR), the same way the
        # extraction slices added wire.settings/wire.errors.*/wire.exec.
        "wire.console",
        # The desktop phone-setup refusals (this PR's own namespace).
        "wire.tunnel_setup",
        # Turning on phone approvals from the desktop/TUI (design v2 §6, C3):
        # route outcomes, the OS-prompt purposes and the U17 remedy clause.
        "wire.operator_setup",
        # Memory settings copy (LOH-25): the registry rows resolve through it.
        "wire.memory",
        # Music tools resolve their own shipped copy without changing audited
        # neighboring namespaces; exact-set and mutation checks still apply.
        "wire.music",
        "wire.music_upload",
        # Notification sounds (#3398): the settings section, rows, the built-in
        # sound names and `lop sound` help, in its own namespace so the audited
        # wire.settings hashes are untouched.
        "wire.notification_sound",
        # The tier-1 remote-compute CLI copy is its own English-only namespace,
        # the `wire.host_speed` shape: `lop exec --remote` adds keys to `wire.exec`,
        # which fr/hi/vi CARRY, and an English edit to a carried namespace
        # invalidates that locale's ledger row and unships the whole locale.
        "wire.remote_compute",
        # The Notifications inbox (docs/design/notifications-inbox.md): the
        # desktop routes' refusal copy, and the `/notifications` page row's
        # description as an English-only CHILD of `wire.slash` (the
        # `wire.slash.library` shape — the audited `wire.slash` bytes and their
        # locale ledger hashes do not move).
        "wire.errors.notifications",
        "wire.slash.notifications_page",
        # The Team Bridge tool row (TUI card + phone projection): verbs, kind
        # fallbacks, counts and outcome words keyed off `bridge_row` tokens.
        # Its own namespace so no audited catalogue's hash moves; the
        # translation wave lands its seven locales in a follow-up.
        "wire.tool_rows.bridge",
        # Team Integrations consent asks (RFC §8.2 C4): the host-filed approval
        # card for publish/mint/rotate/hook/install. Its own namespace.
        "wire.team_integrations",
        # The Team Bridge egress latch (S-38, PR #3796): the latched approval
        # card's caution, the missing-Allow-all line, the full-request label,
        # the suspended-grant notice and the refused `approvals auto` receipt.
        # Its own namespace so no audited catalogue's hash moves.
        "wire.bridge_taint",
        # A chief of staff's community post approval card (RFC v2.4 §5.9,
        # `community/agent_ops.py`): raised by the runtime, painted on every
        # surface. Its own namespace so no audited catalogue's hash moves;
        # English-only (coverage allowance) while the community ships dark.
        "wire.community",
        # The reply guard's skipped double send (#3377 follow-up, design D1/D2):
        # a dedicated verb and expanded sentence as a CHILD of the bridge rows,
        # so the 85 audited `wire.tool_rows.bridge` bytes and their ledger
        # hashes do not move. Carried by all seven locales.
        "wire.tool_rows.bridge.skipped",
        # The private roster row has complete phrases and its own audit hash.
        "wire.tool_rows.bridge.roster",
        # Room-membership rows (channel_member_add/_remove): complete phrases in
        # their own child namespace, so the roster/bridge hashes do not move.
        "wire.tool_rows.bridge.members",
        # The sessions tool's own operator-visible stop receipts (agent review
        # round 1 R2). Its own namespace, the `wire.host_speed` shape: the
        # receipts are new copy, and adding them to a namespace fr/hi/vi CARRY
        # would invalidate those locales' ledger rows.
        "wire.sessions",
        # The guardrail settings rows (dangerous-delete guardrail PR): their own
        # English-only namespace, the `wire.host_speed` shape, so no audited
        # catalogue's hash moves; the seven locales land with their audit wave.
        "wire.guardrails",
        # The `closed`/`retired` outcome sentences (transcript row, phone frame,
        # desktop notice and banner body) and the phone push's count clause: two
        # namespaces of their own so no already-audited catalogue's hash moves.
        # Carried by all seven locales, each with its own passed ledger row.
        "wire.outcome_notices",
        "wire.push_alert",
        # The host-filed org-hub pull consent ask (PR #3693): its own namespace
        # so no audited catalogue's hash moves; its locales ride the same PR.
        "wire.hub_pull",
        # GitHub repository sharing diagnostics (PR #4052): the `repos` list,
        # opt-out lines, readiness rows and the wrapper's denied-repo notice.
        # Its own namespace so no audited catalogue's hash moves; its seven
        # locales ride the same PR with their own ledger rows.
        "wire.github",
        # Effective-team provenance reasons are an approved populated child,
        # not a stub or a prefix-wide exemption from the exact inventory.
        "wire.teams.effective",
        # Per-session voice mode: its route refusals, spoken phrases and its
        # settings section. Its own namespace so no audited catalogue's hash
        # moves; all seven locales carry it, each with its own audit ledger rows.
        "wire.voice",
        # Opt-in VPN keep-alive settings section and rows. Its own namespace so
        # no audited catalogue's hash moves; all seven locales carry it with
        # independent audit ledger receipts.
        "wire.vpn",
        # Computer HUD failure card (turn ended with no answer); all seven locales audited.
        "wire.computer_hud",
    }
    for namespace in _PENDING_EXTRACTION:
        assert catalogues.load_catalogue("en", namespace) == {}
    assert catalogues.load_catalogue("en", "wire.errors.agents") != {}
    assert catalogues.load_catalogue("en", "wire.errors.settings") != {}
    assert catalogues.load_catalogue("en", "wire.errors.media") != {}
    assert catalogues.load_catalogue("en", "wire.errors.files") != {}
    # Specification diagnostics are an approved populated English source child,
    # not a stub or an exemption from the exact namespace contract.
    assert catalogues.load_catalogue("en", "wire.errors.sdk_spec") != {}
    assert catalogues.load_catalogue("en", "wire.exec") != {}
    assert catalogues.load_catalogue("en", "wire.remote_compute") != {}
    # Approved source namespace, not a prefix-wide wildcard. Mutation controls
    # below still reject undeclared additions, removals and emptied namespaces.
    assert catalogues.load_catalogue("en", "wire.settings.hub_defaults") != {}
    assert catalogues.load_catalogue("en", "wire.settings.account_policy") != {}
    assert catalogues.load_catalogue("en", "wire.settings.network_forge") != {}
    assert catalogues.load_catalogue("en", "wire.settings.network_preauth") != {}
    assert catalogues.load_catalogue("en", "wire.settings.heavy_jobs_scope") != {}
    assert catalogues.load_catalogue("en", "wire.settings.recovery_probe") != {}
    assert catalogues.load_catalogue("en", "wire.teams.effective") != {}
    assert catalogues.load_catalogue("en", "wire.slash") != {}
    assert catalogues.load_catalogue("en", "wire.slash.library") != {}
    assert catalogues.load_catalogue("en", "wire.errors.notifications") != {}
    assert catalogues.load_catalogue("en", "wire.slash.notifications_page") != {}
    assert catalogues.load_catalogue("en", "wire.tool_rows.bridge") != {}
    assert catalogues.load_catalogue("en", "wire.settings") != {}
    # The Aida cadence interval row is a small English-only addition carried in
    # its own `wire.*` namespace so already-audited `wire.settings` locale
    # hashes stay valid; pinned populated here for the same reason the other
    # populated namespaces are.
    assert catalogues.load_catalogue("en", "wire.aida_cadence") != {}
    # Populated, never a stub, so it is NOT in _PENDING_EXTRACTION.
    assert catalogues.load_catalogue("en", "wire.console") != {}
    assert catalogues.load_catalogue("en", "wire.computer") != {}
    assert catalogues.load_catalogue("en", "wire.credential_delete") != {}
    assert catalogues.load_catalogue("en", "wire.sessions_files") != {}
    assert catalogues.load_catalogue("en", "wire.errors.approval") != {}
    assert catalogues.load_catalogue("en", "wire.errors.approval_signing") != {}
    assert "tui.welcome" in catalogues.namespaces("en")
    assert catalogues.load_catalogue("en", "tui.welcome") != {}


@pytest.mark.parametrize(
    "target_namespace",
    [
        "wire.computer",
        "wire.credential_delete",
        "wire.errors.approval",
        "wire.errors.files",
        "wire.errors.sdk_spec",
        "wire.settings.account_policy",
        "wire.sessions_files",
        "wire.teams.effective",
    ],
)
@pytest.mark.parametrize("mutation", ["unexpected-namespace", "missing-declared", "empty-declared"])
def test_exact_wire_namespace_contract_rejects_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, target_namespace: str
) -> None:
    # Exercise the real exact-set/population assertion against synthetic roots,
    # so an extraction cannot silently weaken it to a subset or an empty stub.
    locales = catalogues.locales()
    namespaces = catalogues.namespaces("en")
    for variant in ("pristine", "mutated"):
        root = tmp_path / variant
        for locale in locales:
            directory = root / locale
            directory.mkdir(parents=True)
            if locale != "en":
                (directory / "fixture.json").write_text("{}", encoding="utf-8")
                continue
            for namespace in namespaces:
                if variant == "mutated" and mutation == "missing-declared":
                    if namespace == target_namespace:
                        continue
                empty = namespace in _PENDING_EXTRACTION or (
                    variant == "mutated"
                    and mutation == "empty-declared"
                    and namespace == target_namespace
                )
                body = {} if empty else {"fixture": "populated"}
                (directory / f"{namespace}.json").write_text(json.dumps(body), encoding="utf-8")
            if variant == "mutated" and mutation == "unexpected-namespace":
                (directory / "wire.errors.unexpected.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(catalogues, "_CATALOGUES", root)
        if variant == "pristine":
            test_shipped_wire_namespaces_exist()
        else:
            with pytest.raises(AssertionError):
                test_shipped_wire_namespaces_exist()


def test_hindi_carried_namespaces_follow_tree_with_parity(i18n_check) -> None:
    # Catalogue additions are not regressions. Keep loader inventory and parity
    # coverage, but derive the census from files instead of a wave-sized snapshot.
    # Audit eligibility remains the generated shipment/ledger tests' contract.
    locale = "hi"
    directory = catalogues.catalogue_root() / locale
    namespaces = tuple(
        sorted(
            path.stem
            for path in directory.glob("*.json")
            if not path.name.endswith(".context.json")
        )
    )
    assert catalogues.namespaces(locale) == namespaces
    for namespace in namespaces:
        source = catalogues.load_catalogue("en", namespace)
        translated = catalogues.load_catalogue(locale, namespace)
        assert translated.keys() == source.keys(), (locale, namespace)
        for key in source:
            assert i18n_check.arguments_match(
                runtime.message_arguments(source[key]),
                runtime.message_arguments(translated[key]),
                translated_source=translated[key],
                locale=locale,
                plural=_PLURAL_RULES,
            ), (locale, namespace, key)


def test_hash_is_over_file_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "catalogues"
    (root / "en").mkdir(parents=True)
    raw = b'{\n  "demo.words.hello": "Hello"\n}\n'
    (root / "en" / "demo.words.json").write_bytes(raw)
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    assert catalogues.catalogue_sha256("en", "demo.words") == hashlib.sha256(raw).hexdigest()
    # The map is parsed, the hash is NOT: re-serialising the same map would
    # hash differently, which would break the ledger's staleness rule.
    assert catalogues.load_catalogue("en", "demo.words") == {"demo.words.hello": "Hello"}


def test_missing_locale_and_namespace_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "catalogues"
    (root / "en").mkdir(parents=True)
    (root / "en" / "demo.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("fr", "demo")
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", "nope")


@pytest.mark.parametrize("namespace", ["..", "../etc/passwd", "a/b", ".hidden", "x\x00y"])
def test_traversal_shaped_names_are_refused(namespace: str) -> None:
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", namespace)


def test_invalid_shapes_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "catalogues"
    (root / "en").mkdir(parents=True)
    (root / "en" / "list.json").write_text("[1, 2]", encoding="utf-8")
    (root / "en" / "value.json").write_text('{"k": 3}', encoding="utf-8")
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    with pytest.raises(catalogues.CatalogueInvalid):
        catalogues.load_catalogue("en", "list")
    with pytest.raises(catalogues.CatalogueInvalid):
        catalogues.load_catalogue("en", "value")


def test_malformed_file_raises_catalogue_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Core hardening (S2 M1): decode/parse failures surface as the ONE
    # catalogue exception the render path handles, so a garbled file degrades
    # a render rather than raising a bare ValueError through it.
    root = tmp_path / "catalogues"
    (root / "en").mkdir(parents=True)
    (root / "en" / "demo.json").write_text("{not json", encoding="utf-8")
    (root / "en" / "demo.bad.json").write_bytes(b"\xff\xfe{}")
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    with pytest.raises(catalogues.CatalogueInvalid):
        catalogues.load_catalogue("en", "demo")
    with pytest.raises(catalogues.CatalogueInvalid):
        catalogues.load_catalogue("en", "demo.bad")


def test_context_sidecar_is_not_a_namespace_and_reads_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "catalogues"
    (root / "en").mkdir(parents=True)
    (root / "en" / "demo.json").write_text(json.dumps({"demo.x": "y"}), encoding="utf-8")
    sidecar = {"demo.x": {"role": "help text", "maxCells": 43}}
    (root / "en" / "demo.context.json").write_text(json.dumps(sidecar), encoding="utf-8")
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    assert catalogues.namespaces("en") == ("demo",)
    assert catalogues.context("en", "demo") == sidecar
    # Absent sidecar is a valid state ({}), not an error.
    assert catalogues.context("en", "missing") == {}


#: The deferred set as committed: the test below promotes everything into the
#: eager bundle, so it needs the set it started from independent of the dict.
DEFERRED_AT_IMPORT = dict(catalogues.DEFERRED_NAMESPACES)


def test_the_bundle_identity_covers_the_eager_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespace moving between eager and deferred must change the ETag.

    Reproduces review round 1 MAJOR-1: the hash once digested only
    ``(namespace, file sha)`` pairs, so making ``wire.settings`` eager took the
    served message count from 335 to 1139 while the ETag stayed
    ``a6785c3f…``. A client holding that ETag revalidated to 304, skipped
    re-registration, and kept the newly eager namespace English indefinitely.
    """
    deferred = catalogues.wire_bundle("en")
    monkeypatch.setattr(catalogues, "DEFERRED_NAMESPACES", {})
    eager = catalogues.wire_bundle("en")

    assert len(eager["messages"]) > len(deferred["messages"])
    assert len(eager["messages"]) - len(deferred["messages"]) == sum(
        len(catalogues.load_catalogue("en", namespace))
        for namespace in catalogues.wire_namespaces("en")
        if namespace in DEFERRED_AT_IMPORT
    )
    # Identical file bytes, different split: the identity must still differ.
    assert eager["content_sha256"] != deferred["content_sha256"]


def test_load_catalogue_caches_hits_and_defends_against_caller_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated ``load_catalogue`` reads hit the cache and return isolated copies."""
    root = tmp_path / "catalogues"
    (root / "en").mkdir(parents=True)
    (root / "en" / "demo.json").write_text(json.dumps({"demo.hello": "Hello"}), encoding="utf-8")
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    catalogues.clear_catalogue_cache()

    loads_count = 0
    real_loads = json.loads

    def counting_loads(raw: str) -> object:
        nonlocal loads_count
        loads_count += 1
        return real_loads(raw)

    monkeypatch.setattr(catalogues.json, "loads", counting_loads)

    first = catalogues.load_catalogue("en", "demo")
    second = catalogues.load_catalogue("en", "demo")
    assert first == {"demo.hello": "Hello"}
    assert second == {"demo.hello": "Hello"}
    assert loads_count == 1

    # Mutating the returned dict must not corrupt the cached entry.
    first["demo.hello"] = "Mutated"
    assert catalogues.load_catalogue("en", "demo") == {"demo.hello": "Hello"}
    assert loads_count == 1

    # Explicit cache clear forces a fresh parse.
    catalogues.clear_catalogue_cache()
    assert catalogues.load_catalogue("en", "demo") == {"demo.hello": "Hello"}
    assert loads_count == 2


def test_load_catalogue_invalidates_on_root_override_and_file_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root overrides, in-place edits, and deletions never serve stale data."""
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    (root_a / "en").mkdir(parents=True)
    (root_b / "en").mkdir(parents=True)
    file_a = root_a / "en" / "demo.json"
    file_b = root_b / "en" / "demo.json"
    file_a.write_text(json.dumps({"demo.k": "from-a"}), encoding="utf-8")
    file_b.write_text(json.dumps({"demo.k": "from-b"}), encoding="utf-8")

    monkeypatch.setattr(catalogues, "_CATALOGUES", root_a)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-a"}

    # Switching _CATALOGUES immediately serves the new root.
    monkeypatch.setattr(catalogues, "_CATALOGUES", root_b)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-b"}

    # Editing the file in place (same size, bumped mtime; and different size) invalidates.
    file_b.write_text(json.dumps({"demo.k": "from-b-v2"}), encoding="utf-8")
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-b-v2"}

    # Same-length rewrite with distinct mtime_ns also invalidates.
    prev_st = file_b.stat()
    file_b.write_text(json.dumps({"demo.k": "from-b-v3"}), encoding="utf-8")
    import os

    os.utime(file_b, ns=(prev_st.st_atime_ns, prev_st.st_mtime_ns + 1_000_000))
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-b-v3"}

    # Deleting a previously cached file raises CatalogueNotFound immediately.
    file_b.unlink()
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", "demo")


def test_load_catalogue_never_serves_stale_data_across_symlink_swaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Symlink retargets, deletions, root escapes, and root-symlink swaps stay coherent."""
    import os

    if not hasattr(os, "symlink"):
        pytest.skip("platform lacks os.symlink")

    # (a) Symlinked catalogue file: retarget, unlink, and root escape.
    root = tmp_path / "sym-file-root"
    en_dir = root / "en"
    en_dir.mkdir(parents=True)
    v1 = en_dir / "v1.json"
    v2 = en_dir / "v2.json"
    outside = tmp_path / "outside.json"
    v1.write_text(json.dumps({"demo.k": "from-v1"}), encoding="utf-8")
    v2.write_text(json.dumps({"demo.k": "from-v2"}), encoding="utf-8")
    outside.write_text(json.dumps({"demo.k": "escaped"}), encoding="utf-8")

    demo = en_dir / "demo.json"
    demo.symlink_to(v1)
    monkeypatch.setattr(catalogues, "_CATALOGUES", root)
    catalogues.clear_catalogue_cache()

    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-v1"}
    # Retarget demo.json -> v2.json must immediately reflect v2.
    demo.unlink()
    demo.symlink_to(v2)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-v2"}

    # Unlinking demo.json must immediately raise CatalogueNotFound.
    demo.unlink()
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", "demo")

    # Repointing demo.json outside root must be refused (containment check runs fresh).
    demo.symlink_to(outside)
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", "demo")

    # (b) Cached regular file later replaced by symlink (in-root and out-of-root).
    demo.unlink()
    demo.write_text(json.dumps({"demo.k": "regular"}), encoding="utf-8")
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "regular"}
    demo.unlink()
    demo.symlink_to(v2)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "from-v2"}
    demo.unlink()
    demo.symlink_to(outside)
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", "demo")

    # (c) Symlinked locale directory swapped and redirected outside root.
    locale_root = tmp_path / "sym-locale-root"
    (locale_root / "en_v1").mkdir(parents=True)
    (locale_root / "en_v2").mkdir(parents=True)
    outside_locale = tmp_path / "outside_en"
    outside_locale.mkdir()
    (locale_root / "en_v1" / "demo.json").write_text(
        json.dumps({"demo.k": "loc-v1"}), encoding="utf-8"
    )
    (locale_root / "en_v2" / "demo.json").write_text(
        json.dumps({"demo.k": "loc-v2"}), encoding="utf-8"
    )
    (outside_locale / "demo.json").write_text(
        json.dumps({"demo.k": "loc-escaped"}), encoding="utf-8"
    )
    en_link = locale_root / "en"
    en_link.symlink_to(locale_root / "en_v1")
    monkeypatch.setattr(catalogues, "_CATALOGUES", locale_root)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "loc-v1"}
    en_link.unlink()
    en_link.symlink_to(locale_root / "en_v2")
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "loc-v2"}
    en_link.unlink()
    en_link.symlink_to(outside_locale)
    with pytest.raises(catalogues.CatalogueNotFound):
        catalogues.load_catalogue("en", "demo")

    # (d) Symlinked root current -> rel1 swapped to current -> rel2.
    rel1 = tmp_path / "rel1"
    rel2 = tmp_path / "rel2"
    (rel1 / "en").mkdir(parents=True)
    (rel2 / "en").mkdir(parents=True)
    (rel1 / "en" / "demo.json").write_text(json.dumps({"demo.k": "rel1"}), encoding="utf-8")
    (rel2 / "en" / "demo.json").write_text(json.dumps({"demo.k": "rel2"}), encoding="utf-8")
    current = tmp_path / "current"
    current.symlink_to(rel1)
    monkeypatch.setattr(catalogues, "_CATALOGUES", current)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "rel1"}
    current.unlink()
    current.symlink_to(rel2)
    assert catalogues.load_catalogue("en", "demo") == {"demo.k": "rel2"}
