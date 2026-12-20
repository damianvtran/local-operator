"""Two single-purpose Guard decisions, never a widening of the base consent.

The old prompt key is (tenant, collection_rev), which can be identical for
all three cards. Keep an additive side table instead: old writers cannot even
see an optional prompt and base consent/revision stays intact. A saved card
is display state, not permission: compare the authenticated descriptor again
before signing, then let the server fence concurrent changes to that binding.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import sqlite3
import unicodedata
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from . import consent as c
from . import consent_op, install_key
from .work_scope import account_id_for_config

logger = logging.getLogger(__name__)
SAFETY = c.SCOPE_WORK_SAFETY
AI = c.SCOPE_ADVISORY_PROCESSOR
KEYS = {SAFETY: c.OFFER_WORK_SAFETY_V1, AI: AI}
PROCESSOR = {
    "processor_id": "openrouter_inferencenet_deepseek_v41_flash_1214_fp8",
    "route_region": "global_gateway_us_inference",
    "processor_terms_version": "guard-openrouter-1214-v1",
}
_FIELDS = {
    "tenant",
    "item",
    "collection_rev",
    "revocation_gen",
    "scopes",
    "era",
    "rendered_terms_digest",
}
_TABLE = """CREATE TABLE IF NOT EXISTS guard_optional (
    tenant TEXT PRIMARY KEY, binding TEXT NOT NULL, snapshot TEXT NOT NULL,
    skipped TEXT NOT NULL, state TEXT NOT NULL, approval_id TEXT NOT NULL,
    stamp TEXT NOT NULL, changed REAL NOT NULL)"""


def positive(n: Any) -> bool:
    return type(n) is int and 0 < n <= c._SQLITE_MAX_INTEGER


def display_name(name: str) -> str:
    # Neither terminal escapes nor directional overrides belong in an identity label.
    return " ".join(
        "".join(
            ch if ch.isprintable() and unicodedata.category(ch) != "Cf" else " " for ch in name
        ).split()
    )


@dataclass(frozen=True)
class Choice(c.PromptRow):
    item: str = ""
    processing_gen: int | None = None
    removing: bool = False

    def extra(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"item": self.item}
        if self.processing_gen is not None:
            fields.update(PROCESSOR, processing_consent_gen=self.processing_gen)
        return fields

    def immutable(self) -> dict[str, Any]:
        return {**super().immutable(), **self.extra(), "removing": self.removing}


@dataclass(frozen=True)
class Witness:
    epoch: int
    safety: str
    processor: str | None

    def matches(self, record: Mapping[str, Any]) -> bool:
        # An old safety-only record is still valid after an AI opt-in. The reverse
        # is NOT true: never strip a withdrawn processor from a signed retry.
        return record.get("grant_gen") == self.safety and (
            "processor_grant_gen" not in record or record["processor_grant_gen"] == self.processor
        )


def witness(status: Mapping[str, Any], epoch: int | None) -> Witness | None:
    grants = status.get("active_grants")
    if (
        status.get("status") != "sharing"
        or not positive(epoch)
        or type(status.get("namespace_epoch")) is not int
        or status["namespace_epoch"] != epoch
        or not isinstance(grants, dict)
    ):
        return None
    gens = []
    for key in KEYS.values():
        if key not in grants:
            continue
        entry = grants[key]
        if not isinstance(entry, dict) or set(entry) != {"grant_gen"}:
            return None
        gen = entry["grant_gen"]
        if not isinstance(gen, str) or not re.fullmatch("[0-9a-f]{32}", gen):
            return None
        gens.append(gen)
    if KEYS[SAFETY] not in grants or epoch is None:
        return None
    return Witness(epoch, gens[0], gens[1] if len(gens) == 2 else None)


def _descriptor(
    raw: Any, item: str, *, tenant: str, scopes: set[str], stop: bool
) -> dict[str, Any] | None:
    fields = _FIELDS if stop else _FIELDS | {"base_gen"}
    if not stop and item == AI:
        fields = fields | set(PROCESSOR) | {"processing_consent_gen"}
    if (
        not isinstance(raw, dict)
        or set(raw) != fields
        or raw["item"] != item
        or raw["tenant"] != tenant
    ):
        return None
    rev, gen, era, terms = (
        raw[k] for k in ("collection_rev", "revocation_gen", "era", "rendered_terms_digest")
    )
    if (
        not positive(rev)
        or type(gen) is not int
        or not 0 <= gen <= c._SQLITE_MAX_INTEGER
        or not isinstance(era, str)
        or not re.fullmatch("[0-9a-f]{64}", era)
        or not isinstance(terms, str)
        or not c._TERMS_DIGEST.fullmatch(terms)
        or raw["scopes"] != sorted(scopes)
    ):
        return None
    if stop:
        # Retired withdrawal digests include a server-private consent ID. Only
        # the server can validate these; require the exact subtract-one scopes.
        return raw
    if not positive(raw["base_gen"]):
        return None
    digest = {k: raw[k] for k in ("tenant", "collection_rev", "era", "base_gen", "scopes")}
    if item == AI:
        n = raw["processing_consent_gen"]
        if not positive(n) or any(raw[k] != v for k, v in PROCESSOR.items()):
            return None
        digest.update(
            PROCESSOR, v="radient-guard-terms-advisory-processor-v1", processing_consent_gen=n
        )
    else:
        digest.update(v="radient-guard-terms-work-safety-v1", added=SAFETY)
    return raw if terms == c._digest(digest) else None


def _snapshot(status: Mapping[str, Any], base: dict[str, Any], org: str) -> dict[str, Any]:
    tenant = base["tenant"]
    epoch = base["namespace_epoch"]
    empty: dict[str, Any] = {"offers": {}, "stops": {}, "org": org}
    if (
        not positive(epoch)
        or not positive(status.get("namespace_epoch"))
        or status["namespace_epoch"] != epoch
        or not org
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tenant)
    ):
        return empty
    offers, stops = status.get("offers", {}), status.get("withdrawals", {})
    if not isinstance(offers, dict) or not isinstance(stops, dict):
        return empty
    base_scopes = set(base["scopes"])
    if not base_scopes <= c.SCOPES or "trace_detail" not in base_scopes:
        return empty
    result = {**empty, "offers": {}, "stops": {}}
    held = {item for item, key in KEYS.items() if key in stops}
    for item in held:
        card = _descriptor(
            stops[KEYS[item]], item, tenant=tenant, scopes=base_scopes | (held - {item}), stop=True
        )
        if not card:
            return empty
        # Retired stops contain an opaque server-side consent id. They still
        # cannot reuse base/offer terms, and a live safety stop is fully
        # checkable just as on the safety-only client.
        rev, era, digest = card["collection_rev"], card["era"], card["rendered_terms_digest"]
        if digest == c.base_terms_digest_v1(tenant, rev, card["scopes"]):
            return empty
        if item == SAFETY:
            active = status.get("active_grants")
            if isinstance(active, dict) and KEYS[item] in active:
                if digest != c.optional_withdraw_digest_work_safety(tenant, rev, era):
                    return empty
            elif digest == c.optional_terms_digest_work_safety(
                tenant, rev, sorted(set(card["scopes"]) | {item}), 1, era
            ):
                return empty
        result["stops"][item] = card
    if status.get("status") == "sharing":
        for item, key in KEYS.items():
            card = _descriptor(
                offers.get(key), item, tenant=tenant, scopes=base_scopes | held | {item}, stop=False
            )
            if (
                card
                and card["revocation_gen"] == base["revocation_gen"]
                and card["collection_rev"] >= base["collection_rev"]
            ):
                result["offers"][item] = card
        authority = witness(status, epoch)
        if authority and SAFETY in held and not result["offers"].get(SAFETY):
            result["safety"] = authority.safety
            # A generation reported to an old/untyped client alone is not
            # enough. Both purposes must have their own removal capability.
            if authority.processor and AI in held and KEYS[AI] not in offers:
                result["processor"] = authority.processor
    return result


@dataclass(frozen=True)
class Settings:
    prompt: Choice | None = None
    stops: tuple[Choice, ...] = ()
    reviewable: bool = False
    authority: Witness | None = None


@dataclass(frozen=True)
class _Binding:
    base: dict[str, Any]
    install: str
    # Keep skips with the durable account/install/base. Only a fresh offer can
    # bind a card (including a pre-upgrade card) to the current login generation.
    owner: str
    login: str

    def matches(self, saved: sqlite3.Row) -> bool:
        return (
            saved["binding"] == self.owner
            and json.loads(saved["snapshot"]).get("account_binding") == self.login
        )


@dataclass(frozen=True)
class RefreshVersion:
    # A missing row is a concrete precondition, not permission to replace any
    # decision made while the status request was outstanding.
    binding: _Binding | None
    row: sqlite3.Row | None
    decision: sqlite3.Row | None = None
    grant: sqlite3.Row | None = None


class OptionalConsent:
    def __init__(self, host: c.GuardConsentHost) -> None:
        self.host = host
        self.root = host._config_dir

    def _binding(self, tenant: str) -> _Binding | None:
        base = next((b for b in self.host.live_consents() if b["tenant"] == tenant), None)
        install = self.host.enrolled_install_id()
        if (
            not base
            or not install
            or not positive(base["namespace_epoch"])
            or "trace_detail" not in base["scopes"]
        ):
            return None
        account = account_id_for_config(self.root)
        if not account or self.host.sticky(tenant):
            return None
        login = c._prompt_account(self.root, tenant, account_id=account)
        if not login:
            return None
        return _Binding(base, install, c._digest([account, install, base]), login)

    @staticmethod
    def _stored(conn: sqlite3.Connection, tenant: str) -> sqlite3.Row | None:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='guard_optional'").fetchone():
            return None
        return conn.execute("SELECT * FROM guard_optional WHERE tenant=?", (tenant,)).fetchone()

    def _read(self, tenant: str) -> sqlite3.Row | None:
        if not self.host.store.exists():
            return None
        with closing(self.host.store.connect()) as conn:
            return self._stored(conn, tenant)

    def _version(self, conn: sqlite3.Connection, tenant: str, binding: _Binding) -> RefreshVersion:
        row = self._stored(conn, tenant)
        if row is not None:
            return RefreshVersion(binding, row)
        # Until handoff the compatibility owner can still complete a stop or
        # grant during the read, without creating a typed row at all.
        args = (tenant, binding.base["namespace_epoch"], KEYS[SAFETY])
        decision = conn.execute(
            "SELECT state, at FROM guard_optional_declined WHERE tenant=? "
            "AND namespace_epoch=? AND card_key=?",
            args,
        ).fetchone()
        grant = conn.execute(
            "SELECT grant_gen, updated_at FROM guard_active_grants WHERE tenant=? "
            "AND namespace_epoch=? AND grant_key=?",
            args,
        ).fetchone()
        return RefreshVersion(binding, None, decision, grant)

    def pin_refresh(self, tenant: str) -> RefreshVersion:
        """Fence a full status read against changes to the base, decision or lease."""
        binding = self._binding(tenant)
        if not binding:
            return RefreshVersion(None, None)
        with closing(self.host.store.connect()) as conn:
            conn.execute("BEGIN")
            return self._version(conn, tenant, binding)

    @staticmethod
    def _view(saved: sqlite3.Row, base: dict[str, Any], *, linked: bool = False) -> Settings:
        data = json.loads(saved["snapshot"])
        # Claims rotate the lease stamp and settlement can advance past the
        # mirrored item. Only retirement needs the original filing identity.
        source = data.get("mirror", saved) if linked else saved
        skipped = json.loads(source["skipped"])
        epoch = base["namespace_epoch"]

        def row(card: dict[str, Any], stop: bool = False) -> Choice:
            return Choice(
                tenant=base["tenant"],
                collection_rev=card["collection_rev"],
                revocation_gen=card["revocation_gen"],
                org_display_name=data["org"],
                scopes=tuple(card["scopes"]),
                asked_scopes=(card["item"],),
                grant_scopes=tuple(card["scopes"]),
                terms_digest=card["rendered_terms_digest"],
                reason="optional",
                created_at=0,
                state=saved["state"],
                approval_id="" if stop else saved["approval_id"],
                mirror_seq=int(source["stamp"], 16),
                namespace_epoch=epoch,
                account_binding=data.get("account_binding"),
                item=card["item"],
                processing_gen=card.get("processing_consent_gen"),
                removing=stop,
            )

        prompt = next(
            (row(data["offers"][i]) for i in KEYS if i in data["offers"] and i not in skipped), None
        )
        stops = tuple(row(data["stops"][i], True) for i in KEYS if i in data["stops"])
        auth = Witness(epoch, data["safety"], data.get("processor")) if data.get("safety") else None
        return Settings(prompt, stops, bool(data["offers"]), auth)

    def managed(self, tenant: str) -> bool:
        """A typed row owns both purposes, even when expired, stopped or mid-decision."""
        return self._read(tenant) is not None

    def settings(self, tenant: str) -> Settings:
        return self.owned_settings(tenant) or Settings()

    def owned_settings(self, tenant: str) -> Settings | None:
        """Only an absent row permits falling back to the compatibility owner."""
        saved = self._read(tenant)
        if not saved:
            return None
        if saved["state"] != c.PROMPT_PENDING:
            return Settings()
        binding = self._binding(tenant)
        return self._view(saved, binding.base) if binding and binding.matches(saved) else Settings()

    def collection_witness(self, account: str, tenant: str, install: str) -> Witness | None:
        """The existing Team status lease bounds local collection, not transmission."""
        from local_operator.hub_org.eligibility import REFRESH_TTL_SECONDS

        saved = self._read(tenant)
        if (
            not saved
            or saved["state"] != c.PROMPT_PENDING
            or not 0 <= self.host._clock() - saved["changed"] < REFRESH_TTL_SECONDS
            or account_id_for_config(self.root) != account
        ):
            return None
        binding = self._binding(tenant)
        if not binding or binding.install != install or not binding.matches(saved):
            return None
        return self._view(saved, binding.base).authority

    def lease_stamp(self, account: str, tenant: str, install: str) -> str | None:
        """Pin a pending collection lease before the authenticated status read."""
        saved = self._read(tenant)
        if not saved or saved["state"] != c.PROMPT_PENDING:
            return None
        binding = self._binding(tenant)
        if not binding or binding.install != install or account_id_for_config(self.root) != account:
            return None
        return str(saved["stamp"]) if binding.matches(saved) else None

    def narrow_collection(self, tenant: str, stamp: str, status: Mapping[str, Any]) -> None:
        """An upload read can subtract authority, never grant it or renew its TTL."""
        binding = self._binding(tenant)
        epoch = status.get("namespace_epoch")
        if not binding or not positive(epoch) or epoch != binding.base["namespace_epoch"]:
            return
        remote = witness(status, epoch)
        # The scheduled drain and a turn flush can finish in either order. Intersect
        # with the last committed snapshot of this decision, never a pre-lock copy.
        with closing(self.host.store.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = self._stored(conn, tenant)
            if (
                not saved
                or saved["stamp"] != stamp
                or not binding.matches(saved)
                or saved["state"] != c.PROMPT_PENDING
            ):
                return
            data = json.loads(saved["snapshot"])
            if not data["stops"] and not data.get("safety"):
                return
            if not remote or remote.safety != data.get("safety"):
                data.pop("safety", None)
                data.pop("processor", None)
            elif data.get("processor") and data["processor"] != remote.processor:
                data.pop("processor")
            else:
                return
            # Only refresh already-held removal descriptors: a stop can change
            # the scopes remaining on the other card. Do not advance changed.
            fresh = _snapshot(status, binding.base, data["org"])["stops"]
            # An older, wider reply must not put a removed sibling back in
            # the remaining descriptor's scopes, even after safety is gone.
            if fresh.keys() <= data["stops"].keys():
                data["stops"] = fresh
            else:
                data["stops"] = {k: v for k, v in data["stops"].items() if k in fresh}
            conn.execute(
                "UPDATE guard_optional SET snapshot=? WHERE tenant=?",
                (json.dumps(data, sort_keys=True), tenant),
            )
            conn.commit()

    def observe(
        self,
        tenant: str,
        org: str,
        status: Mapping[str, Any],
        *,
        review: bool = False,
        version: RefreshVersion | None = None,
    ) -> None:
        version = version or self.pin_refresh(tenant)
        binding = self._binding(tenant)
        if not binding or version.binding != binding:
            return
        base, identity = binding.base, binding.owner
        old = version.row
        data = _snapshot(status, base, display_name(org))
        data["account_binding"] = binding.login
        if old is None and not (data["offers"] or data["stops"] or data.get("safety")):
            return
        prev = old if old and old["binding"] == identity else None
        if (
            prev
            and prev["state"] == c.PROMPT_COMMITTING
            and self.host._clock() - prev["changed"] < c.CLAIM_LEASE_S
        ):
            return
        card_id = old["approval_id"] if old else ""
        state = consent_op.mirror_state(self.root, card_id)
        skip = set(json.loads(prev["skipped"])) if prev and not review else set()
        prior = json.loads(prev["snapshot"]) if prev else {}
        prior.pop("mirror", None)  # filing metadata is not part of the status response
        unchanged = (
            prev
            and prev["state"] == c.PROMPT_PENDING
            and prior == data
            and prev["skipped"] == json.dumps(sorted(skip))
            and (
                state in {"requested", "approved", "connecting"}
                if card_id
                else not self.host._mirror_enabled or not data["offers"]
            )
        )
        stamp = secrets.token_hex(16)
        with closing(self.host.store.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            # Row equality includes snapshot (narrowing) and changed (renewal),
            # both of which can move without changing the member's stamp.
            if (
                self._version(conn, tenant, binding) != version
                or c._prompt_account(self.root, tenant) != binding.login
            ):
                return
            if unchanged:
                conn.execute(
                    "UPDATE guard_optional SET changed=? WHERE tenant=?",
                    (self.host._clock(), tenant),
                )
                conn.commit()
                return
            if old and card_id:
                # Like base consent, reserve the writer but do not write before
                # taking the record lock: a desktop deny can still read this
                # link. A mismatch or unreadable record leaves it for retry.
                outgoing = self._view(old, base, linked=True).prompt
                if not outgoing:
                    return
                if consent_op.retire_mirror(self.root, outgoing) and prev and not review:
                    skip.add(outgoing.item)
                if c._prompt_account(self.root, tenant) != binding.login:
                    return
            if old is None:
                conn.execute(_TABLE)
                # Hand over once. Do not cancel a legacy offline stop or silently
                # turn a declined safety card into a fresh prompt on upgrade.
                if version.decision:
                    if version.decision["state"] == "withdraw_pending":
                        return
                    if not review:
                        skip.add(SAFETY)
                conn.execute(
                    "DELETE FROM guard_optional_cards WHERE tenant=? AND card_key=?",
                    (tenant, KEYS[SAFETY]),
                )
                conn.execute(
                    "DELETE FROM guard_active_grants WHERE tenant=? AND grant_key IN (?, ?)",
                    (tenant, KEYS[SAFETY], KEYS[AI]),
                )
            conn.execute(
                "INSERT OR REPLACE INTO guard_optional VALUES (?,?,?,?,?,?,?,?)",
                (
                    tenant,
                    identity,
                    json.dumps(data, sort_keys=True),
                    json.dumps(sorted(skip)),
                    c.PROMPT_PENDING,
                    "",
                    stamp,
                    self.host._clock(),
                ),
            )
            conn.commit()
        prompt = self.settings(tenant).prompt
        if self.host._mirror_enabled and prompt and prompt.mirror_seq == int(stamp, 16):
            try:
                new_id = consent_op.file_mirror(self.root, prompt, now=self.host._clock())
                if new_id:
                    with closing(self.host.store.connect()) as conn:
                        count = conn.execute(
                            "UPDATE guard_optional SET approval_id=? WHERE tenant=? "
                            "AND stamp=? AND state='pending'",
                            (new_id, tenant, stamp),
                        ).rowcount
                    if not count:
                        self.host._withdraw_card(new_id)
            except Exception:  # noqa: BLE001 -- TUI remains usable without a desktop anchor
                logger.debug("Guard optional mirror unavailable", exc_info=True)

    def refresh(
        self,
        tenant: str,
        org: str,
        *,
        review: bool = False,
        stamp: str | None = None,
        account_binding: str | None = None,
    ) -> None:
        try:
            version = self.pin_refresh(tenant)
            # Post-answer reads can reuse the earlier login's transport. A new
            # login must discover its own offers, not adopt this completion.
            if not version.binding or (
                account_binding is not None and version.binding.login != account_binding
            ):
                return
            if stamp is not None and (
                version.row is None
                or version.row["stamp"] != stamp
                or not version.binding.matches(version.row)
            ):
                return
            transport = self.host._resolve_transport()
            install = self.host.enrolled_install_id()
            if transport and install:
                status = c._call_guard_status(
                    transport, tenant, install_id=install, offers=c.TYPED_OPTIONAL_OFFERS
                )
                self.observe(tenant, org, status, review=review, version=version)
        except (
            Exception
        ):  # noqa: BLE001 -- a failed refresh must never retry an already submitted grant
            logger.debug("Guard optional refresh unavailable", exc_info=True)

    def desktop_skipped(self, tenant: str, approval_id: str) -> None:
        """A desktop no skips just this item. Never grant the next by implication."""
        shown = self.settings(tenant).prompt
        if shown and shown.approval_id == approval_id:
            self.refresh(tenant, shown.org_display_name, stamp=f"{shown.mirror_seq:032x}")

    def locked(self, tenant: str, approval_id: str) -> bool:
        row = self._read(tenant)
        return bool(
            row
            and row["approval_id"] == approval_id
            and row["state"] in (c.PROMPT_COMMITTING, c.PROMPT_ACCEPTED)
        )

    def answer(
        self,
        shown: Choice,
        *,
        yes: bool,
        capability: bool,
        signature: bool | None = None,
        source: str = "tui",
    ) -> c.AcceptOutcome:
        from local_operator.harness.approval import admit_increasing

        tenant = shown.tenant
        # The bearer-gated standalone desktop stop, like legacy withdrawal,
        # needs no increasing authority. It can only match the stored safety
        # removal below, never a grant, a skip or a processor decision.
        desktop_stop = (
            source == "desktop"
            and yes
            and shown.removing
            and shown.item == SAFETY
            and not shown.approval_id
            and signature is None
        )
        if not desktop_stop and (
            source not in ("desktop", "tui")
            or not admit_increasing(capability=capability, signature=signature)
            or (
                source == "desktop"
                and (signature is not True or shown.removing or not shown.approval_id)
            )
        ):
            self.host._record_refusal(
                tenant, shown.collection_rev, source, "guard_answer_not_admitted"
            )
            return c.AcceptOutcome("refused", "guard_answer_not_admitted")
        binding = self._binding(tenant)
        saved = self._read(tenant)
        changed = c.AcceptOutcome("refused", "guard_prompt_changed")
        if (
            not binding
            or not saved
            or not binding.matches(saved)
            or saved["state"] != c.PROMPT_PENDING
        ):
            return changed
        base, install = binding.base, binding.install
        view = self._view(saved, base)
        if shown not in (view.stops if shown.removing else (view.prompt,)):
            return changed
        stamp = secrets.token_hex(16)
        snapshot = json.loads(saved["snapshot"])
        if saved["approval_id"]:
            # Keep the exact request across interrupted claims and retries,
            # including a Stop while a sibling's offer is still outstanding.
            snapshot.setdefault("mirror", {"stamp": saved["stamp"], "skipped": saved["skipped"]})
        claimed_at = self.host._clock()
        with closing(self.host.store.connect()) as conn:
            # A status renewal can advance changed without moving the stamp or
            # snapshot. Only claim the lease whose age we can safely restore.
            conn.execute("BEGIN IMMEDIATE")
            if not self.host._current(shown):
                return changed
            if not conn.execute(
                "UPDATE guard_optional SET state=?, stamp=?, changed=?, snapshot=? WHERE tenant=? "
                "AND stamp=? AND state='pending' AND snapshot=? AND changed=? AND approval_id=?",
                (
                    c.PROMPT_COMMITTING,
                    stamp,
                    claimed_at,
                    json.dumps(snapshot, sort_keys=True),
                    tenant,
                    saved["stamp"],
                    saved["snapshot"],
                    saved["changed"],
                    saved["approval_id"],
                ),
            ).rowcount:
                return changed
            conn.commit()
        result = c.AcceptOutcome("failed", "guard_grant_failed")
        try:
            if not yes:
                result = c.AcceptOutcome("skipped")
            else:
                if shown.approval_id:
                    self.host._require_card_not_denied(shown.approval_id)
                transport = self.host._resolve_transport()
                if not transport or not self.host._current(shown):
                    return c.AcceptOutcome("failed", "guard_signed_out")
                status = c._call_guard_status(
                    transport, tenant, install_id=install, offers=c.TYPED_OPTIONAL_OFFERS
                )
                if not self.host._current(shown):
                    return changed
                fresh = _snapshot(status, base, shown.org_display_name)
                card = fresh["stops" if shown.removing else "offers"].get(shown.item)
                if (
                    not card
                    or card
                    != json.loads(saved["snapshot"])["stops" if shown.removing else "offers"][
                        shown.item
                    ]
                ):
                    return changed
                key = install_key.load(
                    self.host._key_store or install_key.default_store(self.root), install
                )
                if key is None:
                    return c.AcceptOutcome("failed", "guard_key_store_unavailable")
                current = self._read(tenant)
                if not current or current["stamp"] != stamp or self._binding(tenant) != binding:
                    return changed
                envelope = c.signed_grant(key, shown, install, self.host._clock(), optional=True)
                if not self.host._current(shown):
                    return changed
                response = transport.guard_grant(envelope)
                if (
                    response.get("tenant") != tenant
                    or response.get("collection_rev") != shown.collection_rev
                    or response.get("scopes") != list(shown.grant_scopes)
                    or response.get("kind")
                    not in (("narrowed", "unchanged") if shown.removing else ("widened",))
                ):
                    return result
                if self._binding(tenant) != binding:
                    return changed
                result = c.AcceptOutcome("revoked" if shown.removing else "granted")
            return result
        except Exception as exc:  # noqa: BLE001 -- no key recreation or automatic grant retry
            if getattr(exc, "code", None) == "guard_device_revoked":
                self.host.observe_device_revoked(namespace_epoch=shown.namespace_epoch)
            return result
        finally:
            # Retire the claimed row only for an answer the server confirmed
            # (or a skip, which needs no server). Anything else -- offline, a
            # failed or unreadable reply, a changed card -- restores the
            # unchanged snapshot as pending under the claim stamp: the member
            # still sees what the server last confirmed (e.g. safety active,
            # with its Stop), never a local "off" that the next checkpoint
            # silently undoes. A grant applied but whose reply was lost is
            # narrowed by the next status read, as for any stale snapshot.
            if result.status == "granted":
                settled = c.PROMPT_ACCEPTED
            elif result.status in ("skipped", "revoked"):
                settled = c.PROMPT_SUPERSEDED
            else:
                settled = c.PROMPT_PENDING
            # Claim time bounds a crashed writer, not collection. Restore the
            # last confirmed observation atomically with pending on failure.
            changed_at = saved["changed"] if settled == c.PROMPT_PENDING else claimed_at
            # A local no is final even if the follow-up GET fails or crosses
            # a login boundary. The claim stamp keeps it on this owner only.
            skips = saved["skipped"]
            if settled == c.PROMPT_SUPERSEDED:
                skips = json.dumps(sorted(set(json.loads(skips)) | {shown.item}))
            self.host._exec(
                "UPDATE guard_optional SET state=?, changed=?, skipped=? "
                "WHERE tenant=? AND stamp=? AND state='committing'",
                (settled, changed_at, skips, tenant, stamp),
            )
            self.refresh(tenant, shown.org_display_name, stamp=stamp)
