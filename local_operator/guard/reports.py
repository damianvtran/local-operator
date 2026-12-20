"""Agent-drafted Guard reports, confirmed only by a person (Guard RFC v0.9 §9.2', slice L2b).

WHAT. An agent that notices a credential exposed in its own work, or a
guardrail that blocked legitimate work, can DRAFT a one-shot report through the
``guard`` tool (``tools/guard_tool.py``). A draft is one row in
``<config_dir>/guard/reports.sqlite3`` holding exactly two facts: the tenant and
a closed-enum ``kind``. Nothing else is accepted, so no secret, path, command or
free text can ride a report (RFC §5.5 "enum-only events"; redaction is not a
filter here, it is the absence of any field that could carry content).

THE MODEL CANNOT SEND ONE (§9.2'). A report leaves this computer only after a
person confirms it at a host surface (``/guard`` in the TUI today; the desktop
approvals panel and the phone in slices U1/M1). :meth:`GuardReports.confirm`
asks :func:`harness.approval.admit_increasing` -- the same policy the consent
accept uses -- and nothing else. The tool can only call :meth:`draft`; it never
holds the capability, so a model, a peer ``send``, ``bridge_decide`` or
``--yolo`` cannot reach ``confirm``.

NOTHING IS SENT IN THIS SLICE. The server half (the pending-action create +
signed atomic consume, agent-server A3) is not built, and this module imports
no network client.

A LOCAL ``confirmed`` ROW IS NEVER UPLOAD AUTHORITY (security round 1, S-2).
``confirm`` takes caller-asserted facts and the file is same-user writable, so
any same-user process can forge a ``confirmed`` row (``UPDATE drafts SET
state='confirmed'``); today that is inside the accepted same-user residual only
because nothing is sent. A3 must therefore NOT build an uploader that signs
``confirmed`` rows in bulk -- that would make the install key a confused deputy
for whoever forged the row. Per RFC §9.2', the install-key signature over
``{action_id, digest, nonce}`` is produced INSIDE the person's admitted confirm
gesture, against a server pending action created for that gesture and within
its ``confirm_deadline``; a row confirmed before A3 exists re-raises the host
prompt when A3 ships. ``confirmed`` here means "a person said yes on this
computer", nothing more.

ZERO-COST WHERE GUARD IS ABSENT. Construction does no I/O; the file is created
by the first :meth:`draft`, which the tool only offers where an org has turned
Guard on for this member (``guard.surface.guard_available``).
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

_ACTION_ID_RE: Final = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_DIGEST_RE: Final = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")

GUARD_REPORTS_SCHEMA_VERSION: Final = 3

#: The closed report vocabulary. ``credential_exposure``,
#: ``excessive_guardrail``, and ``unnecessary_blocking`` are the self-report
#: kinds agents can draft; ``other`` exists so a person can still flag something
#: without the agent inventing a free-text kind. Extending this set is a server
#: contract change (§10' releases per-``kind`` counts), never a client-side
#: convenience.
REPORT_KINDS: Final = (
    "credential_exposure",
    "excessive_guardrail",
    "unnecessary_blocking",
    "other",
)

DRAFTED: Final = "drafted"
CONFIRMED: Final = "confirmed"
DISCARDED: Final = "discarded"

_BUSY_TIMEOUT_S: Final = 5.0

_DDL: Final = (
    "CREATE TABLE drafts (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL,"
    " created_at REAL NOT NULL, state TEXT NOT NULL, decided_at REAL, decided_via TEXT,"
    " detection_category TEXT, rule_source TEXT, friction_kind TEXT)",
)


class GuardReportRefused(Exception):
    """A report operation was refused; nothing was drafted, confirmed or sent."""

    def __init__(self, code: str, message: str, *, org_name: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.org_name = org_name


@dataclass(frozen=True)
class ReportDraft:
    id: str
    tenant: str
    kind: str
    created_at: float
    state: str
    decided_via: str | None = None
    detection_category: str | None = None
    rule_source: str | None = None
    friction_kind: str | None = None


@dataclass(frozen=True)
class ReportReceipt:
    """Server receipt for a deliberate settings-only one-shot signed report."""

    receipt_id: str
    action_id: str
    digest: str
    committed_at: str
    tenant: str
    kind: str


def guard_reports_path(config_dir: Path | str) -> Path:
    return Path(config_dir) / "guard" / "reports.sqlite3"


class GuardReports:
    """Draft (tool), confirm / discard (host only) for one config root."""

    def __init__(self, config_dir: Path | str) -> None:
        self._path = guard_reports_path(config_dir)

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def _connect(self) -> sqlite3.Connection:
        # Same house rules as guard/consent.py: 0700 dir, 0600 file, an unknown
        # schema generation is refused rather than silently re-created.
        self._path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self._path.parent, 0o700)
        existed = self._path.exists() and self._path.stat().st_size > 0
        conn = sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            os.chmod(self._path, 0o600)
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
            except sqlite3.DatabaseError as exc:
                # Not SQLite at all: refused as damaged like an unknown generation,
                # so callers handle one typed refusal (review R1-3).
                raise GuardReportRefused(
                    "report_store_damaged", "the Guard report store is not a database"
                ) from exc
            if existed and version not in (1, 2, GUARD_REPORTS_SCHEMA_VERSION):
                raise GuardReportRefused(
                    "report_store_damaged", "the Guard report store has an unknown schema"
                )
            if not version:
                conn.execute("BEGIN IMMEDIATE")
                for statement in _DDL:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {GUARD_REPORTS_SCHEMA_VERSION}")
                conn.execute("COMMIT")
            elif version in (1, 2):
                conn.execute("BEGIN IMMEDIATE")
                cols = {r[1] for r in conn.execute("PRAGMA table_info(drafts)").fetchall()}
                if "detection_category" not in cols:
                    conn.execute("ALTER TABLE drafts ADD COLUMN detection_category TEXT")
                if "rule_source" not in cols:
                    conn.execute("ALTER TABLE drafts ADD COLUMN rule_source TEXT")
                if "friction_kind" not in cols:
                    conn.execute("ALTER TABLE drafts ADD COLUMN friction_kind TEXT")
                conn.execute(f"PRAGMA user_version = {GUARD_REPORTS_SCHEMA_VERSION}")
                conn.execute("COMMIT")
        except BaseException:
            conn.close()
            raise
        return conn

    # -- the tool's one verb ------------------------------------------------

    def draft(
        self,
        tenant: str,
        kind: str,
        *,
        detection_category: str | None = None,
        rule_source: str | None = None,
        friction_kind: str | None = None,
    ) -> tuple[ReportDraft, bool]:
        """``(draft, created)``. An open draft of the same kind is returned, not duplicated.

        That de-dup is the whole bound on open drafts: at most one per kind per
        tenant, so a model looping on ``report_draft`` cannot bury the member's
        ``/guard`` screen. The server's own quota is 3 per member per kind per
        day (§9.2'), so one open draft per kind is all a person could usefully
        confirm (review R1-5: this note used to sit on an unrelated constant).
        """

        from .friction import FRICTION_KIND_SET
        from .ingest import REPORT_DETECTION_CATEGORIES, REPORT_RULE_SOURCES

        if kind not in REPORT_KINDS:
            raise GuardReportRefused(
                "report_kind_unknown", f"kind must be one of {', '.join(REPORT_KINDS)}"
            )
        if kind == "unnecessary_blocking":
            if friction_kind is None or friction_kind not in FRICTION_KIND_SET:
                raise GuardReportRefused(
                    "report_metadata_invalid",
                    "unnecessary_blocking report requires a closed Guard friction_kind",
                )
            if detection_category is not None or rule_source is not None:
                raise GuardReportRefused(
                    "report_metadata_invalid",
                    "detection_category and rule_source are not allowed for unnecessary_blocking",
                )
        elif friction_kind is not None:
            raise GuardReportRefused(
                "report_metadata_invalid",
                "friction_kind is only allowed when kind is 'unnecessary_blocking'",
            )
        if detection_category is not None and detection_category not in REPORT_DETECTION_CATEGORIES:
            raise GuardReportRefused(
                "report_metadata_invalid",
                "detection_category must be one of the closed Guard detection categories",
            )
        if rule_source is not None and rule_source not in REPORT_RULE_SOURCES:
            raise GuardReportRefused(
                "report_metadata_invalid",
                "rule_source must be one of the closed Guard rule sources",
            )
        if not tenant:
            raise GuardReportRefused("report_tenant_required", "no Guard organization")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM drafts WHERE tenant = ? AND kind = ? AND state = ?",
                (tenant, kind, DRAFTED),
            ).fetchone()
            if row is not None:
                conn.execute("COMMIT")
                return _draft(row), False
            draft = ReportDraft(
                id=f"grd_{uuid.uuid4().hex[:16]}",
                tenant=tenant,
                kind=kind,
                created_at=time.time(),
                state=DRAFTED,
                detection_category=detection_category,
                rule_source=rule_source,
                friction_kind=friction_kind,
            )
            conn.execute(
                "INSERT INTO drafts (id, tenant, kind, created_at, state,"
                " detection_category, rule_source, friction_kind)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    draft.id,
                    draft.tenant,
                    draft.kind,
                    draft.created_at,
                    draft.state,
                    draft.detection_category,
                    draft.rule_source,
                    draft.friction_kind,
                ),
            )
            conn.execute("COMMIT")
            return draft, True
        finally:
            conn.close()

    # -- reads ----------------------------------------------------------------

    def drafts(self, *, state: str = DRAFTED) -> list[ReportDraft]:
        if not self.exists():
            return []
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM drafts WHERE state = ? ORDER BY created_at", (state,)
            ).fetchall()
        finally:
            conn.close()
        return [_draft(row) for row in rows]

    def get(self, draft_id: str) -> ReportDraft | None:
        if not self.exists():
            return None
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        finally:
            conn.close()
        return None if row is None else _draft(row)

    # -- host-only answers ------------------------------------------------------

    def confirm(
        self, draft_id: str, *, capability: bool, signature: bool | None, surface: str
    ) -> ReportDraft:
        """Mark a draft ``confirmed`` iff the answer is ADMITTED (§9.2').

        A refusal changes nothing: the draft stays ``drafted`` for the person.
        """

        from local_operator.harness.approval import admit_increasing

        if not admit_increasing(capability=capability, signature=signature):
            raise GuardReportRefused(
                "report_answer_not_admitted",
                "a Guard report is sent only when you confirm it in /guard",
            )
        return self._settle(draft_id, CONFIRMED, surface)

    def discard(self, draft_id: str, *, surface: str) -> ReportDraft:
        """Discard is the safe direction, so it is ordinary (no admission)."""

        return self._settle(draft_id, DISCARDED, surface)

    def _settle(self, draft_id: str, state: str, surface: str) -> ReportDraft:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            changed = conn.execute(
                "UPDATE drafts SET state = ?, decided_at = ?, decided_via = ?"
                " WHERE id = ? AND state = ?",
                (state, time.time(), surface, draft_id, DRAFTED),
            ).rowcount
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
            conn.execute("COMMIT")
        finally:
            conn.close()
        if row is None:
            raise GuardReportRefused("report_not_found", "no such Guard report draft")
        if not changed:
            raise GuardReportRefused("report_already_answered", "this report was already answered")
        return _draft(row)


def _deadline_expired(raw_deadline: Any, now: float) -> bool:
    """Fail CLOSED on missing, unparseable, non-finite, or elapsed confirm deadlines (S-4)."""

    if raw_deadline is None or isinstance(raw_deadline, bool):
        return True
    if isinstance(raw_deadline, (int, float)):
        val = float(raw_deadline)
        return not math.isfinite(val) or val < now
    if isinstance(raw_deadline, str) and raw_deadline.strip():
        try:
            parsed = _dt.datetime.fromisoformat(raw_deadline.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=_dt.UTC)
            ts = parsed.timestamp()
            return not math.isfinite(ts) or ts < now
        except ValueError:
            return True
    return True


def send_settings_report(
    config_dir: Path | str,
    tenant: str,
    kind: str,
    *,
    capability: bool,
    signature: bool | None,
    surface: str,
    transport: Any = None,
    key_store: Any = None,
    clock: Callable[[], float] = time.time,
    detection_category: str | None = None,
    rule_source: str | None = None,
    friction_kind: str | None = None,
    harness: str | None = None,
    client_version: str | None = None,
    team_label: str | None = None,
    model_id: str | None = None,
    session_id: str | None = None,
    guardrails_enabled: bool | None = None,
    critical_override: bool | None = None,
    include_diagnostics: bool = True,
) -> ReportReceipt:
    """Deliberate settings-only one-shot signed report (``report-actions`` + ``consume``).

    CONTRACT:
    * Takes ``(tenant, kind)`` plus optional closed-enum diagnostic context
      (``detection_category``, ``rule_source``, ``harness``, ``client_version``,
      ``guardrails_enabled``, ``critical_override``) -- no free text, secret
      values, or file paths can enter the wire.
    * Requires ``admit_increasing(capability=..., signature=...)``.
    * **Works during Work Pause** (``work_scope.work_paused`` is intentionally
      NOT a blocker: a member who paused automatic work sharing can still send
      an explicit one-shot report).
    * **Blocked by Guard Stop** (revoked / revoke_pending / device_revoked /
      no live consent / namespace reset pending / missing ``reports`` scope).
    * Runs live ``POST /v1/guard/report-actions`` + immediate signed
      ``POST /v1/guard/report-actions/consume`` inside this admitted gesture.
    """

    del surface  # reserved for future audit metadata; never sent on wire
    from local_operator.guard import consent as _consent
    from local_operator.guard import diagnostics as _diag
    from local_operator.guard import friction as _friction
    from local_operator.guard import ingest, install_key
    from local_operator.harness.approval import admit_increasing

    if kind not in REPORT_KINDS:
        raise GuardReportRefused(
            "report_kind_unknown", f"kind must be one of {', '.join(REPORT_KINDS)}"
        )
    if kind == "unnecessary_blocking":
        if friction_kind is None or friction_kind not in _friction.FRICTION_KIND_SET:
            raise GuardReportRefused(
                "report_metadata_invalid",
                "unnecessary_blocking report requires a closed Guard friction_kind",
            )
        if detection_category is not None or rule_source is not None:
            raise GuardReportRefused(
                "report_metadata_invalid",
                "detection_category and rule_source are not allowed for unnecessary_blocking",
            )
    elif friction_kind is not None:
        raise GuardReportRefused(
            "report_metadata_invalid",
            "friction_kind is only allowed when kind is 'unnecessary_blocking'",
        )
    if (
        detection_category is not None
        and detection_category not in ingest.REPORT_DETECTION_CATEGORIES
    ):
        raise GuardReportRefused(
            "report_metadata_invalid",
            "detection_category must be one of the closed Guard detection categories",
        )
    if rule_source is not None and rule_source not in ingest.REPORT_RULE_SOURCES:
        raise GuardReportRefused(
            "report_metadata_invalid",
            "rule_source must be one of the closed Guard rule sources",
        )
    if not tenant:
        raise GuardReportRefused("report_tenant_required", "no Guard organization")
    if not admit_increasing(capability=capability, signature=signature):
        raise GuardReportRefused(
            "report_answer_not_admitted",
            "a Guard report is sent only when you confirm it from Guard settings",
        )

    root = Path(config_dir)
    host = _consent.GuardConsentHost(root, transport=None, mirror=False, key_store=key_store)
    if host.namespace_reset_pending():
        raise GuardReportRefused(
            "guard_namespace_reset_pending",
            "Radient Guard is resetting; try again after status refreshes.",
        )
    live = next((c for c in host.live_consents() if c["tenant"] == tenant), None)
    if live is None:
        raise GuardReportRefused(
            "guard_not_sharing",
            "Guard sharing is stopped for that organization on this computer.",
        )
    if "reports" not in set(live["scopes"]):
        raise GuardReportRefused(
            "guard_scope_not_consented",
            "One-shot reports are not enabled in your Guard consent for this organization.",
        )

    install_id = host.enrolled_install_id()
    if not install_id:
        raise GuardReportRefused("guard_not_enrolled", "This computer is not enrolled with Guard.")
    store = key_store or install_key.default_store(root)
    try:
        key = install_key.load(store, install_id)
    except install_key.GuardKeyStoreError as exc:
        raise GuardReportRefused(
            "guard_key_unavailable", "This computer's Guard signing key is unavailable."
        ) from exc
    if key is None:
        raise GuardReportRefused(
            "guard_key_unavailable", "This computer's Guard signing key is unavailable."
        )

    client: Any = (
        transport()
        if callable(transport) and not hasattr(transport, "guard_create_report_action_v2")
        else transport
    )
    step1_account: str | None = None
    used_person_client = False
    if client is None:
        from local_operator.hub_org import eligibility

        resolved = eligibility.person_client(root)
        if resolved is not None:
            client, step1_account = resolved
            used_person_client = True
        else:
            client = _consent.default_transport(root)
    if client is None:
        raise GuardReportRefused("guard_signed_out", "Sign in to Radient to send a Guard report.")

    revocation_gen = int(live["revocation_gen"])
    observed_epoch = live.get("namespace_epoch")
    now = float(clock())

    if include_diagnostics:
        from local_operator.guard import work_runtime as _wr

        if session_id:
            # Explicit session_id resolves context strictly for that tenant-verified
            # session (never falling back to an unrelated session or tenant).
            active_ctx = _wr.resolve_session_report_context(root, session_id, tenant)
        else:
            active_ctx = _wr.active_report_context(root, tenant)
        diag = _diag.collect_report_diagnostics(
            root,
            team_label=active_ctx.get("team_label"),
            model_id=active_ctx.get("model_id"),
        )
    else:
        diag = {}
    resolved_harness = harness if harness is not None else diag.get("harness")
    resolved_version = client_version if client_version is not None else diag.get("client_version")
    # The session can prove its tenant, but not that a display name is in
    # that tenant's Hub catalogue. Do not send a locally named team on a report.
    resolved_model = ingest.canonical_observability_model(
        model_id if model_id is not None else diag.get("model_id")
    )
    resolved_enabled = (
        guardrails_enabled if guardrails_enabled is not None else diag.get("guardrails_enabled")
    )
    resolved_override = (
        critical_override if critical_override is not None else diag.get("critical_override")
    )

    enriched = _consent.read_observability_enrichment(client, tenant, install_id) is True

    def check_live_before_write() -> None:
        # Status is a wire observation, and the read can outlive the consent or
        # account which admitted this settings gesture. Recheck before writing.
        current = next((c for c in host.live_consents() if c["tenant"] == tenant), None)
        if (
            host.namespace_reset_pending()
            or host.enrolled_install_id() != install_id
            or current is None
            or int(current["revocation_gen"]) != revocation_gen
            or current.get("namespace_epoch") != observed_epoch
            or "reports" not in set(current["scopes"])
        ):
            raise GuardReportRefused(
                "guard_not_sharing", "Guard sharing stopped before the report could be sent."
            )
        if used_person_client:
            resolved_now = eligibility.person_client(root)
            if resolved_now is None or (
                step1_account is not None and resolved_now[1] != step1_account
            ):
                raise GuardReportRefused(
                    "guard_account_changed",
                    "Signed-in Radient account changed; report was not sent.",
                )

    try:
        action_payload = ingest.build_report_action_payload(
            tenant=tenant,
            install_id=install_id,
            revocation_gen=revocation_gen,
            namespace_epoch=observed_epoch,
            kind=kind,
            ts=int(now),
            detection_category=detection_category,
            rule_source=rule_source,
            friction_kind=friction_kind,
            harness=resolved_harness,
            client_version=resolved_version,
            model_id=resolved_model,
            guardrails_enabled=resolved_enabled,
            critical_override=resolved_override,
            observability_enrichment=enriched,
        )
    except ValueError as exc:
        raise GuardReportRefused("report_metadata_invalid", str(exc)) from None
    while True:
        check_live_before_write()
        action_envelope = ingest.sign_report_action(key, action_payload)
        try:
            action_res = client.guard_create_report_action_v2(action_envelope)
        except Exception as exc:  # noqa: BLE001
            code = str(getattr(exc, "code", "") or "guard_report_action_failed")
            if (
                ingest.carries_observability_enrichment(action_payload)
                and ingest.is_wire_rejection(getattr(exc, "status_code", None), code)
                and _consent.read_observability_enrichment(client, tenant, install_id) is False
            ):
                # A specific 400 means no action was created. Keep the original
                # nonce and binding; do not retry a possibly-created action.
                action_payload = {
                    k: v for k, v in action_payload.items() if k not in ("team_label", "model_id")
                }
                continue
            if getattr(exc, "status_code", None) == 403 and code in (
                "org_mfa_enrollment_required",
                "org_mfa_reauth_required",
            ):
                from local_operator.providers.failover import org_mfa_guidance
                from local_operator.providers.oauth.callback_server import (
                    extract_org_mfa_org_name,
                )

                mfa_org = extract_org_mfa_org_name(getattr(exc, "details", None))
                raise GuardReportRefused(
                    code,
                    org_mfa_guidance(code, org_name=mfa_org, surface="wire", locale="en"),
                    org_name=mfa_org,
                ) from None
            raise GuardReportRefused(code, "Could not create Guard report action.") from None
        break

    if not isinstance(action_res, Mapping):
        raise GuardReportRefused(
            "guard_report_action_invalid", "Server returned an invalid Guard report action."
        )
    action_id = action_res.get("action_id")
    digest = action_res.get("digest")
    if (
        not isinstance(action_id, str)
        or not _ACTION_ID_RE.fullmatch(action_id)
        or not isinstance(digest, str)
        or not _DIGEST_RE.fullmatch(digest)
    ):
        raise GuardReportRefused(
            "guard_report_action_invalid", "Server response had an invalid action_id or digest."
        )
    if _deadline_expired(action_res.get("confirm_deadline"), float(clock())):
        raise GuardReportRefused(
            "guard_report_action_expired", "Report confirmation window expired; try again."
        )

    # S-4: Never blindly adopt a server-supplied namespace_epoch that disagrees
    # with our locally observed clean namespace epoch.
    resp_epoch = action_res.get("namespace_epoch")
    if resp_epoch is not None:
        if type(resp_epoch) is not int or resp_epoch < 1:
            raise GuardReportRefused(
                "guard_namespace_epoch_invalid",
                "Server returned an invalid Guard namespace epoch.",
            )
        if observed_epoch is not None and resp_epoch != observed_epoch:
            raise GuardReportRefused(
                "guard_namespace_epoch_mismatch",
                "Guard namespace epoch changed while sending report; try again.",
            )

    # S-4: Re-check live consent, namespace_reset_pending, and signed-in account
    # immediately before signing and submitting Step 2 (consume).
    if host.namespace_reset_pending():
        raise GuardReportRefused(
            "guard_namespace_reset_pending",
            "Radient Guard is resetting; report was not sent.",
        )
    live_step2 = next((c for c in host.live_consents() if c["tenant"] == tenant), None)
    if (
        live_step2 is None
        or int(live_step2["revocation_gen"]) != revocation_gen
        or live_step2.get("namespace_epoch") != observed_epoch
        or "reports" not in set(live_step2["scopes"])
    ):
        raise GuardReportRefused(
            "guard_not_sharing",
            "Guard sharing stopped before the report could be sent.",
        )
    if used_person_client:
        from local_operator.hub_org import eligibility

        resolved2 = eligibility.person_client(root)
        if resolved2 is None or (step1_account is not None and resolved2[1] != step1_account):
            raise GuardReportRefused(
                "guard_account_changed",
                "Signed-in Radient account changed; report was not sent.",
            )

    consume_payload = ingest.build_report_consume_payload(
        install_id=install_id,
        action_id=action_id,
        digest=digest,
        revocation_gen=revocation_gen,
        namespace_epoch=observed_epoch,
        ts=int(clock()),
    )
    consume_envelope = ingest.sign_report_consume(key, consume_payload)
    try:
        consume_res = client.guard_consume_report_action_v2(consume_envelope)
    except Exception as exc:  # noqa: BLE001
        code = str(getattr(exc, "code", "") or "guard_report_consume_failed")
        if getattr(exc, "status_code", None) == 403 and code in (
            "org_mfa_enrollment_required",
            "org_mfa_reauth_required",
        ):
            from local_operator.providers.failover import org_mfa_guidance
            from local_operator.providers.oauth.callback_server import (
                extract_org_mfa_org_name,
            )

            mfa_org = extract_org_mfa_org_name(getattr(exc, "details", None))
            raise GuardReportRefused(
                code,
                org_mfa_guidance(code, org_name=mfa_org, surface="wire", locale="en"),
                org_name=mfa_org,
            ) from None
        raise GuardReportRefused(code, "Could not send Guard report.") from None

    if not isinstance(consume_res, Mapping) or not isinstance(consume_res.get("receipt_id"), str):
        raise GuardReportRefused(
            "guard_report_consume_invalid", "Server returned an invalid Guard report receipt."
        )
    return ReportReceipt(
        receipt_id=str(consume_res["receipt_id"]),
        action_id=str(consume_res.get("action_id") or action_id),
        digest=str(consume_res.get("digest") or digest),
        committed_at=str(consume_res.get("committed_at") or ""),
        tenant=tenant,
        kind=kind,
    )


def _draft(row: sqlite3.Row) -> ReportDraft:
    keys = row.keys()
    return ReportDraft(
        id=row["id"],
        tenant=row["tenant"],
        kind=row["kind"],
        created_at=float(row["created_at"]),
        state=row["state"],
        decided_via=row["decided_via"],
        detection_category=row["detection_category"] if "detection_category" in keys else None,
        rule_source=row["rule_source"] if "rule_source" in keys else None,
        friction_kind=row["friction_kind"] if "friction_kind" in keys else None,
    )


__all__ = [
    "CONFIRMED",
    "DISCARDED",
    "DRAFTED",
    "GuardReportRefused",
    "GuardReports",
    "REPORT_KINDS",
    "ReportDraft",
    "ReportReceipt",
    "guard_reports_path",
    "send_settings_report",
]
