"""Opt-in typed evidence and fail-closed assessments for completion checks.

Evidence IDs name content supplied by the embedder, never paths/URLs invented
by the checking model. This is deliberately independent of evaluation tasks:
any SDK caller can require a visual check without relying on prose disclaimers.
"""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import (
    AgentTool,
    ImageContent,
    TextContent,
    ToolResult,
)
from local_operator.harness.verifier import (
    MAX_FINDINGS_CHARS,
    PREVIEW_UNAVAILABLE_DETAIL,
    VerdictStatus,
    _bounded,
)

Modality = Literal["text", "image"]


def validate_required_image(image: ImageContent) -> None:
    """Required evidence cannot rely on the ordinary unknown-format tolerance.

    The normal render deliberately preserves opaque bytes for the provider.
    A completion check instead needs a positive decodable-image answer; use
    Pillow's existing decoder, without adding a second resizing/size policy.
    """
    from PIL import Image

    try:
        payload = base64.b64decode(image.data, validate=True)
        with Image.open(io.BytesIO(payload)) as decoded:
            decoded.verify()
        # Some containers' verify() checks only their header. A truncated JPEG
        # is not visual evidence merely because its dimensions can be read.
        with Image.open(io.BytesIO(payload)) as decoded:
            decoded.load()
    except Exception as error:
        raise ValueError("required image evidence is missing or corrupt") from error


#: Minimum verified-requirement coverage and maximum UNVERIFIED rows allowed
#: for ``PASS`` when ``allow_minor_unverified=True`` (Critic v2.1 mode).
#: Keeps ``3/4`` (75%), ``4/5`` (80%), and ``7/8`` (87.5%) passing while
#: rejecting low-coverage rubber-stamps such as ``1/4`` (25%) or ``6/8`` with
#: 2 ``UNVERIFIED`` rows into ``INCONCLUSIVE``.
CRITIC_V2_MIN_COVERAGE_NUM = 3
CRITIC_V2_MIN_COVERAGE_DEN = 4
CRITIC_V2_MAX_UNVERIFIED = 1


@dataclass(frozen=True)
class VerifierEvidenceItem:
    evidence_id: str
    content: TextContent | ImageContent
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("evidence_id must be nonempty")

    @property
    def modality(self) -> Modality:
        return "image" if isinstance(self.content, ImageContent) else "text"


@dataclass(frozen=True)
class VerifierEvidence:
    items: tuple[VerifierEvidenceItem, ...] = ()
    required_modalities: frozenset[Modality] = frozenset()
    # When true (Critic v2.1 mode), at most one peripheral ``UNVERIFIED`` row
    # may remain for ``PASS`` provided zero ``UNMET`` rows exist, every ``MET``
    # row has valid citations, all required modalities are assessed, at least
    # one evidenced ``MET`` row exists, AND ``met_verified / total_reqs >= 0.75``.
    allow_minor_unverified: bool = False
    # Flipped to True when a host preview renderer binary is unavailable on this
    # machine (``PreviewUnavailableError`` / ``PREVIEW_UNAVAILABLE_DETAIL``), so
    # ``assess_completion`` relaxes a required ``"image"`` modality rather than
    # deadlocking into ``INCONCLUSIVE``.
    preview_unavailable: bool = field(default=False, compare=False)
    # Only results actually delivered through this check's counted host tools
    # enter the registry. Mutable state is per verification, not global/session.
    _inspections: dict[str, VerifierEvidenceItem] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    # Ordered per-tool-call sibling Evidence ID groups (e.g. a ``render_preview``
    # or ``browser_inspect`` call delivering a text summary + image block(s)).
    _call_groups: list[tuple[str, ...]] = field(
        default_factory=list, init=False, compare=False, repr=False
    )

    def mark_preview_unavailable(self) -> None:
        """Record that host visual preview rendering was unavailable during this check."""
        object.__setattr__(self, "preview_unavailable", True)

    def sibling_ids(self, evidence_id: str) -> tuple[str, ...]:
        """Return all Evidence IDs delivered by the same tool call as ``evidence_id``."""
        for group in self._call_groups:
            if evidence_id in group:
                return group
        return (evidence_id,)

    @property
    def registry(self) -> dict[str, VerifierEvidenceItem]:
        return {**{item.evidence_id: item for item in self.items}, **self._inspections}

    def record_result(self, result: ToolResult) -> ToolResult:
        if result.details and result.details.get(PREVIEW_UNAVAILABLE_DETAIL) is True:
            self.mark_preview_unavailable()
        if result.is_error:
            return result
        registered = []
        group_refs: list[str] = []
        for block in result.content:
            if isinstance(block, (TextContent, ImageContent)):
                # A caller-selected ID must not shadow an inspection receipt.
                number = len(self._inspections) + 1
                ref = f"inspection-{number}"
                while ref in self.registry:
                    number += 1
                    ref = f"inspection-{number}"
                item = VerifierEvidenceItem(ref, block)
                self._inspections[ref] = item
                group_refs.append(ref)
                registered += [TextContent(text=f"Evidence ID: {ref} ({item.modality})"), block]
            else:
                registered.append(block)
        if group_refs:
            self._call_groups.append(tuple(group_refs))
        return result.model_copy(update={"content": registered})

    def __post_init__(self) -> None:
        if len({item.evidence_id for item in self.items}) != len(self.items):
            raise ValueError("evidence IDs must be unique")
        if self.required_modalities - {"text", "image"}:
            raise ValueError("unsupported evidence modality")

    @property
    def images(self) -> tuple[ImageContent, ...]:
        return tuple(item.content for item in self.items if isinstance(item.content, ImageContent))

    def prompt(self) -> str:
        # ONE schema in words and ONE example that is itself a valid answer.
        # THE EXAMPLE ROW IS ``UNVERIFIED`` ON PURPOSE: it cites a real
        # supplied ID, so as ``MET`` it decoded to PASS whenever that item
        # satisfied the required modality -- a capped child that echoed the
        # prompt back verbatim would have passed the check it never ran
        # (PR #4236 review m2). ``UNVERIFIED`` is still a well-formed answer
        # and fails closed (INCONCLUSIVE) if copied.
        # The earlier text carried a pseudo-JSON template and listed evidence
        # as ``- frame:screen: image``; twelve recorded checks show what a
        # model made of that: eight added a ``verdict``/``verdict_line`` key to
        # reconcile this prompt with the role's VERDICT line, and two cited
        # the supplied frame as ``frame:screen:image``. So IDs are quoted and
        # the keys are enumerated, with the redundant ones named.
        cite = self.items[0] if self.items else None
        example = {
            "requirements": [
                {
                    "requirement": "one requirement from the request",
                    "status": "UNVERIFIED",
                    "modality": cite.modality if cite else "text",
                    # Only an ID this check really holds: an invented one in
                    # the example would be copied into an unresolvable row.
                    "evidence_ids": [cite.evidence_id if cite else "inspection-1"],
                    "findings": "what you observed in the cited evidence",
                }
            ]
        }
        rows = [
            "TYPED EVIDENCE (cite IDs exactly as quoted; modality in parentheses "
            "is not part of the ID):",
        ]
        for item in self.items:
            header = f"- {json.dumps(item.evidence_id)} ({item.modality})"
            if item.label and item.label.strip():
                header += f": {item.label.strip()}"
            if isinstance(item.content, TextContent):
                header += f"\n{item.content.text}"
            rows.append(header)
        if self.images:
            rows.append("Image blocks follow in the image-ID order listed above.")
        if self.required_modalities:
            rows.append("Required modalities: " + ", ".join(sorted(self.required_modalities)))
        rows.extend(
            [
                "Submit your final assessment by calling `submit_verdict` alone (only if "
                "`submit_verdict` is unavailable, return ONE JSON object with no markdown fence, "
                "no VERDICT line, and no surrounding prose).",
                'Schema: the object has exactly one key, "requirements": a non-empty array of '
                'rows, each with five keys: "requirement" (string), "status" ("MET", "UNMET", or '
                '"UNVERIFIED"), "modality" ("text" or "image"), "evidence_ids" (array of cited '
                'Evidence IDs), and "findings" (string). Do not add "verdict", "verdict_line", or '
                "other keys; the verdict is computed from the rows and extra keys are ignored.",
                "Example: " + json.dumps(example, separators=(",", ":")),
                # The example's status is a placeholder (see above); say so, or
                # the one concrete row in the prompt anchors answers on it.
                "The example shows the shape only: assign each row the status your own "
                "evidence supports.",
                # Two row rules that RAISE the bar, each from recorded checks.
                "UNMET requires an observed failure; a missing justification or an unreadable "
                "source is UNVERIFIED. MET requires observed content, not a filename, size or "
                "summary statistic. Each MET row must cite an Evidence ID of its own modality "
                "(do not infer unseen pixels from text); successful inspections return new "
                "Evidence IDs you may cite. When ready, call `submit_verdict` alone in a "
                "separate final turn.",
            ]
        )
        return "\n".join(rows)


#: Budget cues for a typed check. The shared ones end "ending with the VERDICT
#: line", which is right for the legacy format and contradicts this one: all
#: twelve recorded typed checks spent their command budget, so that sentence
#: was the last thing each read before answering, and eight answered with a
#: verdict key bolted onto the JSON. Critic v5 attaches the ungated
#: ``submit_verdict`` host tool, so capped turns instruct calling
#: ``submit_verdict`` first (with the raw JSON assessment object only as
#: fallback if ``submit_verdict`` is unavailable).
TYPED_COMMAND_BUDGET_REFUSAL = (
    "Command budget used ({limit} of {limit}): call `submit_verdict` now from what you "
    "have already seen (or, if `submit_verdict` is unavailable, return only the raw JSON "
    "assessment object)."
)
TYPED_REQUEST_BUDGET_REFUSAL = (
    "Request budget used: call `submit_verdict` now from what you have already seen "
    "(or, if `submit_verdict` is unavailable, return only the raw JSON assessment object)."
)

MALFORMED_ASSESSMENT = "Missing or malformed typed completion assessment"


# DECODE CONTRACT (both models). Every field the verdict reads is REQUIRED and
# strictly typed; a key the models do not declare is IGNORED, never read.
#
# Ignoring is safe only because of the first half: no field has a default, so
# a misspelt key (``evidence`` for ``evidence_ids``) still fails as a missing
# field instead of silently dropping what it meant to say, and nothing outside
# these fields can reach the verdict. ``extra="forbid"`` looked stricter and
# was not safer: models append a redundant ``verdict`` key to otherwise valid
# rows, and forbidding it threw away the rows -- an all-MET answer became
# INCONCLUSIVE and UNVERIFIED findings never reached the worker. A redundant
# key is not trusted in EITHER direction (it is free text; one was a whole
# sentence): ``"verdict": "PASS"`` beside an UNMET row is a FAIL, and a model
# that observed a failure must say so in a row.
class RequirementAssessment(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    requirement: str = Field(min_length=1, pattern=r"\S")
    status: Literal["MET", "UNMET", "UNVERIFIED"]
    modality: Modality
    evidence_ids: list[str]
    findings: str


class CompletionAssessment(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    requirements: list[RequirementAssessment] = Field(min_length=1)


_JSON_KINDS = {list: "array", str: "string", bool: "boolean", type(None): "null"}


def _quoted(value: object) -> str:
    """Model-authored text inside a diagnostic, on one line.

    JSON-escaping keeps a newline in it from starting a line of its own: the
    challenge builder reads ``UNMET: ...`` lines as repair cues, and a
    rejected answer must not be able to forge one.
    """

    return json.dumps(value, ensure_ascii=False)


#: Matches an opening markdown code fence immediately before the JSON object.
_OPENING_FENCE_SUFFIX_RE = re.compile(r"```(?:json)?[ \t]*$", re.IGNORECASE)
#: Matches a closing markdown code fence immediately after the JSON object.
_CLOSING_FENCE_PREFIX_RE = re.compile(r"^```(?=[ \t]*(?:\r?\n|$))")
#: Maximum brief leading or trailing prose tolerated around a single JSON object.
_MAX_SURROUNDING_PROSE_CHARS = 300


def _format_validation_error(error: ValidationError) -> str:
    """Render concise, single-path field diagnostics for a Pydantic ``ValidationError``."""
    problems = []
    for item in error.errors(include_url=False):
        where = ""
        for part in item["loc"]:
            where += f"[{part}]" if isinstance(part, int) else f".{part}" if where else part
        got = item["input"]
        # A scalar is worth echoing ("PARTIAL"); a container would repeat
        # the answer, and a missing field's input is its whole parent.
        echo = item["type"] != "missing" and not isinstance(got, (dict, list))
        problems.append(f"- {where}: {item['msg']}" + (f" (got {_quoted(got)})" if echo else ""))
    return "these fields are invalid:\n" + "\n".join(problems)


def _decode_assessment(text: str | None) -> CompletionAssessment:
    """Parse one answer or raise ``ValueError`` saying what was wrong with it.

    Tolerates optional markdown code fences (```` ```json ... ``` ````) — even
    when JSON string values themselves contain triple backticks — and brief
    leading/trailing prose around a single top-level JSON object before strict
    ``json.loads(..., object_pairs_hook=unique_object)`` and Pydantic validation.
    Pure prose (e.g. ``VERDICT: PASS`` without JSON), multiple top-level JSON
    objects, multiple code fences, duplicate keys, and overly long surrounding
    prose still fail closed.

    The message goes back to the worker and into the record, so it names the
    field: one fixed "malformed" sentence left eight recorded checks with
    nothing to act on, and nothing in the record to show that each answer
    was valid apart from one redundant key.
    """

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        # ``json`` keeps the LAST of two equal keys, so a duplicated
        # ``status`` could show a reader UNMET and the decoder MET.
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {_quoted(key)}.")
            result[key] = value
        return result

    raw = (text or "").strip()
    if not raw:
        raise ValueError("the check returned no answer.")

    def _try_extract_single_object(candidate: str) -> object | None:
        # Use ``JSONDecoder.raw_decode`` starting at the first ``{`` so JSON
        # string values containing triple backticks (e.g. code snippets in
        # ``findings``) are parsed by the JSON grammar rather than truncated by
        # a non-greedy regex fence matcher.
        first_brace = candidate.find("{")
        if first_brace < 0:
            return None
        decoder = json.JSONDecoder(object_pairs_hook=unique_object)
        obj, end_idx = decoder.raw_decode(candidate, first_brace)

        prefix = candidate[:first_brace].strip()
        suffix = candidate[end_idx:].strip()

        # Strip at most one matching outer markdown code-fence pair around the object.
        open_match = _OPENING_FENCE_SUFFIX_RE.search(prefix)
        close_match = _CLOSING_FENCE_PREFIX_RE.match(suffix)
        if open_match is not None and close_match is not None:
            prefix = prefix[: open_match.start()].strip()
            suffix = suffix[close_match.end() :].strip()

        # Reject unmatched/extra fences, a second JSON object, or overly long prose.
        if (
            "```" in prefix
            or "```" in suffix
            or "{" in prefix
            or "{" in suffix
            or len(prefix) > _MAX_SURROUNDING_PROSE_CHARS
            or len(suffix) > _MAX_SURROUNDING_PROSE_CHARS
        ):
            return None
        return obj

    try:
        decoded: object = json.loads(raw, object_pairs_hook=unique_object)
    except json.JSONDecodeError as original_error:
        try:
            extracted = _try_extract_single_object(raw)
        except json.JSONDecodeError as extract_error:
            raise ValueError(
                f"the answer is not one JSON object ({extract_error.msg} at line "
                f"{extract_error.lineno} column {extract_error.colno})."
            ) from extract_error
        if extracted is None:
            raise ValueError(
                f"the answer is not one JSON object ({original_error.msg} at line "
                f"{original_error.lineno} column {original_error.colno})."
            ) from original_error
        decoded = extracted
    if not isinstance(decoded, dict):
        kind = _JSON_KINDS.get(type(decoded), "number")
        raise ValueError(f'the top level is a JSON {kind}, not an object with "requirements".')
    try:
        return CompletionAssessment.model_validate(decoded)
    except ValidationError as error:
        raise ValueError(_format_validation_error(error)) from error


@dataclass(frozen=True)
class _AssessmentEvaluation:
    status: VerdictStatus
    findings: str
    has_unmet: bool
    citation_gaps: tuple[str, ...]
    missing_modalities: tuple[str, ...]
    solely_citation_or_modality_gap: bool


def _evaluate_assessment(
    assessment: CompletionAssessment,
    evidence: VerifierEvidence,
    *,
    allow_minor_unverified: bool | None = None,
) -> _AssessmentEvaluation:
    """Shared deterministic evaluation for decoded or tool-submitted assessments."""
    minor_unverified_ok = (
        evidence.allow_minor_unverified
        if allow_minor_unverified is None
        else allow_minor_unverified
    )
    # Repair cues first so a long MET explanation cannot crowd them out of the
    # existing outward findings budget: an observed failure, then what could
    # not be checked, then what held.
    order = ("UNMET", "UNVERIFIED", "MET")
    rows = "\n".join(
        f"{row.status}: {row.requirement}\n{row.findings}"
        for row in sorted(assessment.requirements, key=lambda row: order.index(row.status))
    )
    if any(row.status == "UNMET" for row in assessment.requirements):
        return _AssessmentEvaluation(
            status="FAIL",
            findings=_bounded(rows, MAX_FINDINGS_CHARS),
            has_unmet=True,
            citation_gaps=(),
            missing_modalities=(),
            solely_citation_or_modality_gap=False,
        )
    registry = {ref: item.modality for ref, item in evidence.registry.items()}
    used: set[str] = set()
    # Why each row fell short, by its position in the answer. "Required
    # evidence was not verified." alone gave a worker whose every row was MET
    # nothing to act on, and hid that the shortfall was the checker's citation
    # (an ID it mistyped, an image claim resting on text receipts).
    gaps: list[str] = []
    citation_gaps: list[str] = []
    unverified_gaps: list[str] = []
    unverified_named: list[str] = []
    met_verified = 0
    met_rows = 0
    for number, row in enumerate(assessment.requirements, 1):
        unknown = [ref for ref in row.evidence_ids if ref not in registry]
        if row.status != "MET":
            note = f"requirement {number} is {row.status}"
            if minor_unverified_ok:
                unverified_gaps.append(note)
                req_short = " ".join(row.requirement.split())
                if len(req_short) > 90:
                    req_short = req_short[:87] + "..."
                unverified_named.append(f"requirement {number} ({_quoted(req_short)})")
            else:
                gaps.append(note)
                unverified_gaps.append(note)
        elif not row.evidence_ids:
            met_rows += 1
            msg = f"requirement {number} cites no evidence"
            gaps.append(msg)
            citation_gaps.append(msg)
        elif unknown:
            met_rows += 1
            msg = (
                f"requirement {number} cites evidence that was never supplied or returned "
                f"({', '.join(map(_quoted, unknown))})"
            )
            gaps.append(msg)
            citation_gaps.append(msg)
        elif not (
            any(registry[ref] == row.modality for ref in row.evidence_ids)
            or (
                row.modality == "image"
                and any(
                    registry.get(sibling) == "image"
                    for ref in row.evidence_ids
                    for sibling in evidence.sibling_ids(ref)
                )
            )
        ):
            met_rows += 1
            msg = (
                f"requirement {number} is assessed as {row.modality} but cites no "
                f"{row.modality} evidence"
            )
            gaps.append(msg)
            citation_gaps.append(msg)
        else:
            met_rows += 1
            used.add(row.modality)
            met_verified += 1

    total_reqs = len(assessment.requirements)
    unverified_count = len(unverified_gaps)
    effective_required = (
        evidence.required_modalities - {"image"}
        if evidence.preview_unavailable
        else evidence.required_modalities
    )
    missing = tuple(sorted(effective_required - used))

    # Would UNVERIFIED rows still block PASS even if every citation/modality gap
    # were repaired? Used by ``submit_verdict`` so 1-shot validation retries only
    # fire when the downgrade to INCONCLUSIVE is SOLELY a citation/modality gap.
    if unverified_count == 0:
        unverified_blocks_pass = False
    elif not minor_unverified_ok:
        unverified_blocks_pass = True
    else:
        unverified_blocks_pass = (
            met_rows == 0
            or unverified_count > CRITIC_V2_MAX_UNVERIFIED
            or met_rows * CRITIC_V2_MIN_COVERAGE_DEN < total_reqs * CRITIC_V2_MIN_COVERAGE_NUM
        )
    solely_gap = (not unverified_blocks_pass) and bool(citation_gaps or missing)

    # The reason leads and shares the one budget with the rows, so truncation
    # can never drop the sentence that says why this is not a PASS.
    if gaps:
        reason = "Required evidence was not verified: " + "; ".join(gaps) + "."
        return _AssessmentEvaluation(
            status="INCONCLUSIVE",
            findings=_bounded(f"{reason}\n{rows}", MAX_FINDINGS_CHARS),
            has_unmet=False,
            citation_gaps=tuple(citation_gaps),
            missing_modalities=missing,
            solely_citation_or_modality_gap=solely_gap,
        )
    if minor_unverified_ok and met_verified == 0:
        reason = (
            f"Required evidence was not verified (0/{total_reqs} MET = 0%): "
            + "; ".join(unverified_gaps)
            + "."
        )
        return _AssessmentEvaluation(
            status="INCONCLUSIVE",
            findings=_bounded(f"{reason}\n{rows}", MAX_FINDINGS_CHARS),
            has_unmet=False,
            citation_gaps=(),
            missing_modalities=missing,
            solely_citation_or_modality_gap=False,
        )
    if missing:
        reason = (
            "Required media was not assessed: no MET requirement cites "
            f"{' or '.join(missing)} evidence."
        )
        return _AssessmentEvaluation(
            status="INCONCLUSIVE",
            findings=_bounded(f"{reason}\n{rows}", MAX_FINDINGS_CHARS),
            has_unmet=False,
            citation_gaps=(),
            missing_modalities=missing,
            solely_citation_or_modality_gap=solely_gap,
        )
    if minor_unverified_ok and (
        unverified_count > CRITIC_V2_MAX_UNVERIFIED
        or met_verified * CRITIC_V2_MIN_COVERAGE_DEN < total_reqs * CRITIC_V2_MIN_COVERAGE_NUM
    ):
        pct = round(100.0 * met_verified / total_reqs)
        reason = (
            f"Insufficient verification coverage ({met_verified}/{total_reqs} MET = {pct}%, "
            f"{unverified_count} UNVERIFIED; require >=75% MET and <=1 UNVERIFIED): "
            + "; ".join(unverified_named)
            + "."
        )
        return _AssessmentEvaluation(
            status="INCONCLUSIVE",
            findings=_bounded(f"{reason}\n{rows}", MAX_FINDINGS_CHARS),
            has_unmet=False,
            citation_gaps=(),
            missing_modalities=(),
            solely_citation_or_modality_gap=False,
        )
    return _AssessmentEvaluation(
        status="PASS",
        findings=_bounded(rows, MAX_FINDINGS_CHARS),
        has_unmet=False,
        citation_gaps=(),
        missing_modalities=(),
        solely_citation_or_modality_gap=False,
    )


def assess_completion_model(
    assessment: CompletionAssessment,
    evidence: VerifierEvidence,
    *,
    allow_minor_unverified: bool | None = None,
) -> tuple[VerdictStatus, str]:
    """Evaluate a validated :class:`CompletionAssessment` against ``evidence``."""
    outcome = _evaluate_assessment(
        assessment,
        evidence,
        allow_minor_unverified=allow_minor_unverified,
    )
    return outcome.status, outcome.findings


def assess_completion(
    text: str | None,
    evidence: VerifierEvidence,
    *,
    allow_minor_unverified: bool | None = None,
) -> tuple[VerdictStatus, str]:
    """One decoder for normal and capped answers; no prose phrase matching.

    The verdict is derived ONLY from the typed rows and the receipts this
    check admitted (see the decode contract above the models). This validates
    the requirements the model enumerated, not a claim that the model found
    every requirement in the request. UNMET remains a repair cue in the legacy
    outward findings shape used by completion challenges.

    When ``allow_minor_unverified`` is enabled (either explicitly or on
    ``evidence.allow_minor_unverified`` — Critic v2.1 mode), ``PASS`` requires:
    zero ``UNMET`` rows, valid citations on every ``MET`` row, all
    ``required_modalities`` covered, at least one evidenced ``MET`` row,
    at most one ``UNVERIFIED`` row (``unverified_count <= 1``), AND at least
    75% verified coverage (``met_verified / total_reqs >= 0.75``).
    """

    try:
        assessment = _decode_assessment(text)
    except ValueError as error:
        return "INCONCLUSIVE", _bounded(f"{MALFORMED_ASSESSMENT}: {error}", MAX_FINDINGS_CHARS)
    return assess_completion_model(
        assessment,
        evidence,
        allow_minor_unverified=allow_minor_unverified,
    )


def cited_unmet_images_from_assessment(
    assessment: CompletionAssessment,
    evidence: VerifierEvidence,
    *,
    max_images: int = 2,
) -> tuple[ImageContent, ...]:
    """Extract up to ``max_images`` images cited by ``UNMET`` rows (direct or sibling).

    Used to forward the Critic's actual rendered preview, crop zoom, or browser
    screenshot directly to the repairing parent turn without ever leaking images
    from ``MET`` rows or duplicating identical frames.
    """
    cap = int(max_images)
    if cap <= 0:
        return ()

    registry = evidence.registry
    collected: list[ImageContent] = []
    seen_refs: set[str] = set()
    seen_payloads: set[tuple[str, str]] = set()

    def _try_add(ref: str) -> bool:
        if ref in seen_refs:
            return False
        item = registry.get(ref)
        if item is None or not isinstance(item.content, ImageContent):
            return False
        seen_refs.add(ref)
        payload_key = (item.content.mime_type, item.content.data)
        if payload_key in seen_payloads:
            return False
        seen_payloads.add(payload_key)
        collected.append(item.content)
        return len(collected) >= cap

    for row in assessment.requirements:
        if row.status != "UNMET":
            continue
        # Direct image citations take priority over sibling-group resolution.
        for ref in row.evidence_ids:
            if _try_add(ref):
                return tuple(collected)
        for ref in row.evidence_ids:
            item = registry.get(ref)
            if item is None or isinstance(item.content, ImageContent):
                continue
            for sibling in evidence.sibling_ids(ref):
                if _try_add(sibling):
                    return tuple(collected)

    return tuple(collected)


def cited_unmet_images(
    text: str | None,
    evidence: VerifierEvidence,
    *,
    max_images: int = 2,
) -> tuple[ImageContent, ...]:
    """Decode raw assessment JSON ``text`` and return up to ``max_images`` UNMET images."""
    cap = int(max_images)
    if cap <= 0:
        return ()
    try:
        assessment = _decode_assessment(text)
    except ValueError:
        return ()
    return cited_unmet_images_from_assessment(assessment, evidence, max_images=cap)


#: Name of the Gen 12 Critic v5 terminal structured-verdict host tool.
SUBMIT_VERDICT_TOOL_NAME = "submit_verdict"

_SUBMIT_VERDICT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "requirement": {"type": "string", "minLength": 1},
                    "status": {"type": "string", "enum": ["MET", "UNMET", "UNVERIFIED"]},
                    "modality": {"type": "string", "enum": ["text", "image"]},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "findings": {"type": "string", "minLength": 1},
                },
                "required": ["requirement", "status", "modality", "evidence_ids", "findings"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["requirements"],
    "additionalProperties": False,
}


def build_submit_verdict_tool(
    evidence: VerifierEvidence,
    *,
    state: dict[str, Any],
    on_accepted: Callable[[], None] | None = None,
    can_retry_validation: Callable[[], bool] | None = None,
    is_parallel_with_inspect: Callable[[], bool] | None = None,
) -> AgentTool:
    """Build the Critic v5 ``submit_verdict`` terminal host tool.

    Replaces fragile free-text JSON parsing with a constrained JSON Schema tool
    call validated synchronously against :class:`CompletionAssessment` and
    ``evidence``. On acceptance it records ``state["submitted_assessment"]`` and
    invokes ``on_accepted`` (which can flip :attr:`ChildSurface.stop_when` so
    the loop ends immediately with zero wasted follow-up request).

    Guards:
    * Refuses parallel calls issued alongside ``inspect_target`` so the Critic
      cannot submit a verdict before seeing the inspection result.
    * Offers at most ONE in-loop validation retry (when ``can_retry_validation``
      permits and ``state.get("validation_retries", 0) < 1``) when the
      submission would be downgraded to ``INCONCLUSIVE`` SOLELY because of
      invalid/missing Evidence IDs or missing ``required_modalities``, naming
      the exact valid IDs in ``evidence.registry``.
    """

    def _error_result(tool_call_id: str, message: str) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=SUBMIT_VERDICT_TOOL_NAME,
            content=[TextContent(text=message)],
            is_error=True,
        )

    async def execute(  # type: ignore[no-untyped-def]
        tool_call_id, args, signal=None, on_update=None, context=None
    ) -> ToolResult:
        del signal, on_update, context
        # Guard duplicate submit_verdict calls in a single assistant turn so the
        # first accepted verdict is never overwritten and on_accepted fires once.
        if state.get("submitted_assessment") is not None:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text="Verdict already recorded.")],
                is_error=False,
            )
        if is_parallel_with_inspect is not None and is_parallel_with_inspect():
            return _error_result(
                tool_call_id,
                "Call submit_verdict alone in a separate turn after all inspect_target "
                "calls finish.",
            )
        if not isinstance(args, dict):
            return _error_result(
                tool_call_id,
                'Invalid verdict payload: expected a JSON object with "requirements".',
            )
        try:
            assessment = CompletionAssessment.model_validate(args)
        except ValidationError as error:
            return _error_result(
                tool_call_id,
                f"Invalid submit_verdict arguments: {_format_validation_error(error)}",
            )
        empty_findings = [
            f"- requirements[{idx}].findings: "
            "String should have at least 1 non-whitespace character"
            for idx, row in enumerate(assessment.requirements)
            if not row.findings.strip()
        ]
        if empty_findings:
            return _error_result(
                tool_call_id,
                "Invalid submit_verdict arguments: these fields are invalid:\n"
                + "\n".join(empty_findings),
            )

        evaluation = _evaluate_assessment(assessment, evidence)
        if (
            evaluation.status == "INCONCLUSIVE"
            and evaluation.solely_citation_or_modality_gap
            and can_retry_validation is not None
            and can_retry_validation()
            and int(state.get("validation_retries", 0)) < 1
        ):
            state["validation_retries"] = int(state.get("validation_retries", 0)) + 1
            parts: list[str] = ["Verdict needs citation/modality fix before recording:"]
            if evaluation.citation_gaps:
                parts.append("Citation gaps: " + "; ".join(evaluation.citation_gaps) + ".")
            if evaluation.missing_modalities:
                parts.append(
                    "Missing required modality: "
                    + ", ".join(evaluation.missing_modalities)
                    + " (cite an Evidence ID of that modality, or inspect it first)."
                )
            valid_ids = [
                f"{_quoted(ref)} ({item.modality})" for ref, item in evidence.registry.items()
            ]
            if valid_ids:
                parts.append("Valid Evidence IDs in this check: " + ", ".join(valid_ids) + ".")
            else:
                parts.append(
                    "Valid Evidence IDs in this check: (none yet — call inspect_target first)."
                )
            parts.append("Fix the cited Evidence IDs / required modality and call submit_verdict.")
            return _error_result(tool_call_id, " ".join(parts))

        state["submitted_assessment"] = assessment
        if on_accepted is not None:
            on_accepted()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=SUBMIT_VERDICT_TOOL_NAME,
            content=[TextContent(text="Verdict recorded.")],
            is_error=False,
        )

    return AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME,
        label="Submit verdict",
        description=(
            "Submit your final structured completion assessment. Call submit_verdict ALONE "
            "in a separate final turn AFTER all inspect_target calls finish (never in parallel "
            "with inspect_target). Provide one row per concrete requirement with status "
            "('MET', 'UNMET', or 'UNVERIFIED'), modality ('text' or 'image'), observed "
            "evidence_ids (exact IDs like 'inspection-1' or 'frame:final_screen'), and "
            "concise findings."
        ),
        parameters=_SUBMIT_VERDICT_PARAMETERS,
        approval_tier="read",
        concurrency="exclusive",
        execute=execute,
    )
