"""Dry-run the guardrail checkpoint against ONE call: no execution, no judge.

WHY. A rule you cannot test is a rule you tune by guesswork. The first evidence
that an ``action: block`` pattern is too broad is a call the user wanted run, and
the first evidence that it is too narrow is nothing at all — a pattern that never
fires looks exactly like one that is quietly broken. So the calibration loop needs
a way to ask, before trusting a change: *which rule matches this call, which action
fires, and what would the agent see*.

WHY A MODULE AND NOT A ``lop guardrails`` SUBCOMMAND. A subcommand is user-facing
surface: help text and labels that must be translated into every locale and
audited. The consumer here is an agent inside a session, whose ``eval`` kernel
already imports ``local_operator`` — a documented function is the whole surface
that is needed, and it adds no copy.

PURITY — what this module deliberately does NOT do. It never executes anything,
never calls the judge, never reads the conversation and never writes a file. It
loads the rule files its settings name through ``load_rules``, reuses the
checkpoint's own matching (``Rule.matches``/``call_text``) and the checkpoint's
own message builders, so the ``block`` text and the ``warn`` line printed here
are the same strings ``check_tool_call`` returns rather than a second description
of them that can drift.

WHAT IT CANNOT TELL YOU (the guide says this too). The preview evaluates ONE call
that you hand it: it does not prove the rule catches the forms you did not think
of, it does not run the tool, it does not ask the judge — a ``review`` rule is
reported as *what the judge would be asked*, never as a verdict — and it does not
model another session's config. Where the judge's answer decides, the report says
the answer is not known here instead of guessing it, and it models the checkpoint's
control flow rather than a simplified one: a ``review`` does not end evaluation
(the loop reads on when the judge allows), so a ``block`` behind one is reported
as reachable — that block is what refuses the call on an allow.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from local_operator.guardrails.check import (
    BUILTIN_HOLD_CLEANUP,
    BUILTIN_JUDGE,
    BUILTIN_PASS,
    BUILTIN_REFUSE_CREDENTIAL,
    BUILTIN_REFUSE_CRITICAL,
    BUILTIN_REFUSE_VANISHED,
    DANGEROUS_DELETE_RULE,
    FILE_DESTINATION_TOOLS,
    POLICY_WRITE_RULE,
    CallContext,
    GuardSettings,
    _build_delete_review_facts,
    _critical_text,
    _output_redactor,
    _safe_text,
    _sqlite_hint,
    _targets_text,
    apply_cleanup_consent,
    build_delete_case,
    builtin_branch,
    cleanup_consent_fresh,
    escalate_asked_targets,
    eval_delete_ranking,
    eval_delete_verdict,
    evidence_write_verdict,
    guard_version,
    read_settings,
    review_text,
    rule_block_text,
    rule_warn_text,
    stamp_guard_version,
    worktree_flagged,
)
from local_operator.guardrails.classify import (
    RankedTarget,
    Risk,
    Verdict,
    classify_bash,
    classify_targets,
)
from local_operator.guardrails.git_secrets import (
    PRE_PUSH_SECRET_LEAK_RULE,
    check_git_secret_leak,
)
from local_operator.guardrails.hostpath import os
from local_operator.guardrails.policy import hit_facts, hits_text, policy_hits
from local_operator.guardrails.resolve import CallReview, Target
from local_operator.guardrails.rules import call_text, load_rules
from local_operator.guardrails.secret_transform import (
    SECRET_TRANSFORM_RULE,
    check_secret_transform_leak,
)

#: ``""`` means the built-in layer does not apply (not bash, or no command text)
#: and is the only value a *rule* decision can report; every other value is the
#: branch ``check.builtin_branch`` chose, imported rather than re-spelled so the
#: preview cannot hold a second copy of the checkpoint's precedence.
#: Preview-only name for ``_dangerous_delete``'s ``case.lapsed_only`` branch:
#: ``builtin_branch`` says "judge", but the checkpoint refuses these paths
#: before any model when only a non-consenting ask points at them.
BUILTIN_REFUSE_LAPSED = "refuse-lapsed-ask"
BUILTIN_REFUSE_INCOMPLETE = "refuse-incomplete-review"
BUILTIN_REFUSE_GIT_SECRET_LEAK = "refuse-git-secret-leak"
BUILTIN_REFUSE_SECRET_TRANSFORM = "refuse-secret-transform"
_REFUSING = frozenset(
    {
        BUILTIN_REFUSE_CRITICAL,
        BUILTIN_REFUSE_CREDENTIAL,
        BUILTIN_REFUSE_LAPSED,
        BUILTIN_REFUSE_INCOMPLETE,
        BUILTIN_REFUSE_VANISHED,
        BUILTIN_HOLD_CLEANUP,
        BUILTIN_REFUSE_GIT_SECRET_LEAK,
        BUILTIN_REFUSE_SECRET_TRANSFORM,
    }
)

_LIMITS = (
    "not proven: this is ONE call against the rule files this preview loaded "
    "({dirs}). It does not run the call, does not ask the judge, does not read the "
    "conversation, and says nothing about forms of the call you did not hand it."
)


@dataclass(frozen=True)
class RulePreview:
    """One matching rule, and what the agent sees because of it.

    ``text`` is the exact string the checkpoint returns (``block``) or appends to
    the result (``warn``). It is empty for ``review``, where the text carries the
    judge's reason — an answer the preview must not fabricate; ``question`` and
    ``policy`` are what that answer would be asked about.

    ``gated_by`` names the ``review`` rule(s) above this one, comma-separated. The
    checkpoint only reads the next matching rule when the judge ALLOWED the review
    it just asked, so a rule with a gate is reached conditionally and its text is
    conditional too. Empty means the call reaches this rule unconditionally.
    """

    name: str
    action: str
    text: str = ""
    question: str = ""
    policy: str = ""
    gated_by: str = ""


@dataclass(frozen=True)
class PreviewReport:
    """What the checkpoint would do with one call, as far as is statically knowable.

    ``action`` is the furthest the preview can get WITHOUT an answer from the
    judge: ``refuse`` (the built-in layer refuses it before the rules run),
    ``block`` (a rule refuses it with no judge in front of that rule), ``review``
    (a judge's answer decides what happens next, and a ``block`` further down can
    still refuse the call if it allows), ``warn`` (nothing refuses it, so it runs
    with the ``warnings`` lines appended) or ``allow`` (nothing matches, it runs).

    ``allow`` and ``warn`` are only the whole story when no judge stands in front
    of the call: with ``builtin_effect == BUILTIN_JUDGE`` the built-in layer sends
    it to a judge first, and ``render`` says the outcome is undecided rather than
    claiming the call runs.

    ``warnings`` holds the lines the call's result will carry. A refusal carries
    none, so a ``block`` — and any call a later ``block`` will refuse — reports
    none: the ``warn`` rules that matched are under ``rules``, marked discarded.
    """

    tool: str
    call_text: str
    action: str = "allow"
    rule: str = ""
    text: str = ""
    warnings: tuple[str, ...] = ()
    rules: tuple[RulePreview, ...] = ()
    #: Rules that match this call but are never reached: a ``block`` rule above
    #: refuses before them in every branch (directly, or after the judge it is
    #: gated by denies the call too). A rule merely behind a ``review`` is NOT in
    #: here — the checkpoint keeps reading when the judge allows.
    not_evaluated: tuple[str, ...] = ()
    builtin_risk: str = ""
    builtin_targets: str = ""
    builtin_effect: str = ""
    #: Which built-in layer produced ``builtin_effect``: the delete review or the
    #: guard-policy-write review (``guardrails/policy.py``).
    builtin_rule: str = DANGEROUS_DELETE_RULE
    #: The built-in layer's own refusal text, byte for
    #: byte what the checkpoint returns; for a judge branch, its denial shape.
    builtin_text: str = ""
    #: For a judge branch: the per-target facts and the evidence list the
    #: judge would be shown (``check.build_delete_case``), so a preview names
    #: the creating call the checkpoint would accept, or says there is none.
    builtin_facts: tuple[str, ...] = ()
    #: The rule directories this preview actually loaded, so the report states its
    #: own basis instead of calling a candidate folder "the current rules".
    rule_dirs: tuple[str, ...] = ()
    #: The installed guard's version, the other half of the refusal-text
    #: ``(guard <version>)`` comparison the re-evaluation exception in
    #: ``check.REFUSAL_SCOPE`` asks for: one report carries both facts.
    guard_version: str = ""

    def render(self) -> str:
        """The report as text an agent reads back from its ``eval`` output."""
        lines = [f"preview: {self.tool}  {_one_line(self.call_text)}"]
        if self.guard_version:
            lines.append(f"guard: {self.guard_version} (installed)")
        if self.builtin_effect:
            lines.append(
                f"built-in {self.builtin_rule}: risk={self.builtin_risk or 'LOW'} "
                f"targets={self.builtin_targets} → {_EFFECT_WORDS[self.builtin_effect]}"
            )
            for fact in self.builtin_facts:
                lines.append(f"  {fact}")
            if self.builtin_text:
                prefix = (
                    "on denial the agent sees: "
                    if self.builtin_effect == BUILTIN_JUDGE
                    else "the agent sees: "
                )
                lines.append(f"  {prefix}{self.builtin_text}")
        for index, entry in enumerate(self.rules):
            lines.append(f"matches {entry.name} ({entry.action}):")
            if entry.action == "review":
                lines.append(f"  would go to the judge — question: {entry.question or '(none)'}")
                lines.append(f"  policy: {_one_line(entry.policy) or '(empty)'}")
                # The refusal text is built from the judge's reason, which this
                # module does not have. Quote its shape with the reason marked as
                # the placeholder so a reader knows which string is missing, not
                # invent an answer and present it as the verdict.
                lines.append(
                    "  on denial the agent sees: "
                    + review_text(entry.name, "<judge reason>", f"this {self.tool} call")
                )
                continue
            lines.append(f"  {self._label(index)}: {entry.text}")
        if self.not_evaluated:
            lines.append(
                "never reached — a block rule above refuses this call before them: "
                + ", ".join(self.not_evaluated)
            )
        judge_first = self.builtin_effect == BUILTIN_JUDGE
        if self.action == "block":
            if judge_first:
                lines.append(
                    f"verdict: BLOCK by {self.rule} — if the judge allows this call, "
                    "the text above is its result"
                )
            else:
                lines.append(f"verdict: BLOCK by {self.rule} — the text above is the call's result")
        elif self.action == "review":
            later_block = next((entry for entry in self.rules if entry.action == "block"), None)
            if later_block is not None:
                # The checkpoint returns only when the judge DENIES; on an allow
                # it keeps reading and this block is what refuses the call. Say
                # both, and say the answer is unknown — calling the later rule
                # unreachable would report the one case that really blocks as the
                # one case that cannot happen.
                lines.append(
                    f"verdict: REVIEW by {self.rule} — the judge decides and its answer is "
                    f"not known here. A denial refuses the call at {self.rule}; if every "
                    f"review above allows, {later_block.name} still refuses it"
                )
            else:
                lines.append(
                    f"verdict: REVIEW by {self.rule} — the judge decides; a denial refuses "
                    "the call, and its answer is not known here"
                )
        elif judge_first:
            # Nothing here can be decided: the built-in layer sends the call to a
            # judge before the rules are read, so "the call runs" would assert an
            # answer this module cannot know.
            tail = (
                "it runs and the line above is appended to the result"
                if self.action == "warn"
                else "no rule matches and nothing is added to the result"
            )
            lines.append(
                "verdict: undecided here — the built-in layer sends this call to the judge "
                f"first. If it allows, {tail}; if it denies, the call is refused"
            )
        elif self.action == "allow":
            lines.append("verdict: ALLOW — no rule matches, nothing is added to the result")
        elif self.action == "warn":
            lines.append("verdict: WARN — the call runs; the line above is appended to its result")
        else:
            lines.append(
                f"decision made before your rules: the built-in layer refuses this call "
                f"({_EFFECT_WORDS[self.builtin_effect]}), so no user rule is consulted"
            )
        lines.append(_LIMITS.format(dirs=", ".join(self.rule_dirs) or "(none)"))
        return "\n".join(lines)

    def _label(self, index: int) -> str:
        """What happens to the ``index``-th match's text — stated, not assumed.

        A ``warn`` line is discarded by ANY later ``block``: the checkpoint returns
        the refusal without extending its warnings, whether the block fires or a
        gate in front of it denies the call first. So the line is reported as
        discarded rather than promised, because the agent never sees it.
        """
        entry = self.rules[index]
        later = self.rules[index + 1 :]
        if entry.action == "block":
            if entry.gated_by:
                return f"reached only if the judge allows {entry.gated_by}; then agent sees"
            return "agent sees"
        blocking = next((other.name for other in later if other.action == "block"), "")
        if blocking:
            return f"discarded — {blocking} refuses this call, and a refusal carries no warnings"
        gating = next((other.name for other in later if other.action == "review"), "")
        if gating:
            return f"appended only if the judge allows {gating}"
        return "appended to the result"


_EFFECT_WORDS = {
    BUILTIN_PASS: "runs; your rules are consulted next",
    BUILTIN_JUDGE: (
        "goes to System 1 / fallback judge BEFORE your rules; if it is allowed, "
        "your rules are consulted next"
    ),
    BUILTIN_REFUSE_CRITICAL: "refused outright, no model call, before your rules are read",
    BUILTIN_REFUSE_CREDENTIAL: (
        "refused outright — a target comes from a secret, so no consent is possible"
    ),
    BUILTIN_REFUSE_LAPSED: (
        "refused outright, no model call — an ask names it and no operator answer approves it"
    ),
    BUILTIN_REFUSE_INCOMPLETE: "refused outright, no model call — incomplete bash review",
    BUILTIN_HOLD_CLEANUP: "refused outright, no model call — worktree cleanup not verified",
    BUILTIN_REFUSE_VANISHED: "refused outright, no model call — no deletion operand remains",
    BUILTIN_REFUSE_GIT_SECRET_LEAK: (
        "refused outright, no model call — staged or outgoing git changes "
        "contain potential credentials"
    ),
    BUILTIN_REFUSE_SECRET_TRANSFORM: (
        "refused outright, no model call — secret flows into a fail-open "
        "text transform or print sink"
    ),
}


def _one_line(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + " …"


def preview_tool_call(
    tool_name: str,
    args: Mapping[str, Any],
    ctx: CallContext | None = None,
    *,
    settings: GuardSettings | None = None,
    authorised: frozenset[str] = frozenset(),
) -> PreviewReport:
    """Resolve one call against the rules this process would load. Nothing runs.

    ``settings`` defaults to :func:`read_settings` called with ``authorised=``,
    i.e. the same ``guardrails.*`` values the next real call would read. Pass the
    keys when the caller knows them: the harness passes
    ``config.guard_override_authorised()`` into the checkpoint
    (``harness/loop.py``), and both loosening keys are honoured only for a key in
    that set — so without this argument an operator-authorised
    ``critical_override: true`` or ``enabled: false`` is invisible here and the
    preview comes out STRICTER than the running process. Never looser: the gate
    only lifts defaults, it never adds one. Pass ``settings=`` to model a folder
    or configuration this process cannot read at all; it is used as given, with no
    re-reading, and the report names the directories it actually loaded.

    ``ctx`` supplies the cwd/env/scratchpad/session the built-in layer resolves
    paths against; its conversation fields (``user_request``, ``intent``) are
    ignored, because the preview never reads the conversation.

    Returns the action the preview can establish plus, for ``block`` and ``warn``,
    the exact text ``check_tool_call`` would produce. ``review`` carries the
    judge's question and policy and no text: the refusal text would contain an
    answer the judge has not given yet. A ``review`` is not where evaluation stops
    — the checkpoint returns only when the judge DENIES, and keeps reading its
    rules when it allows — so a ``block`` after a review is reported as reachable.
    """
    context = ctx or CallContext(cwd=None, env={}, scratchpad=None)
    private = _output_redactor(context.env)
    live = settings if settings is not None else read_settings(authorised=authorised)
    rules = load_rules(*live.rules_dirs) if live.enabled else load_rules(None)

    verdict: Verdict | None = None
    effect = ""
    builtin_text = ""
    builtin_facts: tuple[str, ...] = ()
    builtin_rule = DANGEROUS_DELETE_RULE
    builtin_targets = ""
    # The same forge auth the checkpoint gives its PR-state lookups (QA Q1,
    # PR #4161): without it a preview on a gh-borrowing node read "PR state
    # unknown" where ``check_tool_call`` read the merged PR, and refusal text
    # sends agents here to re-evaluate. Set and reset exactly as there.
    from local_operator.guardrails import provenance as prov

    forge_token = prov.FORGE_AUTH.set(context.forge_auth)
    try:
        raw_command = args.get("command") if tool_name == "bash" else None
        command = raw_command if isinstance(raw_command, str) else ""
        if tool_name == "bash" and command.strip():
            verdict = classify_bash(
                command,
                cwd=context.cwd,
                env=context.env,
                scratchpad=context.scratchpad,
                session_id=context.session_id,
            )
        elif tool_name == "eval" and isinstance(code := args.get("code"), str):
            from local_operator.guardrails.removals import python_literals

            paths = python_literals(code)
            abs_paths = [path for path in paths if os.path.isabs(path)]
            has_relative = any(not os.path.isabs(path) for path in paths)
            flagged = eval_delete_ranking(abs_paths, context.session_id) if abs_paths else ()
            if has_relative:
                # Relative shutil.rmtree literal routes to System 1 triage with
                # unknown-cwd context, while still surfacing any absolute
                # CRITICAL / HIGH literal paths alongside the unverified-cwd note.
                rel_reason = (
                    "shutil.rmtree called with a relative path while the Python "
                    "worker's current directory could not be verified"
                )
                extra_targets: list[RankedTarget] = []
                extra_reasons: list[str] = []
                seen_paths: set[str] = set()
                if flagged:
                    context = replace(context, eval_delete_paths=flagged)
                    eval_v = eval_delete_verdict(flagged)
                    extra_targets.extend(eval_v.targets)
                    for rt in eval_v.targets:
                        if rt.path:
                            seen_paths.add(rt.path)
                        if rt.reason:
                            extra_reasons.append(rt.reason)
                if abs_paths:
                    abs_verdict = classify_targets(
                        [
                            Target(path=p, raw_path=p, op="delete", program="shutil.rmtree")
                            for p in abs_paths
                        ],
                        (),
                        env=context.env,
                        scratchpad=context.scratchpad,
                        session_id=context.session_id,
                    )
                    for rt in abs_verdict.flagged_targets:
                        if rt.path and rt.path in seen_paths and rt.risk is not Risk.CRITICAL:
                            continue
                        if rt.path:
                            seen_paths.add(rt.path)
                        extra_targets.append(rt)
                        if rt.reason:
                            extra_reasons.append(rt.reason)
                rel_target = RankedTarget(
                    Target(
                        path=None,
                        op="delete",
                        program="shutil.rmtree",
                        unknown_cwd=True,
                    ),
                    Risk.HIGH,
                    rel_reason,
                )
                all_targets = [*extra_targets, rel_target]
                max_risk = max((t.risk for t in all_targets), default=Risk.HIGH)
                verdict = Verdict(
                    risk=max_risk,
                    targets=all_targets,
                    reasons=list(dict.fromkeys([*extra_reasons, rel_reason])),
                )
            elif flagged:
                context = replace(context, eval_delete_paths=flagged)
                verdict = eval_delete_verdict(flagged)
        if verdict is not None:
            if tool_name in ("bash", "eval"):
                # Same ranking the checkpoint applies (unanswered asks lift LOW
                # deletes while preserving resolved non-clobbering moves at LOW).
                verdict = escalate_asked_targets(verdict, context)
                before_consent = verdict
                verdict = apply_cleanup_consent(verdict, context)
                builtin_targets = _targets_text(verdict, redact=private, command=command)
                effect = builtin_branch(verdict, critical_override=live.critical_override)
                if effect == BUILTIN_JUDGE:
                    case = build_delete_case(verdict, context)
                    review_cmd = (
                        command if tool_name == "bash" else str(args.get("code") or "shutil.rmtree")
                    )
                    builtin_facts = _build_delete_review_facts(
                        review_cmd, verdict, case, builtin_targets
                    )
                    if case.excluded:
                        builtin_facts += (f"excluded as untrusted: {case.excluded}",)
                    has_special_flag = (
                        verdict.risk is Risk.CRITICAL
                        or verdict.vanished_delete_operands
                        or any(
                            t.cleanup_hold or t.target.credential_derived for t in verdict.targets
                        )
                        or any(r is CallReview.FORWARDED_HELPER for r in verdict.reasons)
                    )
                    consent_paths = frozenset(
                        r.target.path
                        for r in verdict.targets
                        if r.cleanup_consent and r.target.path
                    )
                    if consent_paths and not cleanup_consent_fresh(
                        before_consent, verdict, context
                    ):
                        proven = ""
                        builtin_facts += (
                            "Note: prior cleanup consent is no longer fresh or safe on recheck; "
                            "requires review.",
                        )
                    else:
                        proven = (
                            ""
                            if has_special_flag
                            else (
                                case.evidence_basis(consent_paths)
                                if consent_paths
                                else case.evidence_basis()
                            )
                        )
                    if proven:
                        effect = BUILTIN_PASS
                        builtin_facts += (f"allowed without the judge: {proven}",)
                    else:
                        builtin_text = review_text(
                            DANGEROUS_DELETE_RULE,
                            "<judge reason>",
                            builtin_targets,
                            worktree=worktree_flagged(verdict),
                            hint=_sqlite_hint(verdict),
                        )
            if (
                tool_name == "bash"
                and command.strip()
                and effect not in _REFUSING
                and "git" in command.lower()
            ):
                secret_hit = check_git_secret_leak(command, cwd=context.cwd, env=context.env)
                if secret_hit is not None:
                    builtin_text, builtin_targets = secret_hit
                    effect = BUILTIN_REFUSE_GIT_SECRET_LEAK
                    builtin_rule = PRE_PUSH_SECRET_LEAK_RULE
                    builtin_facts = ()
            if tool_name == "bash" and command.strip() and effect not in _REFUSING:
                transform_hit = check_secret_transform_leak(command)
                if transform_hit is not None:
                    builtin_text, builtin_targets = transform_hit
                    effect = BUILTIN_REFUSE_SECRET_TRANSFORM
                    builtin_rule = SECRET_TRANSFORM_RULE
                    builtin_facts = ()

        elif tool_name != "bash" and not effect:
            if tool_name in FILE_DESTINATION_TOOLS:
                # The checkpoint refuses a write/edit of the guard's own evidence
                # before any rule; report that same branch and text.
                verdict = evidence_write_verdict(tool_name, args, context)
                if verdict is not None:
                    builtin_targets = _targets_text(verdict, redact=private)
                    effect = BUILTIN_REFUSE_CRITICAL
                    builtin_text = _critical_text(verdict)
            if verdict is None:
                # Same hits the checkpoint reviews next (``_policy_write_review``).
                hits = policy_hits(
                    tool_name,
                    args,
                    cwd=context.cwd,
                    rules_dirs=live.rules_dirs,
                    scratchpad=context.scratchpad,
                )
                if hits:
                    effect = BUILTIN_JUDGE
                    builtin_rule = POLICY_WRITE_RULE
                    builtin_targets = hits_text(hits)
                    builtin_facts = hit_facts(tool_name, args, hits)
                    builtin_text = review_text(POLICY_WRITE_RULE, "<judge reason>", builtin_targets)
    finally:
        prov.FORGE_AUTH.reset(forge_token)

    base: dict[str, Any] = {
        "tool": tool_name,
        "call_text": private(call_text(tool_name, args)),
        "builtin_risk": (
            "CRITICAL"
            if effect == BUILTIN_REFUSE_GIT_SECRET_LEAK
            else (
                "HIGH"
                if effect == BUILTIN_REFUSE_SECRET_TRANSFORM
                else (
                    verdict.risk.name
                    if verdict is not None
                    else ("HIGH" if builtin_targets else "")
                )
            )
        ),
        "builtin_targets": private(builtin_targets),
        "builtin_effect": effect,
        "builtin_rule": builtin_rule,
        # Stamped like the checkpoint's result so the preview stays byte-equal.
        "builtin_text": stamp_guard_version(private(builtin_text)),
        "builtin_facts": tuple(private(f) for f in builtin_facts),
        "rule_dirs": tuple(str(path) for path in live.rules_dirs) if live.enabled else (),
        "guard_version": guard_version(),
    }
    if effect in _REFUSING:
        return PreviewReport(**base, action="refuse", rule=builtin_rule)

    matched: list[RulePreview] = []
    collected: list[str] = []
    #: The ``review`` rules above the current position, in order. A rule behind
    #: one is reached only if the judge allowed every one of them.
    gate: list[str] = []
    blocked: RulePreview | None = None
    unreachable: list[str] = []
    for rule in rules.user:
        if not rule.matches(tool_name, args):
            continue
        if blocked is not None:
            # A block above refuses this call in EVERY branch — directly, or
            # after a gate in front of it denies first — so nothing below runs.
            unreachable.append(rule.name)
            continue
        gated_by = ", ".join(gate)
        if rule.action == "warn":
            text = _safe_text(rule_warn_text(rule))
            collected.append(text)
            matched.append(RulePreview(rule.name, "warn", text=text, gated_by=gated_by))
            continue
        if rule.action == "review":
            matched.append(
                RulePreview(
                    rule.name,
                    "review",
                    question=rule.question,
                    policy=rule.body,
                    gated_by=gated_by,
                )
            )
            gate.append(rule.name)
            continue
        entry = RulePreview(
            rule.name,
            "block",
            text=stamp_guard_version(_safe_text(rule_block_text(rule))),
            gated_by=gated_by,
        )
        matched.append(entry)
        blocked = entry

    first_review = next((entry for entry in matched if entry.action == "review"), None)
    if effect == BUILTIN_JUDGE:
        # The built-in System 1 / fallback-judge review is the FIRST decision
        # the call meets (before user rules). Never present a top-level ALLOW
        # or WARN while that gate still needs review — otherwise re-evaluation
        # checks (``report.action in ("allow", "warn")``) would treat a flagged
        # call as cleared.
        return PreviewReport(
            **base,
            action="review",
            rule=builtin_rule,
            warnings=() if blocked is not None else tuple(collected),
            rules=tuple(matched),
            not_evaluated=tuple(unreachable),
        )
    if blocked is not None:
        # The checkpoint returns the refusal WITHOUT extending its warnings, so on
        # a call a block refuses no ``warn`` line reaches the agent — not even one
        # that matched before the block, and not when a gate denied first.
        action = "review" if first_review is not None else "block"
        return PreviewReport(
            **base,
            action=action,
            rule=first_review.name if first_review is not None else blocked.name,
            text="" if first_review is not None else blocked.text,
            warnings=(),
            rules=tuple(matched),
            not_evaluated=tuple(unreachable),
        )
    warnings = tuple(collected)
    return PreviewReport(
        **base,
        action="review" if first_review is not None else ("warn" if warnings else "allow"),
        rule=first_review.name if first_review is not None else "",
        warnings=warnings,
        rules=tuple(matched),
    )


__all__ = [
    "BUILTIN_JUDGE",
    "BUILTIN_PASS",
    "BUILTIN_REFUSE_CREDENTIAL",
    "BUILTIN_REFUSE_CRITICAL",
    "BUILTIN_REFUSE_GIT_SECRET_LEAK",
    "BUILTIN_REFUSE_LAPSED",
    "BUILTIN_REFUSE_SECRET_TRANSFORM",
    "PreviewReport",
    "RulePreview",
    "preview_tool_call",
]
