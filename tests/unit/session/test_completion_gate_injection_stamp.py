"""The completion-gate injections carry the structural family stamp.

Before this, a gate row was just ``harness_injected: True`` — the same stamp as
an owed-reply continuation or a session_state delivery — so a surface telling
"the host re-verified after the answer" from "the harness nudged the model"
had only the prompt text to go on. Every gate-family continuation now stamps
``harness_injection_kind: completion_gate`` beside it.

Two pins:

* the RUNTIME shape — the helper builds a payload that persists verbatim
  through ``encode_message_payload`` and that ``harness.rows`` recognises, and
  a Message carrying it is answered True;
* the SOURCE shape — session.py's gate-family call sites all use the helper
  (an AST read, because those continuations need a live Session with dozens of
  turn flags; a source gate is what keeps a new step from forgetting the stamp).
"""

from __future__ import annotations

import ast
from pathlib import Path

from local_operator.compaction.cutpoint import (
    COMPLETION_GATE_INJECTION_KIND,
    INJECTION_KIND_KEY,
    RENDERED_INJECTION_KEY,
    injection_payload,
)
from local_operator.harness.rows import is_completion_gate_injection
from local_operator.harness.types import Message
from local_operator.session.transcript import encode_message_payload

SESSION_SOURCE = (
    Path(__file__).resolve().parents[3] / "local_operator" / "session" / "session.py"
)


def test_the_helper_builds_the_stamped_payload() -> None:
    payload = injection_payload(COMPLETION_GATE_INJECTION_KIND)
    assert payload == {
        RENDERED_INJECTION_KEY: True,
        INJECTION_KIND_KEY: COMPLETION_GATE_INJECTION_KIND,
    }
    assert RENDERED_INJECTION_KEY in injection_payload(), "a kindless payload keeps the stamp"


def test_a_gate_message_survives_the_transcript_encoding_and_reads_as_a_gate() -> None:
    message = Message.user(
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
        provider_payload=injection_payload(COMPLETION_GATE_INJECTION_KIND),
    )
    encoded = encode_message_payload(message)

    assert encoded["provider_payload"] == {
        RENDERED_INJECTION_KEY: True,
        INJECTION_KIND_KEY: COMPLETION_GATE_INJECTION_KIND,
    }
    # The raw persisted row answers through the shared recogniser, no rebuild.
    assert is_completion_gate_injection(encoded) is True
    assert is_completion_gate_injection(message) is True


def _payload_sites() -> list[tuple[str, int, str]]:
    """(enclosing function, line, shape) for every Message inject site in session.py."""
    tree = ast.parse(SESSION_SOURCE.read_text(encoding="utf-8"))
    found: list[tuple[str, int, str]] = []
    stack: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        visit_FunctionDef = visit_AsyncFunctionDef  # type: ignore[assignment]

        def visit_Call(self, node: ast.Call) -> None:
            name = ast.unparse(node.func)
            if name not in ("Message.user", "Message"):
                self.generic_visit(node)
                return
            keywords = {kw.arg: kw.value for kw in node.keywords}
            payload = keywords.get("provider_payload")
            if payload is None:
                self.generic_visit(node)
                return
            if (
                isinstance(payload, ast.Call)
                and ast.unparse(payload.func) == "injection_payload"
                and ast.unparse(payload) == "injection_payload(COMPLETION_GATE_INJECTION_KIND)"
            ):
                shape = "stamped"
            elif isinstance(payload, ast.Dict) and "RENDERED_INJECTION_KEY" in ast.unparse(
                payload
            ):
                shape = "bare"
            else:
                shape = ast.unparse(payload)[:40]
            found.append((stack[-1] if stack else "?", node.lineno, shape))
            self.generic_visit(node)

    Visitor().visit(tree)
    return found


def test_every_gate_family_continuation_stamps_the_completion_gate_kind() -> None:
    sites = _payload_sites()
    stamped = {name for name, _line, shape in sites if shape == "stamped"}
    assert len([s for s in sites if s[2] == "stamped"]) >= 15, sites
    assert stamped == {
        "_artifact_integrity_continuation",
        "_visual_inspection_continuation",
        "_handle_active_post_mutation_verify_yield",
        "_post_mutation_verify_continuation",
        "_handle_active_contract_verify_yield",
        "_contract_verification_continuation",
        "_handle_active_warm_evidence_verify_yield",
        "_warm_evidence_verify_continuation",
        "_pre_cv_abandoned_tx_continuation",
        "_skipped_verification_continuation",
        "_self_confession_continuation",
        "_handle_active_warm_verify_yield",
        "_warm_adversarial_verify_continuation",
        "_completion_verification_continuation",
    }, sorted(stamped)


def test_only_the_quiet_request_receipt_keeps_a_bare_injection_stamp() -> None:
    """Non-gate producers stay plain ``harness_injected`` — they are not segments."""
    bare = {name for name, _line, shape in _payload_sites() if shape == "bare"}
    assert bare == {"_settle_quiet_request"}, bare
