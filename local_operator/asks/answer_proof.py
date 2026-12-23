"""What a paired phone signs when it answers a queued ask, and why one did not count.

WHY THIS EXISTS. A phone answer reaches the runtime through this machine's own
relay, so nothing about the CONNECTION can say a person sent it: every same-uid
process can drive the relay. Until this module such an answer was always stamped
``remote``, which no consent reader trusts. The phone does hold one thing the
machine does not, the private half of the key its operator-signed certificate
names, so a signature over the exact question and the exact answer is evidence
the relay cannot invent. The runtime verifies it
(``RuntimeServer._phone_answer_proof``) and stamps :data:`surfaces.PHONE`.

A PROOF DECIDES THE LABEL, NEVER DELIVERY. Everything that goes wrong here is a
REASON (the constants below), not a refusal: the ask is still answered and the
answer is recorded as ``remote``, exactly as an unsigned one is. Losing somebody's
answer because their proof expired would be worse than not counting it.

ONLY A PRESENCE-BACKED OPERATOR KEY COUNTS (:func:`mode_for`). With a file-only
key the private half is a 0600 file any same-uid process can read, so the agent
could certify a fake phone of its own and sign with it. There is deliberately no
setting, flag or environment variable that relaxes this.

THE CONTRACT WITH THE PHONE is ``docs/mobile.md`` ("Signed ask answers") and the
golden vectors in ``tests/fixtures/ask_answer_proof_vectors.json``, which the
phone's own tests read. Every digest is SHA-256 over length-prefixed UTF-8 fields
(``operator.verify._lp``): one primitive, so a TypeScript mirror has one thing to
get right and no JSON canonicalisation to agree on.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Iterable, Mapping, Sequence

from local_operator.asks.surfaces import GUARD_TRUSTED_SURFACES, PHONE
from local_operator.operator.verify import _lp

#: The ``operator_challenge`` action an ask answer is signed for. Its own word, so
#: the challenge table's ``(action, request_id)`` key keeps an ask challenge and a
#: tool-approval challenge apart even if an ask id ever equalled a card id.
CHALLENGE_ACTION = "answer"

#: The ops a proof may ride on, and the word each one signs. ``ask_dismiss`` is
#: absent on purpose: a dismissal approves nothing, so there is nothing to prove.
OP_TO_ACT = {
    "ask_respond": "respond",
    "ask_revise": "revise",
    "ask_decline": "decline",
}

# -- reasons -----------------------------------------------------------------
# Wire tokens, never prose: the phone writes its own localized sentence.

#: The proof held (reply), or a proof would count here (mode block).
OK = "ok"
#: No signature came with the answer.
UNSIGNED = "unsigned"
#: The proof fields, or the answers they cover, are not a shape that can be checked.
MALFORMED = "malformed"
#: No live challenge for this ask on this connection: never asked for, or spent.
CHALLENGE_MISSING = "challenge_missing"
CHALLENGE_EXPIRED = "challenge_expired"
#: This computer has no trusted (root-owned) operator key to check a phone against.
NO_OPERATOR_KEY = "no_operator_key"
#: The operator key is a readable file, so a certificate proves nothing.
OPERATOR_KEY_FILE_ONLY = "operator_key_file_only"
#: The certificate is missing, forged, expired, revoked, or from another key.
DEVICE_REFUSED = "device_refused"
#: The runtime's store has no such ask to check the question against.
ASK_UNKNOWN = "ask_unknown"
#: A signature came, and it does not cover this question, answer and challenge.
SIGNATURE_MISMATCH = "signature_mismatch"
#: This write was proved, but an earlier or later write to the same ask was not,
#: and the record keeps the weakest (``surfaces.weakest_surface``).
OTHER_WRITE_UNPROVEN = "other_write_unproven"
#: The conversation was stopped and could not be woken to mint a challenge. A stopped
#: conversation is otherwise no obstacle: asking for the challenge wakes it.
SESSION_NOT_RUNNING = "session_not_running"
#: Another device owns the session; a proof is not forwarded over the mesh.
SESSION_ON_OTHER_DEVICE = "session_on_other_device"
#: The session's runtime predates signed answers.
RUNTIME_UNSUPPORTED = "runtime_unsupported"


# -- the canonical digests ---------------------------------------------------


def _digest(fields: Iterable[str]) -> str:
    """SHA-256 hex over the fields, each length-prefixed (so none can bleed)."""
    return hashlib.sha256(b"".join(_lp(item) for item in fields)).hexdigest()


def _text(value: Any) -> str:
    # Refused rather than coerced: ``str(5)`` and "5" would then sign alike.
    if not isinstance(value, str):
        raise ValueError("a signed ask field must be a string")
    return value


def _is_index(value: Any) -> bool:
    # ``True`` is an ``int`` in Python and not a position.
    return isinstance(value, int) and not isinstance(value, bool)


def questions_digest(questions: Sequence[Mapping[str, Any]]) -> str:
    """The digest of what the phone DISPLAYED, over the stored questions.

    WHICH FIELDS: every field a phone card can draw, on either renderer. Both draw the
    question, whether it takes several answers, whether it is a secret, each option's
    label and consequence line, the "recommended" tag, and ``persist`` (a secret's
    "saved for reuse" line). The relay's own page also draws ``command`` and tags every
    row in ``recommended_all``. All are signed whichever renderer answers, so a relay
    cannot show one thing and have another verify, and a phone signs the row it
    RECEIVED rather than the subset its own card happens to draw.

    LEFT OUT, because no phone card draws them: ``command_target``, ``human_required``,
    ``question_id`` and the ``bridge``/``site`` blocks. A card that starts drawing one
    needs a new digest version, not a quiet addition here. Signing a command does not
    make it consent to run it: the guard still reads only the question and its labels
    (``guardrails.provenance._ask_question_text``).

    ABSENT IS THE DEFAULT, because the two are one display: a missing ``description`` or
    ``command`` is ``""``, a missing flag is false, a missing or empty
    ``recommended_all`` is an empty list, and a ``recommended`` that is not an index is
    no recommendation.
    """
    fields = ["lop-ask-questions-v1", str(len(questions))]
    for question in questions:
        options = question.get("options") or []
        recommended = question.get("recommended")
        every = question.get("recommended_all") or []
        fields += [
            _text(question.get("id")),
            _text(question.get("question")),
            _text(question.get("command") or ""),
            "1" if question.get("multi") else "0",
            "1" if question.get("secret") else "0",
            "1" if question.get("persist") else "0",
            str(recommended) if _is_index(recommended) else "",
            str(len(every)),
        ]
        for row in every:
            if not _is_index(row):
                raise ValueError("a recommended row must be an index")
            fields.append(str(row))
        fields.append(str(len(options)))
        for option in options:
            fields += [_text(option.get("label")), _text(option.get("description") or "")]
    return _digest(fields)


def answers_digest(questions: Sequence[Mapping[str, Any]], answers: Any) -> str:
    """The digest of the exact answers, in the ASK's question order.

    The order is the ask's rather than a sort of the ids because Python sorts by
    code point and JavaScript by UTF-16 unit. Every question must be present, a
    skipped one as ``[]``: the same whole-map rule ``AskQueue.respond`` enforces.
    A decline passes no questions and no answers.
    """
    if not isinstance(answers, Mapping):
        raise ValueError("answers must be a map")
    ids = [_text(question.get("id")) for question in questions]
    if set(answers) != set(ids):
        raise ValueError("answers must name every question and nothing else")
    fields = ["lop-ask-answers-v1", str(len(ids))]
    for question_id in ids:
        cells = answers[question_id]
        if not isinstance(cells, list):
            raise ValueError("each answer must be a list of strings")
        fields += [question_id, str(len(cells)), *(_text(cell) for cell in cells)]
    return _digest(fields)


def images_digest(images: Any) -> str:
    """The digest of the attached images, in the order they were sent.

    Each is its question, its declared type and the SHA-256 of its DECODED bytes, so
    a relay cannot swap a picture or move one to another question.
    """
    if images is not None and not isinstance(images, list):
        raise ValueError("images must be a list")
    fields = ["lop-ask-images-v1", str(len(images or []))]
    for image in images or []:
        if not isinstance(image, Mapping):
            raise ValueError("each image must be an object")
        data = _text(image.get("data_b64"))
        if not data:
            raise ValueError("a signed image must carry its bytes")
        fields += [
            _text(image.get("question_id")),
            _text(image.get("mime_type")),
            hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest(),
        ]
    return _digest(fields)


def message_for(
    *,
    session_id: str,
    ask_id: str,
    act: str,
    questions: Sequence[Mapping[str, Any]],
    answers: Any,
    images: Any,
    challenge: str,
) -> bytes:
    """The bytes a phone signs for one answer. Raises ``ValueError`` on a bad shape.

    A decline carries no answers and no images whatever its frame says, because the
    decline op reads neither.
    """
    from local_operator.operator.verify import ask_answer_message

    declined = act == "decline"
    return ask_answer_message(
        session_id=session_id,
        ask_id=ask_id,
        act=act,
        questions_digest=questions_digest(questions),
        answers_digest=answers_digest([], {}) if declined else answers_digest(questions, answers),
        images_digest=images_digest(None if declined else images),
        challenge=challenge,
    )


# -- what the phone is told --------------------------------------------------


def blocked(reason: str) -> dict[str, Any]:
    """The mode block for a place where no proof can count."""
    return {"counts": False, "reason": reason}


def mode_for(loaded: Any) -> dict[str, Any]:
    """Whether a phone signature would count on this computer, from the live anchor.

    ``loaded`` is an ``operator.trust.AnchorLoad``. The runtime asks this BOTH to
    advertise the answer (``ask_proof`` on the session projection) and to decide a
    presented signature, so what the phone was told and what happens cannot drift.
    """
    anchor = loaded.anchor if loaded.usable else None
    if anchor is None:
        return blocked(NO_OPERATOR_KEY)
    if anchor.presence is not True:
        return blocked(OPERATOR_KEY_FILE_ONLY)
    return {"counts": True, "reason": OK}


def reply_block(*, stamped: str, recorded: str, reason: str) -> dict[str, Any]:
    """What an answer's reply tells the phone: the label on the RECORD, and why.

    ``recorded`` outranks ``stamped`` because they differ exactly when it matters: a
    signed revision of an answer first sent unsigned is stamped ``phone`` and still
    recorded ``remote``, and a phone told only the stamp would claim it counted.
    """
    label = str(recorded or stamped)
    counted = label in GUARD_TRUSTED_SURFACES
    if counted:
        reason = OK
    elif stamped == PHONE:
        reason = OTHER_WRITE_UNPROVEN
    return {"counted": counted, "surface": label, "reason": reason or UNSIGNED}
