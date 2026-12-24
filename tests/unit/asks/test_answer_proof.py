"""The bytes a paired phone signs for an ask answer, pinned as golden vectors.

The phone builds these bytes in TypeScript and the runtime in Python, and nothing at
run time would say which side drifted: every signed answer would just stop counting.
``tests/fixtures/ask_answer_proof_vectors.json`` is the shared truth, copied into the
phone app's tests. Regenerate it on a DELIBERATE contract change only (it invalidates
every phone already shipped)::

    LOP_REGEN_ASK_PROOF_VECTORS=1 pytest tests/unit/asks/test_answer_proof.py
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import answer_proof
from local_operator.asks.queue import AskQueue
from local_operator.asks.surfaces import (
    DEVICE_SIGNATURE_PROOF,
    GUARD_TRUSTED_SURFACES,
    HUB_CONSENT_SURFACES,
    PHONE,
    PROFILE_CONSENT_SURFACES,
    REMOTE,
    UNVERIFIED,
    stamp_answer_surface,
    weakest_surface,
)
from local_operator.guardrails.provenance import TRUSTED_ASK_SURFACES
from local_operator.operator import trust
from local_operator.operator.verify import verify_signature

VECTORS = Path(__file__).resolve().parents[2] / "fixtures" / "ask_answer_proof_vectors.json"

#: One pixel, so an image vector is real bytes rather than a placeholder.
_PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nsynthetic-image-bytes").decode()
_JPG = base64.b64encode(b"\xff\xd8\xffsynthetic-second-image").decode()

_ONE = {
    "id": "q1",
    "question": "Delete ~/scratch/build?",
    "options": [
        {"label": "Yes, delete it", "description": "Removes 3 folders"},
        {"label": "No, keep it"},
    ],
    "recommended": 0,
}
_MULTI = {
    "id": "q2",
    "question": "Which logs?",
    "multi": True,
    "options": [
        {"label": "app.log", "description": ""},
        {"label": "db.log", "description": None},
        {"label": "web.log", "description": "Largest"},
    ],
}
_FREE = {"id": "notes", "question": "Anything else?", "options": []}
_UNICODE = {
    "id": "q-ü",
    # Precomposed and combining accents differ, an astral emoji is a surrogate pair in
    # JavaScript, and nothing here may be normalised or trimmed by either side.
    "question": "Supprimer « café » et « cafe\u0301 » ? 🗑️\n日本語 עברית ",
    "options": [{"label": "Oui 👍🏽", "description": "Irréversible\tvraiment"}, {"label": "Non"}],
    "recommended": None,
}

#: The fields only some cards draw. Each is signed whichever card answers.
_COMMAND = {**_ONE, "command": "rm -rf ~/scratch/build && ls -la"}
_SECRET = {
    "id": "token",
    "question": "Paste the deploy token",
    "options": [],
    "secret": True,
    "persist": True,
}
_RECOMMENDED_SET = {**_MULTI, "recommended": 0, "recommended_all": [0, 1]}
#: One question with every optional field missing, and the same one with each spelled
#: out at its default. They look the same on a card, so they must sign the same.
_ABSENT = {"id": "q1", "question": "Ship it?", "options": [{"label": "Yes"}, {"label": "No"}]}
_DEFAULTS = {
    "id": "q1",
    "question": "Ship it?",
    "options": [{"label": "Yes", "description": ""}, {"label": "No", "description": None}],
    "command": "",
    "multi": False,
    "secret": False,
    "persist": False,
    "recommended": None,
    "recommended_all": [],
}

#: ``(name, act, questions, answers, images)``.
_CASES: list[tuple[str, str, list[dict[str, Any]], Any, Any]] = [
    ("single_choice_recommended", "respond", [_ONE], {"q1": ["Yes, delete it"]}, None),
    (
        "multi_question_multi_select_and_skipped",
        "respond",
        [_ONE, _MULTI, _FREE],
        {"notes": [], "q2": ["web.log", "app.log"], "q1": ["No, keep it"]},
        None,
    ),
    ("free_text", "respond", [_FREE], {"notes": ["  keep the spaces  "]}, None),
    ("unicode", "respond", [_UNICODE], {"q-ü": ["Oui 👍🏽", "écrit à la main"]}, None),
    (
        "images",
        "respond",
        [_ONE, _FREE],
        {"q1": ["Yes, delete it"], "notes": ["see both"]},
        [
            {"question_id": "notes", "mime_type": "image/png", "data_b64": _PNG},
            {"question_id": "q1", "mime_type": "image/jpeg", "data_b64": _JPG},
        ],
    ),
    ("revise", "revise", [_ONE], {"q1": ["No, keep it"]}, None),
    ("decline", "decline", [_ONE, _MULTI], None, None),
    ("command", "respond", [_COMMAND], {"q1": ["Yes, delete it"]}, None),
    ("persisted_secret", "respond", [_SECRET], {"token": ["synthetic-value"]}, None),
    ("recommended_all", "respond", [_RECOMMENDED_SET], {"q2": ["app.log", "db.log"]}, None),
    ("optional_fields_absent", "respond", [_ABSENT], {"q1": ["Yes"]}, None),
    ("optional_fields_at_default", "respond", [_DEFAULTS], {"q1": ["Yes"]}, None),
]

_SESSION, _ASK = "session-0001", "a-7f3c"
_CHALLENGE = "5a" * 32
_KEYS = ("questions_sha256", "answers_sha256", "images_sha256", "message_hex")


def _independent(case: dict[str, Any]) -> dict[str, str]:
    """The contract from ``docs/mobile.md`` written again, sharing no product code.

    Comparing the product with its own output would pass whatever it did; this is what
    the TypeScript side has to write, and it is short because the encoding is.
    """

    def lp(value: str) -> bytes:
        raw = value.encode()
        return struct.pack(">I", len(raw)) + raw

    def digest(fields: list[str]) -> str:
        return hashlib.sha256(b"".join(lp(f) for f in fields)).hexdigest()

    questions = case["questions"]
    shown = ["lop-ask-questions-v1", str(len(questions))]
    for q in questions:
        pick = q.get("recommended")
        every = q.get("recommended_all") or []
        shown += [q["id"], q["question"], q.get("command") or ""]
        shown += ["1" if q.get(flag) else "0" for flag in ("multi", "secret", "persist")]
        shown += ["" if pick is None else str(pick), str(len(every)), *map(str, every)]
        shown.append(str(len(q["options"])))
        for option in q["options"]:
            shown += [option["label"], option.get("description") or ""]
    declined = case["act"] == "decline"
    said = ["lop-ask-answers-v1", "0" if declined else str(len(questions))]
    for q in [] if declined else questions:
        said += [q["id"], str(len(case["answers"][q["id"]])), *case["answers"][q["id"]]]
    images = [] if declined else case["images"] or []
    pictures = ["lop-ask-images-v1", str(len(images))]
    for image in images:
        raw = base64.b64decode(image["data_b64"])
        pictures += [image["question_id"], image["mime_type"], hashlib.sha256(raw).hexdigest()]
    digests = [digest(shown), digest(said), digest(pictures)]
    fields = [case["session_id"], case["ask_id"], case["act"], *digests, case["challenge"]]
    message = b"lop-ask-answer-v1\x00" + b"".join(lp(f) for f in fields)
    return dict(zip(_KEYS, [*digests, message.hex()], strict=True))


def _case_inputs() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "session_id": _SESSION,
            "ask_id": _ASK,
            "act": act,
            "challenge": _CHALLENGE,
            "questions": questions,
            "answers": answers,
            "images": images,
        }
        for name, act, questions, answers, images in _CASES
    ]


def _message(case: dict[str, Any], **changed: Any) -> bytes:
    fields = {k: case[k] for k in ("session_id", "ask_id", "act", "questions", "answers")}
    fields |= {"images": case["images"], "challenge": case["challenge"], **changed}
    return answer_proof.message_for(**fields)


def _regenerate() -> None:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    # A throwaway key: only its public half is written. The signatures are here so the
    # phone can check its own VERIFY and encoding (DER, hex) against known-good ones.
    key = ec.generate_private_key(ec.SECP256R1())
    point = key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    vectors = []
    for case in _case_inputs():
        expected = _independent(case)
        signature = key.sign(bytes.fromhex(expected["message_hex"]), ec.ECDSA(hashes.SHA256()))
        vectors.append({**case, "expected": expected, "signature_der_hex": signature.hex()})
    body = {
        "about": "Bytes a paired phone signs for a queued-ask answer. Contract: docs/mobile.md.",
        "domain_utf8": "lop-ask-answer-v1\u0000",
        "public_point_hex": point.hex(),
        "vectors": vectors,
    }
    VECTORS.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if os.environ.get("LOP_REGEN_ASK_PROOF_VECTORS") == "1":  # pragma: no cover
    _regenerate()


def _golden() -> dict[str, Any]:
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def test_the_vectors_still_describe_the_cases_above() -> None:
    recorded = [
        {k: v for k, v in row.items() if k not in ("expected", "signature_der_hex")}
        for row in _golden()["vectors"]
    ]
    assert recorded == _case_inputs()


@pytest.mark.parametrize("index", range(len(_CASES)), ids=[c[0] for c in _CASES])
def test_the_runtime_builds_the_golden_bytes(index: int) -> None:
    body = _golden()
    row = body["vectors"][index]
    assert _independent(row) == row["expected"], "the contract as documented"
    declined = row["act"] == "decline"
    assert answer_proof.questions_digest(row["questions"]) == row["expected"]["questions_sha256"]
    said = ([], {}) if declined else (row["questions"], row["answers"])
    assert answer_proof.answers_digest(*said) == row["expected"]["answers_sha256"]
    assert answer_proof.images_digest(row["images"]) == row["expected"]["images_sha256"]
    message = _message(row)
    assert message.hex() == row["expected"]["message_hex"]
    assert verify_signature(
        spki=bytes.fromhex(body["public_point_hex"]),
        message=message,
        signature=bytes.fromhex(row["signature_der_hex"]),
    )


def test_every_bound_field_moves_the_message() -> None:
    """One changed character anywhere the phone displayed or answered is a new message."""
    case = _case_inputs()[4]
    base = _message(case)
    moved: dict[str, bytes] = {
        "session": _message(case, session_id="session-0002"),
        "ask": _message(case, ask_id="a-7f3d"),
        "act": _message(case, act="revise"),
        "challenge": _message(case, challenge="5b" * 32),
        "answer": _message(case, answers={**case["answers"], "q1": ["Yes, delete it."]}),
        "skipped": _message(case, answers={**case["answers"], "notes": []}),
        "image order": _message(case, images=case["images"][::-1]),
        "image gone": _message(case, images=case["images"][:1]),
    }

    def edited(change: Any) -> bytes:
        questions = copy.deepcopy(case["questions"])
        change(questions)
        return _message(case, questions=questions)

    moved |= {
        "question": edited(lambda q: q[0].update(question="Delete ~/scratch/builds?")),
        "label": edited(lambda q: q[0]["options"][1].update(label="No, keep them")),
        "description": edited(lambda q: q[0]["options"][0].update(description="Removes 4")),
        "recommended": edited(lambda q: q[0].update(recommended=1)),
        "option order": edited(lambda q: q[0]["options"].reverse()),
        "multi": edited(lambda q: q[0].update(multi=True)),
        "persist": edited(lambda q: q[1].update(persist=True)),
        "command": edited(lambda q: q[0].update(command="rm -rf ~/scratch/build")),
        "command changed": edited(lambda q: q[0].update(command="rm -rf ~/scratch/built")),
        "recommended set": edited(lambda q: q[0].update(recommended_all=[0, 1])),
        "recommended set changed": edited(lambda q: q[0].update(recommended_all=[0])),
        "secret": edited(lambda q: q[1].update(secret=True)),
    }
    for image_field, value in (("question_id", "notes"), ("mime_type", "image/png")):
        images = copy.deepcopy(case["images"])
        images[1][image_field] = value
        moved[f"image {image_field}"] = _message(case, images=images)
    assert len({base, *moved.values()}) == len(moved) + 1, sorted(moved)


def test_a_missing_optional_field_signs_as_its_default() -> None:
    """They are one display. A store that starts writing a default must not break phones."""
    assert answer_proof.questions_digest([_ABSENT]) == answer_proof.questions_digest([_DEFAULTS])
    vectors = {row["name"]: row["expected"]["questions_sha256"] for row in _golden()["vectors"]}
    assert vectors["optional_fields_absent"] == vectors["optional_fields_at_default"]


@pytest.mark.parametrize("rows", [["0"], [True], [None], [0.5]])
def test_a_recommended_row_that_is_not_an_index_is_refused(rows: Any) -> None:
    with pytest.raises(ValueError):
        answer_proof.questions_digest([{**_ONE, "recommended_all": rows}])


@pytest.mark.parametrize(
    "answers",
    [
        None,
        [],
        {},  # a question left out is not a skipped question
        {"q1": ["Yes"], "ghost": []},
        {"q1": "Yes"},
        {"q1": [1]},
    ],
)
def test_answers_that_are_not_the_whole_map_are_refused(answers: Any) -> None:
    with pytest.raises(ValueError):
        answer_proof.answers_digest([_ONE], answers)


@pytest.mark.parametrize("data", ["", "not base64!", None])
def test_an_image_without_readable_bytes_is_refused(data: Any) -> None:
    with pytest.raises(ValueError):
        answer_proof.images_digest(
            [{"question_id": "q1", "mime_type": "image/png", "data_b64": data}]
        )


# ---------------------------------------------------------------------------
# What the phone receives is what the runtime stores
# ---------------------------------------------------------------------------


def test_the_signed_fields_reach_the_phone_unaltered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requirement: digest only what the relay carries unchanged.

    A REAL queue row, through the real wire dataclass and the real frame cap, twice
    (the runtime serialises it, the relay rebuilds and re-serialises it). If any hop
    ever trims, redacts or defaults one of these fields, the phone would sign a
    different question and every signed answer would silently stop counting.
    """
    from local_operator.mobile.projection import cap_projection_frame
    from local_operator.mobile.types import PendingAskWire, SessionProjection

    class _Owner:
        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: None

        def _spawn_background(self, coro: Any) -> None:
            coro.close()

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    queue = AskQueue(_Owner(), config_dir=tmp_path, session_id="wire")
    long_question = {**_UNICODE, "id": "long", "question": "Delete ~/x? " + "détail " * 400}
    assert queue.enqueue([_ONE, _MULTI, _FREE, _UNICODE, long_question], "1h").get("ok")
    stored = queue.records()[-1]["questions"]

    rows = queue.projection()
    known = set(PendingAskWire.__dataclass_fields__)
    for _hop in range(2):
        projection = SessionProjection(session_id="wire", pid=1)
        projection.asks = [
            PendingAskWire(**{k: v for k, v in row.items() if k in known}) for row in rows
        ]
        frame, _degraded = cap_projection_frame(projection)
        rows = json.loads(json.dumps(frame))["asks"]
    received = rows[0]["questions"]
    assert [q["id"] for q in received] == [q["id"] for q in stored]
    assert answer_proof.questions_digest(received) == answer_proof.questions_digest(stored)


# ---------------------------------------------------------------------------
# Who trusts the label, and what the phone is told
# ---------------------------------------------------------------------------


def test_phone_is_trusted_by_the_guard_and_profiles_but_never_by_the_hub() -> None:
    assert PHONE in GUARD_TRUSTED_SURFACES and PHONE in PROFILE_CONSENT_SURFACES
    assert GUARD_TRUSTED_SURFACES == TRUSTED_ASK_SURFACES
    # A private Hub write still needs someone at this computer.
    assert PHONE not in HUB_CONSENT_SURFACES


def test_phone_mixed_with_the_terminal_label_fails_closed() -> None:
    """The guard trusts both and profiles only ``phone``, so neither label fits the pair
    and the unchanged lattice answers ``unverified``. Pinned as the known cost."""
    for pair in ([PHONE, "terminal"], ["terminal", PHONE]):
        assert weakest_surface(*pair) == UNVERIFIED


@pytest.mark.parametrize("other", ["tui", "desktop", "mirror"])
def test_phone_mixed_with_a_local_surface_stays_trusted(other: str) -> None:
    for pair in ([PHONE, other], [other, PHONE]):
        label = weakest_surface(*pair)
        assert label in GUARD_TRUSTED_SURFACES
        assert label not in HUB_CONSENT_SURFACES, "a phone write must cap the pair"


@pytest.mark.parametrize("weak", [REMOTE, UNVERIFIED, "unknown", ""])
def test_phone_mixed_with_an_untrusted_write_is_untrusted(weak: str) -> None:
    for pair in ([PHONE, weak], [weak, PHONE]):
        assert weakest_surface(*pair) not in GUARD_TRUSTED_SURFACES


def test_phone_alone_keeps_its_own_label() -> None:
    assert weakest_surface(PHONE) == PHONE
    assert weakest_surface(PHONE, PHONE) == PHONE


_RELAY = {"locality": "remote", "surface": None, "kind": "daemon", "proved": False}


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ({}, PHONE),
        ({"phone_signed": False}, REMOTE),
        # The verdict is honoured on the phone relay's connection shape and no other.
        ({"kind": "attach"}, REMOTE),
        ({"mirror": True}, REMOTE),
        ({"locality": "local"}, REMOTE),
    ],
)
def test_the_stamp_honours_a_phone_signature_only_on_the_relay_shape(
    changed: dict[str, Any], expected: str
) -> None:
    label = stamp_answer_surface(**{**_RELAY, "phone_signed": True, "minted": False, **changed})
    assert str(label) == expected


def test_the_proof_value_is_the_one_word_the_contract_names() -> None:
    assert DEVICE_SIGNATURE_PROOF == "device-signature"


def _loaded(presence: bool, *, root_owned: bool = True) -> trust.AnchorLoad:
    anchor = trust.OperatorAnchor(
        key_id="k", spki=b"\x04" + b"\x01" * 64, backend="x", presence=presence
    )
    return trust.AnchorLoad(
        anchor=anchor, path=Path("/synthetic"), root_owned=root_owned, reason="", exists=True
    )


def test_the_mode_block_says_whether_a_signature_would_count_and_why() -> None:
    assert answer_proof.mode_for(_loaded(True)) == {"counts": True, "reason": "ok"}
    file_only = {"counts": False, "reason": "operator_key_file_only"}
    assert answer_proof.mode_for(_loaded(False)) == file_only
    no_key = {"counts": False, "reason": "no_operator_key"}
    assert answer_proof.mode_for(_loaded(True, root_owned=False)) == no_key
    missing = trust.AnchorLoad(
        anchor=None, path=Path("/synthetic"), root_owned=False, reason="", exists=False
    )
    assert answer_proof.mode_for(missing) == no_key


@pytest.mark.parametrize(
    ("stamped", "recorded", "reason", "expected"),
    [
        ("phone", "phone", "ok", (True, "phone", "ok")),
        ("phone", "", "ok", (True, "phone", "ok")),  # a decline records no answer label
        ("remote", "remote", "unsigned", (False, "remote", "unsigned")),
        # A signed revision of an answer first sent plain: proved, and still too late.
        ("phone", "remote", "ok", (False, "remote", "other_write_unproven")),
    ],
)
def test_the_reply_reports_the_recorded_label(
    stamped: str, recorded: str, reason: str, expected: tuple[bool, str, str]
) -> None:
    block = answer_proof.reply_block(stamped=stamped, recorded=recorded, reason=reason)
    assert (block["counted"], block["surface"], block["reason"]) == expected
