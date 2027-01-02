"""Who answered a queued ask: the surface label the RUNTIME stamps on the answer.

WHY THIS EXISTS. An answered ask records ``answered_by.surface``, and two
readers treat some of those labels as the operator's own word: the guardrail's
dangerous-delete checkpoint (``guardrails.provenance.TRUSTED_ASK_SURFACES`` —
an approved ask that names the path settles the delete before any judge) and
the profile-trust classifier (``session.session._profile_input_class``). Until
this module the label came from the answering FRAME's ``by`` field, and the
control socket authenticates only with the record's ``control_key`` — a 0600
file any same-uid process can read, including a model-authored ``bash`` call.
So the agent could queue "Delete ~/X?", dial its own runtime and answer
``by="desktop"``; a mesh peer holding only ``prompt`` could do the same through
``net_forward``; and the legacy ``ask_answer`` mirror stamped ``"mirror"`` for
ANY caller. Each of those turned a forged answer into delete consent with zero
judge calls.

THE RULE. A trusted label is written only when the connection PROVED operator
authority on that very frame, the same proof ``approval_answer`` needs: the
per-connection request proof of the in-memory operator capability
(``harness.approval.request_proof_ok``), which a process that merely read the
record cannot produce. A proved answer gets the CONNECTION's surface (also
server-decided at auth time, ``desktop`` or ``terminal``) — or ``mirror`` on the
legacy card op — and an unproven one gets :data:`REMOTE` (a relayed/peer or
phone-daemon hop) or :data:`UNVERIFIED` (a local dial without the proof). Both
still SETTLE the ask, so the agent gets its answer; neither is consent.

ONE ANSWER, MANY WRITES (agent review round 1, R1-1/R1-2). The label that
counts is not one frame's: an ask's effective answers can be shaped by several
writes — the first ``answered`` row and every ``revised`` row after it, or the
legacy mirror's one-question-at-a-time taps that settle as one row. Each write
is stamped on its own, and the record carries the WEAKEST of them
(:func:`weakest_surface`): a proved "No, keep it" revised to "Yes" by an
unproven dial, or an unproven tap on question 1 completed by a proved tap on
question 2, must read as the unproven write it contains, never as the proved
one around it. Consent is trusted only when EVERY contributing write was.

F2 (2026-11-16) ADDS TWO RULES. (1) A signature-verified desktop: the signed
app's main process attests the exact answer content over a per-runtime AF_UNIX
socket (``asks/app_attest``), and a frame carrying that content is stamped
``desktop`` whoever started the runtime. (2) Minted-here: a capability proof
vouches only for asks THIS runtime process minted (:data:`_MINTED_HERE`), so
a cold-starter cannot answer asks inherited from an earlier runtime.

A PAIRED PHONE'S SIGNATURE is the third proof (``asks/answer_proof``). The phone
answers through this machine's own relay, a non-local hop that proves nothing, so
its answer earns :data:`PHONE` only when it is signed over the exact question, the
exact answer and a single-use challenge by the key an operator-signed certificate
names, AND this computer's operator key needs a person present to sign. On a
file-only operator key any same-uid process could certify a phone of its own, so
there the signature is ignored and the answer stays ``remote``. The certificate is
signed once, at pairing, which is why this costs no prompt per answer. ``PHONE`` is
its own word rather than ``desktop`` because the readers differ on it: private Hub
writes still require someone at this computer.

WHO PRESENTS THE CAPABILITY PROOF. ``AttachClient`` attaches it to an ask frame only when
the CALLER opts in (``operator_ask=True``): the desktop facade, the attached
pane and the TUI dock do; the phone daemon never does, although it can hold a
capability for a runtime it engaged, because what it relays is the portal's
(remote) answer. A relayed (non-local) or non-``attach`` connection is never
trusted on a capability or an attestation, whatever it carries; the phone
signature above is the one exception, and only on the phone relay's own
connection. An answer relayed over the mesh stays ``remote`` even if a valid phone
signature is attached to it.

CONSTRAINTS.

* stdlib-only and import-light: the runtime dispatch, both serving handles and
  the session's profile classifier import it.
* The OPERATOR key's own signature is not accepted for asks: it costs an OS prompt
  per action, and asking for one on every ask answer would be a UX change on every
  surface. A surface with none of the proofs above (a pane attached to a runtime it
  did not start, an unpaired phone) therefore records a non-consent label; its
  answer still reaches the agent, and a dangerous delete it was meant to authorise
  goes to the judge (or the card) like any other.
* Direct writes to ``asks.jsonl`` by a same-uid script are a separate,
  store-integrity problem this label cannot fix.
"""

from __future__ import annotations

from typing import Any, Callable

#: An unproven answer that arrived over a relayed hop (mesh peer, phone daemon).
REMOTE = "remote"
#: An unproven answer from a local dial: someone who could read the record key.
UNVERIFIED = "unverified"
#: The legacy per-question card op (``ask_answer`` on ``"<ask_id>.<qidx>"``).
MIRROR = "mirror"
#: An answer carrying a verified signature from a paired phone (``asks/answer_proof``).
PHONE = "phone"
#: An agent-recorded chat answer (``ask_withdraw answered_in_chat``) that no
#: verified local operator chat message backs. Outside every trusted set: a
#: model putting words on the record is never the operator's own consent.
CHAT = "chat"

#: The surfaces a VERIFIED local chat message may lend to a chat answer
#: (:func:`chat_answer_surface`). Exactly the two labels the runtime's own
#: verdicts can produce for a proved local attach prompt: ``desktop`` (a
#: desktop-classified attach, and the label the signed-app attestation gives)
#: and ``tui`` (every other attach — the attached pane/TUI dock). ``terminal``
#: is never produced on this path (no in-process terminal prompt is attested
#: or capability-proved here), and ``mobile``/``remote``/``unknown`` are
#: excluded (a phone, a relayed hop, or a connection that proved nothing).
VERIFIED_CHAT_SURFACES = frozenset({"desktop", "tui"})

#: Labels the profile-trust classifier counts as a person's consent. ``tui`` and
#: ``desktop`` are sound ONLY because :func:`stamp_answer_surface` is the sole
#: writer of a wire answer's label (and the in-process TUI writes ``tui``/
#: ``terminal`` without crossing the socket). ``chat`` is unchanged pre-existing
#: behaviour (the agent's ``ask_withdraw answered_in_chat``) and out of scope here.
PROFILE_CONSENT_SURFACES = frozenset({"tui", "desktop", "chat", PHONE})

#: Private Hub writes require a local human, including the in-process terminal
#: callback. Neither the agent's chat settlement nor a per-question mirror
#: carries that authority, and neither does a phone: a verified phone answer proves
#: the operator, not that they are at this computer. Keep this independent of the
#: legacy readers.
HUB_CONSENT_SURFACES = frozenset({"terminal", "tui", "desktop"})


#: Labels the dangerous-delete checkpoint trusts. A MIRROR of
#: ``guardrails.provenance.TRUSTED_ASK_SURFACES`` (that module is too heavy to
#: import from here); ``test_ask_answer_surface_stamp`` pins the two equal, so a
#: drift fails a test rather than weakening :func:`weakest_surface`.
GUARD_TRUSTED_SURFACES = frozenset({"terminal", "tui", "desktop", "mirror", PHONE})


def chat_answer_surface(*, verified_surface: str, minted: bool, quoted: bool) -> str:
    """The ``answered_by.surface`` for an agent-recorded chat answer.

    WHY. An operator who types the answer in the desktop conversation while a
    card is open is answering from the same local, proved operator connection
    the card itself answers through — but ``ask_withdraw(answered_in_chat)``
    records the model's retelling of that message, which until now was stamped
    :data:`CHAT` for every caller (incident a-6159: the operator's own chat
    answer settled the ask, the runtime reported an unproven surface, and the
    agent re-asked on a signed card). The chat message IS the operator's word
    only when every fact below holds; :data:`CHAT` (unproven, never consent)
    otherwise:

    * ``verified_surface`` is the surface of the connection whose prompt frame
      PROVED the runtime's operator capability (a LOCAL ``attach`` dial the
      server classified as ``desktop`` or ``tui`` — never the frame's own
      ``by``, and never a relayed, phone or unproved dial), or ``desktop``
      from a single-use signed-app attestation of this exact message;
    * ``minted`` is the Part C rule (:func:`minted_here`): this runtime process
      minted the ask, so whoever started the runtime cannot answer an inherited
      question with its capability;
    * ``quoted`` is the verbatim contract: the words recorded are the
      operator's own message text, not the model's paraphrase or invention.

    Fail-closed by construction: the result is one of the surfaces this module
    already trusts as an operator word, or :data:`CHAT`, which no reader trusts.
    An agent-recorded chat answer over any unproved, remote or phone message
    stays :data:`CHAT`.
    """
    if quoted and minted and verified_surface in VERIFIED_CHAT_SURFACES:
        return verified_surface
    return CHAT


def weakest_surface(*surfaces: str) -> str:
    """The least-trusted label among the writes that shaped one answer.

    WHY A LATTICE, NOT A RANK. The guard, profile and private Hub consent
    readers trust DIFFERENT sets, so the result must be trusted by a reader
    only when EVERY input is trusted by that reader. An input that already has
    exactly that membership is returned as-is (an untrusted input is always one,
    so ``remote``/``unverified`` survive verbatim); when no single input does
    (``chat`` + ``terminal``), the answer is :data:`UNVERIFIED`, which no reader
    trusts. Fail-closed by construction:
    no combination can produce a label more trusted than any of its parts.
    An empty call (nothing recorded who wrote) reads :data:`UNVERIFIED` too.
    """
    labels = [str(s or "") for s in surfaces]
    if not labels:
        return UNVERIFIED
    readers = (GUARD_TRUSTED_SURFACES, PROFILE_CONSENT_SURFACES, HUB_CONSENT_SURFACES)
    wanted = tuple(all(label in reader for label in labels) for reader in readers)
    for label in labels:
        if tuple(label in reader for reader in readers) == wanted:
            return label
    return UNVERIFIED


#: ``(session_id, ask_id)`` pairs THIS PROCESS minted (F2 Part C, decision D1).
#:
#: WHY. Whoever starts a runtime holds its operator capability, and that has
#: included a peer, the wake supervisor and a model's ``bash`` engaging an idle
#: session: before this set, such a cold-starter could answer every ask that was
#: already pending (Aida's 24 h asks among them) and have it stamped as the
#: operator's. A capability proof now earns a trusted label only for an ask this
#: runtime process created, so the starter speaks for the questions it watched
#: being asked and for nothing older. Asks INHERITED from an earlier runtime need
#: a signature-verified surface (``asks/app_attest``), whoever started this one.
#:
#: In memory ONLY, never persisted: a store edit or a restart must not be able to
#: extend it. Keyed by session because ask ids are only session-unique
#: (``store.new_ask_id``). Filled by ``AskQueue.enqueue``; bounded by the asks one
#: runtime ever mints. Not closed (stated in the design note): a cold-starter
#: that prompts the session into a NEW ask can answer that one with its cap.
_MINTED_HERE: set[tuple[str, str]] = set()


def note_minted(session_id: str, ask_id: str) -> None:
    """Record that this process minted ``ask_id`` (``AskQueue.enqueue`` only)."""
    _MINTED_HERE.add((str(session_id), str(ask_id)))


def forget_minted(session_id: str, ask_id: str) -> None:
    """Withdraw a minted-here note when the queued row was a verified zero-write.

    ``AskQueue.enqueue`` notes the ask BEFORE appending because the queued row
    is readable the instant it is written and an answer can race in before the
    enqueue call resumes. A refusal that wrote nothing means no such ask exists,
    so the note must not outlive it (an ask this process never enqueued must
    never be trusted as its own).
    """
    _MINTED_HERE.discard((str(session_id), str(ask_id)))


def minted_here(session_id: str, ask_id: str) -> bool:
    """Whether this runtime process minted the ask (see :data:`_MINTED_HERE`)."""
    return (str(session_id), str(ask_id)) in _MINTED_HERE


class StampedReceipt(str):
    """An ask-answer receipt that also names the label the runtime stamped.

    A ``str`` subclass so every caller that treats the receipt as its sentence
    keeps working unchanged; ``surface`` is ``None`` when the runtime predates
    the reply field. The desktop's ``consent_bearing`` (PR #4127) must come from
    this - what the runtime actually recorded - not from whether the backend
    holds a capability: after F2 and the minted-here rule the two disagree in
    both directions (an attested answer is consent with no cap; a cap answer to
    an inherited ask is not).
    """

    surface: str | None
    #: ``answer_proof.reply_block`` for an answer that came through the phone relay,
    #: ``None`` for every other caller (whose ack is therefore unchanged).
    answer_proof: dict[str, Any] | None

    def __new__(
        cls,
        detail: str,
        surface: str | None = None,
        answer_proof: dict[str, Any] | None = None,
    ) -> "StampedReceipt":
        obj = super().__new__(cls, detail)
        obj.surface = surface
        obj.answer_proof = answer_proof
        return obj


def consent_bearing(surface: str | None) -> bool | None:
    """Whether a stamped label is delete consent; ``None`` when it is unknown."""
    if surface is None:
        return None
    return surface in GUARD_TRUSTED_SURFACES


#: The ``by.proof`` audit value written beside a signature-attested answer.
APP_SIGNATURE_PROOF = "app-signature"
#: The ``by.proof`` value beside an answer signed by a paired phone's certified key.
DEVICE_SIGNATURE_PROOF = "device-signature"


class ProvenSurface(str):
    """A stamped surface label that also names HOW it was proved (``proof``).

    WHY A ``str`` SUBCLASS. The label travels from the dispatch arm through the
    serving handle and the session to ``AskQueue`` as a plain ``by: str`` (and
    ``by or "remote"`` keeps the object), so carrying the proof on the label
    persists it beside the stamp (agent review round 1, R1-m3) without
    widening four signatures. Everything that compares or prints the label
    still sees the bare string; :func:`by_record` is the one reader of
    ``proof``. Guard's consent check reads ``answered_by.surface`` only;
    ``proof`` is diagnostic and never consent by itself.
    """

    proof: str

    def __new__(cls, label: str, proof: str) -> "ProvenSurface":
        made = super().__new__(cls, label)
        made.proof = proof
        return made


def by_record(by: str) -> dict[str, str]:
    """The ``by`` map an ask event records for a stamped label.

    ``{"surface": by}`` as before, plus ``"proof"`` when the label carries one
    (:class:`ProvenSurface`). ``str(by)`` drops the subclass so the event row
    serialises as the plain label it always was.
    """
    record = {"surface": str(by)}
    proof = getattr(by, "proof", None)
    if isinstance(proof, str) and proof:
        record["proof"] = proof
    return record


def is_desktop_answer(by: object) -> bool:
    """Recognize only the local ``by_record`` shape for desktop presentation.

    A signed answer can carry the app proof, and a verified chat quote can
    name its message. Other origin envelopes are not local evidence, even
    beside a desktop label. Neither optional field establishes authority.
    """
    return (
        isinstance(by, dict)
        and by.get("surface") == "desktop"
        and by.keys() <= {"surface", "proof", "message_id"}
        and ("proof" not in by or by["proof"] == APP_SIGNATURE_PROOF)
        and ("message_id" not in by or isinstance(by["message_id"], str))
    )


def stamp_answer_surface(
    *,
    proved: bool,
    surface: str,
    locality: str,
    kind: str,
    mirror: bool = False,
    minted: bool = True,
    attested: Callable[[], bool] | None = None,
    phone_signed: bool = False,
) -> str:
    """The ``answered_by.surface`` the runtime records for one wire answer.

    ``proved`` is whether THIS frame carried a valid capability proof for THIS
    connection; ``surface``/``locality``/``kind`` are the connection's
    server-side facts. The frame's own ``by`` is never an input: that is the
    forgery this function closes.

    ``attested`` (F2) consumes a matching signature-verified attestation and
    says whether one existed. It is a CALLABLE, invoked only after the locality
    and kind checks, so a relayed or non-attach frame can neither use nor BURN
    the operator's attestation (design row N15). ``minted`` is the Part C rule:
    a capability proof counts only for an ask this process minted; the
    attestation is exempt (a verified surface answers any ask).

    ``phone_signed`` is the runtime's verdict that THIS frame came over the phone
    relay's own connection with a valid device signature over this very answer
    (``RuntimeServer._phone_answer_proof``). It is weighed before the locality rule
    because the phone relay is always a non-local hop, and it is the only thing that
    is: the connection shape is re-checked here so a caller's mistake cannot turn it
    into trust for another kind of relayed frame. Like the attestation it is exempt
    from minted-here, since it proves who answered rather than who started the
    runtime. The legacy mirror op is never signed.
    """
    if phone_signed and not mirror and kind == "daemon" and locality == "remote":
        return PHONE
    if locality != "local":
        # A RELAYED frame (mesh ``net_forward``/``stream_send``) is another
        # device's answer whatever it carries: the relaying runtime may itself
        # hold a capability, so a proof on this hop proves nothing about the
        # person at the far end.
        return REMOTE
    if kind not in ("attach", ""):
        # Not an ``AttachClient`` dial (the phone daemon's registrar, a CLI
        # carrier): every local operator surface answers through one, so any
        # other kind speaks for something else. ``""`` is no connection at all
        # (a direct ``_dispatch``), which proves nothing and reads unverified.
        return REMOTE
    if kind == "attach" and attested is not None and attested():
        return "desktop"
    if proved and not minted:
        # An INHERITED ask answered with a cap proof: the cap proves who started
        # this runtime, not who is at the keyboard (Part C). Same label as any
        # unproven dial, so the guard's mirror sets stay untouched.
        return UNVERIFIED
    if proved:
        if mirror:
            return MIRROR
        return surface if surface in ("desktop", "terminal") else "terminal"
    return UNVERIFIED
