"""The harness side of Radient Vault's agent arm.

WHAT THIS IS. A Team-plan person can let THIS machine's agent read a credential a
teammate shared with them in Radient Vault, without the agent ever seeing a
value. The person grants that access in the console (a "delegation"); the grant
binds the agent's Ed25519 public key to the person's own Team Bridge endpoint.
At resolve time the harness proves possession of the matching private key over
the exact operation, and the authority verifies it. Contract: agent-server
``docs/VAULT.md`` §4 ("The agent vault tool"), §4.1 step 4 (the agent proof),
§6.12 (route 1, ``delegations_available``) and §6.20 (delegations, the route-29
pickup).

THE MODULES, and why they are split this way:

* :mod:`.wire` — the byte encodings (commitment, agent-proof v1/v2 messages,
  key fingerprint, HPKE context digests, and binary inner frames). Pure and
  dependency-light so the authority's cross-repo vectors pin it exactly.
* :mod:`.crypto` — RFC 9180 HPKE P-256 (``DHKEM(P-256, HKDF-SHA256) /
  HKDF-SHA256 / AES-256-GCM``) and strict RFC 8032 Ed25519 verification.
* :mod:`.trust` — release-pinned root trust anchor, purpose cert chain, KRL,
  Floor GF, signed enrolment beacon, receipt verifiers, and persisted monotone
  high-water marks.
* :mod:`.keys` — the delegation seed, kept in the local encrypted store under a
  reserved namespace the agent-class verbs refuse (``LOP_VAULT_DELEGATION_*``),
  keyed by Authority ``eid`` (``vep_...``) in Gen 2; a refusal of well-behaved
  callers, not isolation from a same-uid process.
* :mod:`.client` — Gen 1 routes and Gen 2 opaque relay endpoints with the
  signed-in PERSON's bearer.
* :mod:`.enroll` — ``lop vault enroll`` (RFC 8252 loopback + PKCE S256,
  ``scope=openid`` only, HPKE-sealed ``enrol_submit``, device-signed
  ``enrol_status``).
* :mod:`.eligibility` — the cached, network-free gate, Gen 2 enrolment & local
  stop state, and cached grants bound to ``{eid, ae}``.
* :mod:`.resolve` — blind resolve (Gen 2 HPKE + sig-before-open, ``op_status``
  ambiguity checks, and explicit Gen 1 mode).
* :mod:`.share` — blind share (Gen 2 HPKE sealing ``name``/``value``/``username``/
  ``mac_key``, Authority-signed ``share_receipt`` without ``name``, and explicit
  Gen 1 mode).
* :mod:`.cli` — ``lop vault enroll|connect|status|stop|pause|disconnect``.

WHAT THIS IS NOT. The local encrypted store stays the default for every secret
the operator keeps; Vault is for a value a TEAMMATE shared. Agents cannot create
or upload Vault items. And nothing here is a hardware boundary: a process running
as the operator that is willing to run ``lop`` can read the delegation seed, which
is the encrypted store's stated boundary (``AGENTS.md``, "Credentials").
"""
