# macOS Cloud enrollment evidence (not activated)

[Verified-device amendment](https://app.notion.com/p/447f0efb9266811da47cef1b260affd8) · [Authority v1](https://github.com/radient-ml/agent-server/blob/631dcd344e3f18b509674954e6b079504c8e874a/docs/remote-compute-cloud/cloud-authority-v1.md) · [Operator anchor](./approval-authority.md#21-the-trust-anchor--decided-by-measurement-not-assumption)

`packaging/macos/lop-keyagent/CloudEnrollment.swift` is a separate in-process
producer for **initial root enrollment only**. It is not linked into the signed
helper. There is no CLI verb, dispatch, IPC listener, config switch, account
adapter, key creation, trust root, decision, grant or issuance here. In
particular, the existing generic `sign` verb can prove possession but cannot
prove installation. A root is not an app-bound answer key.

## Protected inputs

- Only a protected host integration can implement `ProtectedEnrollment`. Its
  `current()` must independently supply the authenticated interactive account
  and exact tenant, login digest (never a raw login), pinned account public key,
  canonical installed-statement digest (`trust.anchor_bytes`), current policy
  digest (SHA-256 of the same canonical effective statement as the verifier),
  selected privileges and expiry. It must fail if any fact, root eligibility,
  freshness, MFA, revocation or policy check is unavailable. No caller evidence,
  renderer, login session or installed-policy claim is such an implementation.
- Require a **previously admitted**, per-account, production App Attest key and
  exact reviewed code-directory hash for this build and architecture. An
  independent provisioner must have checked the Apple chain, nonce, environment,
  key, signing-identifier RP, expected Team ID, version, Developer ID validation
  category 6 and exact macOS SIP/full-security ACL blob. See [Apple's server
  validation guide](https://developer.apple.com/documentation/devicecheck/validating-apps-that-connect-to-your-server).
  [WWDC26 session 201](https://developer.apple.com/videos/play/wwdc2026/201/)
  adds macOS 27+ despite older `isSupported` prose; runtime support **and**
  actual eligibility of the signed build remain mandatory and unproven here.
- Signed, audited native `CloudEnrollment` disclosure resources are a required
  integration input. No missing-copy fallback. The Mac reads
  the installed root-owned statement directly, displays the random one-use
  code locally and sends only the plan to the protected account channel. That
  channel must require the matching code, exact account review and authenticated
  owner confirmation. The Mac verifies its Ed25519 proof over the reconstructed
  authority transaction before native review and a fresh main-key gesture.

## Packaging disclosure copy only

`assemble_keyagent_bundle.sh` stages `operator.cloud_enrollment` from the
first-party catalogues before the existing signing step. Every manifest locale
must be shipped and supply its own complete, literal `CloudEnrollment.strings`
table. The build checks the current audit against both English and translated
bytes. It writes no root table. The rights list is conditional: initial root
with local presence, plus only the requested one-time approval and/or session
loosening privilege. No verified answers, implicit site access or automatic
approval. The unlinked renderer isolates each nonempty ASCII value as left-to-right
text so RTL labels cannot reorder identifiers. Isolation is display-only, never
part of the catalogue, empty tenant, or signed bytes. This packages data, **not**
the enrollment producer or a trust decision.

## Offline release inventory

Inspect an immutable, locally extracted wheel artifact, **not** a running installation
that may change under inspection. Build the inspector in a private build directory:

```sh
xcrun swiftc -parse-as-library packaging/macos/lop-keyagent/CloudHostRelease.swift \
  packaging/macos/inspect_cloud_host.swift -o "$BUILD/inspect-cloud-host"
"$BUILD/inspect-cloud-host" "$ARTIFACT/local_operator/operator/macos/lop-keyagent.app"
```

The tool never launches the target. It verifies both universal slices offline
with Security.framework against the producer's Developer ID requirement, hardened
runtime and entitlement checks, then reports the two CDHashes. It checks concrete
`CloudEnrollment.strings` tables for all required keys, including both root scopes,
in every packaged localization and any root table, without language fallback.
Presence is not a translation audit or proof of locale coverage. The normal wheel
and profile checks still apply; offline validation cannot check online revocation.

Exit 1 means unsupported (invalid identity or incomplete disclosure), 2 means
usage error, and 3 means the static inventory is complete but eligibility is
**unverified**. No exit grants eligibility. A separate inspector cannot query
another app's App Attest capability. `CloudHostRelease.diagnosticSupport(reviewedHash:)`
is for an independently pinned future host **in its own process**. It rechecks
the running and on-disk identity offline and disclosure resources before reading
`isSupported` only. `nil` means unverified; even `true` is not admission. There
is no helper verb, key generation, attestation request or permission change.

## Output is not authority

After verifying the exact ECDSA possession signature, the producer requests one
Apple assertion with this `clientDataHash` (raw bytes; `H` is SHA-256):

```text
H("lop-cloud-macos-enrollment-v1" || 00 || appAttestID[32] || cdhash[20] ||
  H(installed statement) || H(canonical transaction) || H(possession DER))
```

This is a private evidence commitment, **not** an extension to the authority
confirmation schema. Deliver `UnverifiedEvidence` only to the independent
provisioner. It must independently reconstruct and match all commitments and
verify the Apple assertion, RP, current admission, increasing counter, host
isolation and presence enforcement. App Attest does not directly attest the
operator key's ACL. Never treat a returned blob as a verdict or forward it as
`installed_proof`. Do not retry a lost or cancelled ceremony. No provisioning,
trust changes, live eligibility or protected display guarantees are established
by the offline test.

`tests/unit/operator/test_cloud_host_enrollment.py` builds and exercises the
native ceremony with a historical synthetic subset of `cloud-enrollment-v1.json`.
The fixture provides a policy commitment, not its preimage. The test independently
pins that commitment, uses the actual Python installer serialization, verifies
existing owner and possession signatures and checks the Apple challenge preimage
without contacting a service, opening a keychain or raising a prompt.
