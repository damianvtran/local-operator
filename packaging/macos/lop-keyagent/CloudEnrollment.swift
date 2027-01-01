// Initial root only. NOT linked into se-keyagent.c: its stdin, --reason and
// arbitrary-message sign verb are outside this trust boundary. No IPC, runtime
// switch, key creation, trust default or installed-proof issuer lives here.
import AppKit
import CryptoKit
import DeviceCheck
import LocalAuthentication
import Security

private let maxBytes = 64 << 10
private let maxInteger: Int64 = (1 << 53) - 1
private let lifetime: Int64 = 30_000
private let appID = "SHA2U6KT7V.com.local-operator.lopkeyagent"
private enum Refusal: Error { case unavailable }
private func require(_ condition: Bool) throws {
    guard condition else { throw Refusal.unavailable }
}

extension Data {
    fileprivate var digest: Data { Data(SHA256.hash(data: self)) }
    fileprivate var hex: String { map { String(format: "%02x", $0) }.joined() }
    fileprivate var url64: String {
        base64EncodedString().replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
    }
}

// Only fixed ASCII keys, checked identifiers, digests and safe integers enter
// the object. Compare the *wire bytes*, never a parser's last-wins dictionary.
private func canonical(_ object: [String: Any]) throws -> Data {
    try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
}

// Implemented only inside the independently protected account/provisioning
// boundary. No adapter from a login, caller document or local settings. current()
// must re-read the effective policy (same digest as CloudPolicy.commitments),
// approved install, interactive account and current Mac admission or throw.
@MainActor protocol ProtectedEnrollment {
    func current() throws -> CloudEnrollment.Binding
    func confirm(plan: Data) async throws -> CloudEnrollment.Confirmation
}

// In-process OS boundary. The only concrete device here is private; an injected
// test device cannot obtain a signing/attestation handle to the real one.
@MainActor protocol EnrollmentDevice {
    func validate(_ binding: CloudEnrollment.Binding) throws
    func installed() throws -> Data
    func randomCode() throws -> Data
    func display(code: String) throws
    func confirm(_ review: CloudEnrollment.Review) throws
    func possession(_ review: CloudEnrollment.Review) throws -> Data
    func assertion(_ request: CloudEnrollment.AssertionRequest) async throws -> Data
    var now: Int64 { get }
    var elapsed: UInt64 { get }
}

@MainActor final class CloudEnrollment {
    struct Binding: Equatable {
        let account, tenant: String
        let loginDigest, ownerPublicKey, anchorDigest, policyDigest: Data
        let scopes: [String]
        let notAfter: Int64
        // Pre-admitted production App Attest key for this exact signed build,
        // account and installation. Not an operator key or a caller key ID.
        let appAttestID, codeDirectoryHash: Data
    }

    struct Confirmation {
        let transaction, challenge, ownerProof: Data
        let issued: Int64
    }

    struct Review {
        let binding: Binding
        let point, transaction: Data
        let expires: Int64
        var fingerprint: String { point.digest.hex }
        var fields: [(String, String)] {
            [
                ("account_id", binding.account), ("tenant_id", binding.tenant), ("fingerprint", fingerprint),
                ("not_after_ms", String(binding.notAfter)), ("policy_digest", binding.policyDigest.hex),
                ("expires_at_ms", String(expires)), ("transaction_sha256", transaction.digest.hex),
            ]
        }
        var rights: [String] { ["root.presence"] + binding.scopes }
        var message: Data { Data("lop-cloud-enroll-possession-v1\0".utf8) + transaction }
    }

    struct AssertionRequest {
        let keyID, clientDataHash: Data
    }

    // For the independent provisioner ONLY. Neither possession nor the opaque
    // Apple response is installed_proof. The recipient must verify the assertion,
    // challenge, app/key admission and increasing counter before any reliance.
    struct UnverifiedEvidence {
        let transaction, anchorDigest, possession, assertion: Data
    }

    private let origin: ProtectedEnrollment
    private let device: EnrollmentDevice
    private var spent = false

    convenience init(origin: ProtectedEnrollment) {
        self.init(origin: origin, device: MacEnrollmentDevice())
    }

    init(origin: ProtectedEnrollment, device: EnrollmentDevice) {
        self.origin = origin
        self.device = device
    }

    func collect() async throws -> UnverifiedEvidence {
        // Burn even on cancellation or a lost reply, before yielding to UI/RPC.
        try require(!spent)
        spent = true
        do { return try await perform() } catch { throw Refusal.unavailable }
    }

    private func perform() async throws -> UnverifiedEvidence {
        let b = try origin.current()
        let identifier = CharacterSet(
            charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
        for id in [b.account, b.tenant] {
            try require(id.utf8.count <= 128 && id.unicodeScalars.allSatisfy(identifier.contains))
        }
        try require(!b.account.isEmpty && b.codeDirectoryHash.count == 20)
        try require(
            [b.loginDigest, b.ownerPublicKey, b.anchorDigest, b.policyDigest, b.appAttestID]
                .allSatisfy { $0.count == 32 })
        try require(
            !b.scopes.isEmpty && b.scopes == ["approve_once", "loosen_session"].filter(b.scopes.contains))
        let owner = try Curve25519.Signing.PublicKey(rawRepresentation: b.ownerPublicKey)
        try device.validate(b)
        let point = try Installed.point(device.installed(), expected: b.anchorDigest)
        let keyID = String(point.digest.hex.prefix(32))
        let start = device.now
        try require(
            start > 0 && b.notAfter <= maxInteger && b.notAfter > start && b.notAfter - start <= 90 * 86_400_000
        )
        let code = try device.randomCode()
        try require(code.count == 16)
        let plan: [String: Any] = [
            "account_id": b.account, "action": "enroll", "code_hash": code.digest.hex,
            "key_id": keyID, "policy_digest": b.policyDigest.hex, "tenant_id": b.tenant,
            "signer": [
                "assurance": "presence", "key_id": keyID, "not_after_ms": b.notAfter,
                "role": "root", "scopes": b.scopes, "spki": point.url64,
            ] as [String: Any],
        ]
        // The code goes to the human, never the channel, return value or logs.
        try device.display(code: code.hex)
        // Displaying the one-use code may take arbitrarily long. Don't even
        // send a begin plan on stale local or account state.
        func revalidate() throws {
            try require(try origin.current() == b)
            try device.validate(b)
            try require(try Installed.point(device.installed(), expected: b.anchorDigest) == point)
        }
        try revalidate()
        let began = device.elapsed
        let beginTime = device.now
        try require(start <= beginTime && beginTime < b.notAfter)
        let reply = try await origin.confirm(plan: canonical(plan))
        try require(reply.challenge.count == 32 && reply.issued > 0 && reply.issued <= maxInteger - lifetime)
        let expiry = reply.issued + lifetime
        let tx = try canonical([
            "aud": "lop-cloud-requests-v1", "challenge": reply.challenge.hex,
            "expires_at_ms": expiry, "issued_at_ms": reply.issued, "login_digest": b.loginDigest.hex,
            "plan": plan, "previous_root": "", "revision": 0,
        ])
        try require(reply.transaction == tx && reply.ownerProof.count == 64)
        try require(
            owner.isValidSignature(reply.ownerProof, for: Data("lop-cloud-owner-confirm-v1\0".utf8) + tx))
        var lastTime = beginTime
        func fence() throws {
            try revalidate()
            let now = device.now
            let elapsed = device.elapsed
            try require(elapsed >= began && elapsed - began < UInt64(lifetime) * 1_000_000)
            try require(now >= lastTime && reply.issued <= now && now < expiry && now < b.notAfter)
            lastTime = now
        }
        let review = Review(binding: b, point: point, transaction: tx, expires: expiry)
        try fence()
        try device.confirm(review)
        try fence()
        let signature = try device.possession(review)
        let key = try P256.Signing.PublicKey(x963Representation: point)
        let der = try P256.Signing.ECDSASignature(derRepresentation: signature)
        try require(der.derRepresentation == signature && key.isValidSignature(der, for: review.message))
        try fence()
        // Fixed-width commitments bind the exact approved statement, proof and
        // production app key to the authority's nonce, not a caller-chosen hash.
        let clientData =
            Data("lop-cloud-macos-enrollment-v1\0".utf8) + b.appAttestID
            + b.codeDirectoryHash + b.anchorDigest + tx.digest + signature.digest
        let assertion = try await device.assertion(
            AssertionRequest(keyID: b.appAttestID, clientDataHash: clientData.digest))
        try require(!assertion.isEmpty && assertion.count <= maxBytes)
        try fence()
        return UnverifiedEvidence(
            transaction: tx, anchorDigest: b.anchorDigest, possession: signature, assertion: assertion)
    }
}

// Digest is over the whole canonical installer statement (trust.anchor_bytes),
// including its device policy, not just the public point. This ceremony does not
// enroll any listed device or inherit a local grant.
private struct Installed: Decodable {
    let v, createdAt: Int64
    let alg, backend, keyID, spki, label: String
    let presence: Bool
    let admission: String?

    enum CodingKeys: String, CodingKey {
        case v, alg, backend, spki, label, presence, admission
        case createdAt = "created_at"
        case keyID = "key_id"
    }

    static func point(_ bytes: Data, expected: Data) throws -> Data {
        try require(bytes.count <= maxBytes && bytes.digest == expected)
        // Device records remain opaque for root enrollment: never interpret a
        // local certificate, listing or revocation as Cloud delegation.
        let body = try JSONSerialization.jsonObject(with: bytes) as? [String: Any]
        try require(body?["devices"] is [[String: Any]])
        let a = try JSONDecoder().decode(Self.self, from: bytes)
        try require(a.v == 1 && a.alg == "ES256" && a.backend == "secure-enclave" && a.presence)
        try require(a.admission == nil || a.admission == "listed")
        try require(a.spki.utf8.count == 130 && a.spki.utf8.allSatisfy { $0 < 128 })
        let hex = Array(a.spki.utf8)
        let point = Data(
            try stride(from: 0, to: hex.count, by: 2).map { i -> UInt8 in
                guard let byte = UInt8(String(decoding: hex[i...i + 1], as: UTF8.self), radix: 16) else {
                    throw Refusal.unavailable
                }
                return byte
            })
        try require(point.hex == a.spki && point.first == 4 && a.keyID == point.digest.hex.prefix(32))
        _ = try P256.Signing.PublicKey(x963Representation: point)
        return point
    }
}

// No HOME, staging path, uid parameter or symlink traversal. Fail if any path
// component grants write access outside root, including via an extended ACL.
enum InstalledOperatorFile {
    static func read() throws -> Data {
        let uid = getuid()
        try require(uid != 0 && uid == geteuid())
        var fd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        defer { if fd >= 0 { close(fd) } }
        for name in ["Library", "Application Support", "local-operator", "operators", "\(uid).json"] {
            _ = try checked(fd, type: S_IFDIR)
            let next = openat(fd, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            close(fd)
            fd = next
        }
        return try contents(fd)
    }

    static func contents(_ fd: Int32) throws -> Data {
        let info = try checked(fd, type: S_IFREG)
        try require(info.st_nlink == 1 && info.st_size > 0 && info.st_size <= maxBytes)
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        guard let data = try file.read(upToCount: maxBytes + 1), data.count == info.st_size else {
            throw Refusal.unavailable
        }
        return data
    }

    private static func checked(_ fd: Int32, type: mode_t) throws -> stat {
        var s = stat()
        try require(fd >= 0 && fstat(fd, &s) == 0 && s.st_mode & S_IFMT == type)
        try require(s.st_uid == 0 && s.st_mode & 0o022 == 0)
        errno = 0
        if let acl = acl_get_fd_np(fd, ACL_TYPE_EXTENDED) {
            acl_free(UnsafeMutableRawPointer(acl))
            throw Refusal.unavailable
        }
        try require(errno == ENOENT)
        return s
    }
}

// Pin the running slice as well as the static bundle. Apple's SecCodeCopyStaticCode
// alone does not guarantee a secure link to the executable loaded by the kernel.
enum MacEnrollmentIdentity {
    // Accept only the two policies used by the native agent's main-key ladder.
    static func requiresPresence(_ acl: CFTypeRef) -> Bool {
        let protections = [
            kSecAttrAccessibleWhenPasscodeSetThisDeviceOnly, kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        ]
        return protections.contains { protection in
            guard
                let expected = SecAccessControlCreateWithFlags(
                    nil, protection, [.privateKeyUsage, .userPresence], nil)
            else { return false }
            return CFEqual(acl, expected)
        }
    }

    static func requirement(for hash: Data) throws -> SecRequirement {
        try require(hash.count == 20)
        let identity =
            "anchor apple generic and identifier \"com.local-operator.lopkeyagent\" "
            + "and certificate leaf[subject.OU] = \"SHA2U6KT7V\" "
            + "and certificate leaf[field.1.2.840.113635.100.6.1.13] exists "
            + "and certificate 1[field.1.2.840.113635.100.6.2.6] exists "
            + "and cdhash H\"\(hash.hex)\""
        var requirement: SecRequirement?
        guard SecRequirementCreateWithString(identity as CFString, [], &requirement) == errSecSuccess,
            let requirement
        else { throw Refusal.unavailable }
        return requirement
    }
}

@MainActor private struct MacEnrollmentDevice: EnrollmentDevice {
    var now: Int64 { Int64(Date().timeIntervalSince1970 * 1000) }
    var elapsed: UInt64 { clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) }

    func validate(_ binding: CloudEnrollment.Binding) throws {
        // WWDC26 session 201: macOS 27+ only; SDK symbol availability alone
        // is not support. Verify identity before invoking any system service.
        guard #available(macOS 27, *), Bundle.main.bundleIdentifier == "com.local-operator.lopkeyagent" else {
            throw Refusal.unavailable
        }
        var code: SecCode?
        var disk: SecStaticCode?
        var info: CFDictionary?
        let requirement = try MacEnrollmentIdentity.requirement(for: binding.codeDirectoryHash)
        guard SecCodeCopySelf([], &code) == errSecSuccess, let code,
            SecCodeCheckValidity(code, [], requirement) == errSecSuccess,
            SecCodeCopyStaticCode(code, [], &disk) == errSecSuccess, let disk,
            SecStaticCodeCheckValidity(disk, SecCSFlags(rawValue: kSecCSStrictValidate), requirement)
                == errSecSuccess,
            SecCodeCopySigningInformation(disk, SecCSFlags(rawValue: kSecCSSigningInformation), &info)
                == errSecSuccess,
            let signed = info as? [String: Any],
            signed[kSecCodeInfoUnique as String] as? Data == binding.codeDirectoryHash,
            let flags = signed[kSecCodeInfoFlags as String] as? UInt32,
            SecCodeSignatureFlags(rawValue: flags).contains(.runtime),
            let claims = signed[kSecCodeInfoEntitlementsDict as String] as? [String: Any],
            claims["com.apple.application-identifier"] as? String == appID,
            claims["com.apple.security.get-task-allow"] == nil,
            claims["com.apple.security.cs.disable-library-validation"] == nil,
            claims["com.apple.security.cs.allow-dyld-environment-variables"] == nil,
            DCAppAttestService.shared.isSupported
        else { throw Refusal.unavailable }
        // Never render fallback English, an opaque operation or caller-supplied
        // text. The independently approved build must include audited native copy.
        for key in [
            "code", "enroll", "confirm", "cancel", "presence", "account_id", "tenant_id",
            "fingerprint", "root.presence", "not_after_ms", "policy_digest", "expires_at_ms",
            "transaction_sha256",
        ] + binding.scopes {
            _ = try text(key)
        }
    }

    func installed() throws -> Data { try InstalledOperatorFile.read() }

    func randomCode() throws -> Data {
        var bytes = [UInt8](repeating: 0, count: 16)
        try require(SecRandomCopyBytes(kSecRandomDefault, 16, &bytes) == errSecSuccess)
        return Data(bytes)
    }

    private func text(_ key: String) throws -> String {
        let value = Bundle.main.localizedString(forKey: key, value: nil, table: "CloudEnrollment")
        try require(!value.isEmpty && value != key)
        return value
    }

    private func show(_ title: String, _ detail: String) throws {
        let alert = NSAlert()
        alert.messageText = try text(title)
        alert.informativeText = detail
        alert.addButton(withTitle: try text("cancel"))
        alert.addButton(withTitle: try text("confirm"))
        alert.window.sharingType = .none
        try require(alert.runModal() == .alertSecondButtonReturn)
    }

    func display(code: String) throws { try show("code", code) }

    func confirm(_ review: CloudEnrollment.Review) throws {
        let rows = try review.fields.map { try text($0.0) + ": " + $0.1 }
        let rights = try review.rights.map(text)
        try show("enroll", (rows + rights).joined(separator: "\n"))
    }

    func possession(_ review: CloudEnrollment.Review) throws -> Data {
        // Use only the installed main key. No approval-window tag, generic sign
        // helper, reusable context, caller reason or software fallback.
        let context = LAContext()
        defer { context.invalidate() }
        context.touchIDAuthenticationAllowableReuseDuration = 0
        context.localizedReason =
            try text("presence") + "\n" + review.binding.account + "\n" + review.fingerprint
        let query: [CFString: Any] = [
            kSecClass: kSecClassKey, kSecAttrKeyClass: kSecAttrKeyClassPrivate,
            kSecAttrApplicationTag: Data("com.local-operator.operator.v1".utf8),
            kSecAttrKeyType: kSecAttrKeyTypeECSECPrimeRandom, kSecAttrTokenID: kSecAttrTokenIDSecureEnclave,
            kSecUseDataProtectionKeychain: true, kSecUseAuthenticationContext: context,
            kSecReturnRef: true, kSecMatchLimit: kSecMatchLimitOne,
        ]
        var result: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess, let result,
            CFGetTypeID(result) == SecKeyGetTypeID()
        else { throw Refusal.unavailable }
        let key = result as! SecKey
        guard let publicKey = SecKeyCopyPublicKey(key),
            SecKeyCopyExternalRepresentation(publicKey, nil) as Data? == review.point,
            let attributes = SecKeyCopyAttributes(key) as? [String: Any],
            attributes[kSecAttrTokenID as String] as? String == kSecAttrTokenIDSecureEnclave as String,
            let acl = attributes[kSecAttrAccessControl as String]
        else { throw Refusal.unavailable }
        try require(MacEnrollmentIdentity.requiresPresence(acl as CFTypeRef))
        guard
            let der = SecKeyCreateSignature(
                key, .ecdsaSignatureMessageX962SHA256, review.message as CFData, nil)
        else {
            throw Refusal.unavailable
        }
        return der as Data
    }

    func assertion(_ request: CloudEnrollment.AssertionRequest) async throws -> Data {
        guard #available(macOS 27, *), DCAppAttestService.shared.isSupported else { throw Refusal.unavailable }
        return try await DCAppAttestService.shared.generateAssertion(
            request.keyID.base64EncodedString(), clientDataHash: request.clientDataHash)
    }
}
