// Shared by the detached release inspector and the unshipped enrollment host.
// No dependency on the ceremony, operator files, signer or keychain.
import DeviceCheck
import Foundation
import Security

enum CloudHostRelease {
    private enum Invalid: Error { case identity }
    static let bundleID = "com.local-operator.lopkeyagent"
    static let scopes = ["approve_once", "loosen_session"]
    static let table = "CloudEnrollment"
    static let disclosure = [
        "code", "enroll", "confirm", "cancel", "presence", "account_id", "tenant_id",
        "fingerprint", "root.presence", "not_after_ms", "policy_digest", "expires_at_ms",
        "transaction_sha256",
    ]

    static func requirement(for hash: Data) throws -> SecRequirement {
        guard hash.count == 20 else { throw Invalid.identity }
        let identity =
            "anchor apple generic and identifier \"\(bundleID)\" "
            + "and certificate leaf[subject.OU] = \"SHA2U6KT7V\" "
            + "and certificate leaf[field.1.2.840.113635.100.6.1.13] exists "
            + "and certificate 1[field.1.2.840.113635.100.6.2.6] exists "
            + "and cdhash H\"\(hash.hex)\""
        var requirement: SecRequirement?
        guard SecRequirementCreateWithString(identity as CFString, [], &requirement) == errSecSuccess,
            let requirement
        else { throw Invalid.identity }
        return requirement
    }

    // Metadata is meaningful only after the caller validates the signature.
    static func matches(_ signed: [String: Any], hash: Data) -> Bool {
        guard signed[kSecCodeInfoUnique as String] as? Data == hash,
            let flags = signed[kSecCodeInfoFlags as String] as? UInt32,
            SecCodeSignatureFlags(rawValue: flags).contains(.runtime),
            let claims = signed[kSecCodeInfoEntitlementsDict as String] as? [String: Any],
            claims["com.apple.application-identifier"] as? String
                == "SHA2U6KT7V.com.local-operator.lopkeyagent",
            claims["com.apple.security.get-task-allow"] == nil,
            claims["com.apple.security.cs.disable-library-validation"] == nil,
            claims["com.apple.security.cs.allow-dyld-environment-variables"] == nil
        else { return false }
        return true
    }

    // Keep the production verifier's normal validation flags. A noninteractive
    // diagnostic may only establish offline facts, never substitute for it.
    private static func runningHost(_ hash: Data, flags: SecCSFlags) throws {
        // WWDC26 session 201: macOS 27+ only; SDK symbol availability alone
        // is not support. Verify identity before invoking any system service.
        guard #available(macOS 27, *), Bundle.main.bundleIdentifier == bundleID else {
            throw Invalid.identity
        }
        var code: SecCode?
        var disk: SecStaticCode?
        var info: CFDictionary?
        let requirement = try Self.requirement(for: hash)
        guard SecCodeCopySelf([], &code) == errSecSuccess, let code,
            SecCodeCheckValidity(code, flags, requirement) == errSecSuccess,
            SecCodeCopyStaticCode(code, [], &disk) == errSecSuccess, let disk,
            SecStaticCodeCheckValidity(
                disk, flags.union(SecCSFlags(rawValue: kSecCSStrictValidate)), requirement)
                == errSecSuccess,
            SecCodeCopySigningInformation(disk, SecCSFlags(rawValue: kSecCSSigningInformation), &info)
                == errSecSuccess,
            let signed = info as? [String: Any],
            matches(signed, hash: hash)
        else { throw Invalid.identity }
    }

    static func validateRunningHost(_ hash: Data) throws {
        try runningHost(hash, flags: [])
        guard DCAppAttestService.shared.isSupported else { throw Invalid.identity }
    }

    // Only callable in-process in a future reviewed host, never via the
    // release CLI. nil means unverified, not a negative support measurement.
    static func diagnosticSupport(reviewedHash: Data) -> Bool? {
        guard (try? runningHost(reviewedHash, flags: .noNetworkAccess)) != nil,
            let resources = Bundle.main.resourceURL, hasDisclosure(in: resources)
        else { return nil }
        return DCAppAttestService.shared.isSupported
    }

    // Inspect concrete tables, not Bundle's language fallback, which can make an
    // incomplete translation look complete. Never print disclosure values.
    static func hasDisclosure(in resources: URL) -> Bool {
        guard
            let files = try? FileManager.default.contentsOfDirectory(
                at: resources, includingPropertiesForKeys: nil)
        else { return false }
        let localized = files.filter { $0.pathExtension == "lproj" }
        // A root table can shadow translations; do not let it bypass the
        // checks just because localized tables also exist.
        let rootTable = files.contains { $0.lastPathComponent == table + ".strings" }
        let directories = localized + (rootTable ? [resources] : [])
        guard !directories.isEmpty else { return false }
        return directories.allSatisfy { directory in
            let url = directory.appendingPathComponent(table + ".strings")
            guard url.resolvingSymlinksInPath() == url.standardizedFileURL,
                let attributes = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                attributes.isRegularFile == true, let size = attributes.fileSize, size <= 64 << 10,
                let bytes = try? Data(contentsOf: url), bytes.count == size,
                let entries = try? PropertyListSerialization.propertyList(from: bytes, format: nil)
                    as? [String: String]
            else { return false }
            return (disclosure + scopes).allSatisfy { key in
                guard let value = entries[key]?.trimmingCharacters(in: .whitespacesAndNewlines) else {
                    return false
                }
                return !value.isEmpty && value != key
            }
        }
    }
}

extension Data {
    var hex: String { map { String(format: "%02x", $0) }.joined() }
}
