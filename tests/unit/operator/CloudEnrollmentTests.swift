// Offline OS/account boundaries; no private key, UI, service or trust source.
import CoreText
import CryptoKit
import Foundation
import Security

private enum TestError: Error { case absent }
extension Data {
    fileprivate init(hex: String) {
        let raw = Array(hex.utf8)
        self.init(
            stride(from: 0, to: raw.count, by: 2).map {
                UInt8(String(decoding: raw[$0...$0 + 1], as: UTF8.self), radix: 16)!
            })
    }
    fileprivate init(url64: String) {
        let s = url64.replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
        self.init(base64Encoded: s + String(repeating: "=", count: (4 - s.count % 4) % 4))!
    }
    fileprivate var hash256: Data { Data(SHA256.hash(data: self)) }
}

private func check(_ ok: Bool, _ name: String) {
    if !ok {
        FileHandle.standardError.write(Data("failed: \(name)\n".utf8))
        exit(1)
    }
}

@MainActor private final class Synthetic: ProtectedEnrollment, EnrollmentDevice {
    let fault: String
    let tx, plan, proof, owner, code, signature, nonce, policy, login, installedBytes: Data
    let issued: Int64
    var now: Int64
    var elapsed: UInt64 = 0
    var events = ""
    var changed = false

    init(_ vector: [String: Any], _ anchor: Data, _ fault: String) throws {
        self.fault = fault
        let transaction = vector["transaction"] as! [String: Any]
        tx = try JSONSerialization.data(withJSONObject: transaction, options: [.sortedKeys])
        plan = try JSONSerialization.data(withJSONObject: transaction["plan"]!, options: [.sortedKeys])
        check(tx.hash256 == Data(hex: vector["transaction_sha256"] as! String), "canonical authority bytes")
        installedBytes = anchor
        now = vector["now_ms"] as! Int64
        issued = transaction["issued_at_ms"] as! Int64
        proof = Data(url64: vector["owner_proof"] as! String)
        owner = Data(url64: vector["account_public_key"] as! String)
        signature = Data(hex: vector["possession"] as! String)
        code = Data(hex: vector["code"] as! String)
        nonce = Data(hex: transaction["challenge"] as! String)
        login = Data("synthetic-owner-login".utf8).hash256
        // Independent fixture value from begin.plan; no policy preimage is published.
        policy = Data(hex: "f0b955da26c93d508fe17ceea491db7a5384dc7ae0b9639633866ea0d00d1169")
    }

    func current() throws -> CloudEnrollment.Binding {
        if fault == "no account" { throw TestError.absent }
        return CloudEnrollment.Binding(
            account: fault == "account" ? "other" : "synthetic-owner",
            tenant: fault == "tenant" ? "" : "synthetic-tenant",
            loginDigest: fault == "login" ? owner : login,
            ownerPublicKey: fault == "untrusted owner" ? login : owner,
            anchorDigest: installedBytes.hash256,
            policyDigest: changed || fault == "policy" ? login : policy,
            scopes: [
                "overgrant": ["attest_answer"], "duplicate scope": ["approve_once", "approve_once"],
                "scope": ["loosen_session"], "both": CloudHostRelease.scopes, "empty scope": [],
            ][fault] ?? ["approve_once"],
            notAfter: fault == "long lifetime" ? issued + 91 * 86_400_000 : 1_798_754_400_000,
            appAttestID: fault == "no admission" ? Data() : Data(repeating: 1, count: 32),
            codeDirectoryHash: Data(repeating: 2, count: 20))
    }

    func confirm(plan proposed: Data) async throws -> CloudEnrollment.Confirmation {
        events += "B"
        if fault == "none" { check(proposed == plan, "exact begin plan") }
        var raw = String(decoding: tx, as: UTF8.self)
        switch fault {
        case "audience": raw = raw.replacingOccurrences(of: "lop-cloud-requests-v1", with: "other")
        case "device": raw = raw.replacingOccurrences(of: "\"root\"", with: "\"desktop\"")
        case "newline": raw += "\n"
        case "duplicate": raw = "{\"revision\":0," + raw.dropFirst()
        case "extra": raw = "{\"secret\":true," + raw.dropFirst()
        case "revision": raw = raw.replacingOccurrences(of: "\"revision\":0", with: "\"revision\":1")
        case "rotation": raw = raw.replacingOccurrences(of: "\"enroll\"", with: "\"rotate\"")
        case "window": raw = raw.replacingOccurrences(of: "\"presence\"", with: "\"window\"")
        case "expired": now = issued + 30_000
        case "future": now = issued - 1
        case "timeout": elapsed = 30_000_000_000
        default: break
        }
        return CloudEnrollment.Confirmation(
            transaction: Data(raw.utf8), challenge: fault == "challenge" ? login : nonce,
            ownerProof: fault == "bad owner proof" ? Data(proof.reversed()) : proof, issued: issued)
    }

    func validate(_ b: CloudEnrollment.Binding) throws {
        if fault == "unsupported" || (fault == "revoked build" && events.hasSuffix("P")) {
            throw TestError.absent
        }
    }
    func installed() throws -> Data {
        if fault == "missing anchor" { throw TestError.absent }
        if fault == "unrelated pin" || (fault == "replaced anchor" && events.hasSuffix("R")) {
            return installedBytes + Data([10])
        }
        return installedBytes
    }
    func randomCode() throws -> Data { fault == "random" ? Data() : code }
    func display(code displayed: String) throws {
        check(Data(hex: displayed) == code && displayed.count == 32, "disclosed code")
        events += "D"
        if fault == "cancel code" { throw TestError.absent }
        if fault == "revoked before begin" { changed = true }
        if fault == "stale plan" { now = 1_798_754_400_000 }
    }
    func confirm(_ review: CloudEnrollment.Review) throws {
        let rows = Dictionary(uniqueKeysWithValues: review.fields)
        check(
            review.transaction == tx && review.fingerprint.hasPrefix("0b89396bae24660154608d1c3becb3b9")
                && rows["account_id"] == "synthetic-owner"
                && review.rights == ["root.presence", "approve_once"]
                && rows["tenant_id"] == "synthetic-tenant" && rows["fingerprint"] == review.fingerprint
                && rows["not_after_ms"] == "1798754400000" && rows["expires_at_ms"] == String(issued + 30_000)
                && Data(hex: rows["policy_digest"]!) == policy
                && Data(hex: rows["transaction_sha256"]!) == tx.hash256,
            "native disclosure")
        events += "R"
        if fault == "cancel review" { throw TestError.absent }
        if fault == "policy changed" { changed = true }
        if fault == "late review" { now = issued + 30_000 }
    }
    func possession(_ review: CloudEnrollment.Review) throws -> Data {
        events += "P"
        check(review.message == Data("lop-cloud-enroll-possession-v1\0".utf8) + tx, "dedicated possession")
        if fault == "no presence" { throw TestError.absent }
        if fault == "late signature" { elapsed += 30_000_000_000 }
        if fault == "bad DER" { return Data(signature.dropLast()) }
        if fault == "wrong signature" {
            var wrong = signature
            wrong[wrong.count - 1] ^= 1
            return wrong
        }
        return signature
    }
    func assertion(_ request: CloudEnrollment.AssertionRequest) async throws -> Data {
        events += "A"
        let expected = try Data(contentsOf: URL(fileURLWithPath: "expected-hash"))
        check(
            request.keyID == Data(repeating: 1, count: 32) && request.clientDataHash == expected,
            "challenge binding")
        if fault == "platform failure" { throw TestError.absent }
        if fault == "oversized assertion" { return Data(repeating: 0, count: 65_537) }
        if fault == "late assertion" { now += 30_000 }
        if fault == "revoked policy" { changed = true }
        return fault == "empty assertion" ? Data() : Data("opaque synthetic response".utf8)
    }
}

// Logical string equality misses bidi transpositions. Measure glyph order in
// native layout, without showing a dialog or depending on an operator's locale.
private func checkDisplayOrder(_ row: String, _ value: String) {
    // Check the rendered text, not an approximation with the controls removed.
    let run = value.map(String.init).joined(separator: "\u{200B}")
    let range = (row as NSString).range(of: run, options: .backwards)
    check(range.location != NSNotFound, "break opportunities between literal characters")
    let font = CTFontCreateUIFontForLanguage(.system, 13, nil)!
    let text = NSAttributedString(string: row, attributes: [NSAttributedString.Key(kCTFontAttributeName as String): font])
    let path = CGPath(rect: CGRect(x: 0, y: 0, width: 408, height: 400), transform: nil)
    let frame = CTFramesetterCreateFrame(CTFramesetterCreateWithAttributedString(text), CFRange(), path, nil)
    check(CTFrameGetVisibleStringRange(frame).length == text.length, "complete wrapped field")
    var order: [Int] = []
    for line in CTFrameGetLines(frame) as! [CTLine] {
        var glyphs: [(CGFloat, Int)] = []
        for run in CTLineGetGlyphRuns(line) as! [CTRun] {
            let count = CTRunGetGlyphCount(run)
            var indices = [CFIndex](repeating: 0, count: count)
            var points = [CGPoint](repeating: .zero, count: count)
            CTRunGetStringIndices(run, CFRange(), &indices)
            CTRunGetPositions(run, CFRange(), &points)
            for i in indices.indices where NSLocationInRange(indices[i], range)
                && (row as NSString).character(at: indices[i]) != 0x200B
            {
                glyphs.append((points[i].x, indices[i]))
            }
        }
        order += glyphs.sorted { $0.0 < $1.0 }.map(\.1)
    }
    check(order == Array(stride(from: range.location, to: NSMaxRange(range), by: 2)), "visual identifier order")
}

@MainActor private func packagedDisclosure(_ vector: [String: Any], _ anchor: Data) throws {
    let resources = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
        .resolvingSymlinksInPath()
    check(CloudHostRelease.hasDisclosure(in: resources), "packaged release inventory")
    let directories = try FileManager.default.contentsOfDirectory(
        at: resources, includingPropertiesForKeys: nil)
    for directory in directories where directory.pathExtension == "lproj" {
        let file = directory.appendingPathComponent("CloudEnrollment.strings")
        let entries = try PropertyListDecoder().decode([String: String].self, from: Data(contentsOf: file))
        check(Set(entries.keys) == Set(CloudHostRelease.disclosure + CloudHostRelease.scopes), "exact keys")
        let bundle = Bundle(url: directory)!
        for (key, value) in entries {
            let native = bundle.localizedString(forKey: key, value: nil, table: CloudHostRelease.table)
            check(native == value, "Foundation lookup")
        }
        // AppKit previously synthesized a hyphen at 408 pt, making the real
        // dash in each second identifier visually indistinguishable.
        let letters = String(repeating: "internationalfinance", count: 4)
        let hex = "c0d4c2ccc9791ae5c44aa9e3cc21c95224e758092fb6a5f218745b3a615d78a"
        for (account, tenant) in [
            ("42_Acct-X", "9_Team-7"), ("_Acct-123_", "-9--5_B_"), ("123-Mac_A-6", ""),
            (letters, hex),
            (letters.prefix(65) + "-" + letters.dropFirst(65), hex.prefix(42) + "-" + hex.dropFirst(42)),
        ] {
            let binding = CloudEnrollment.Binding(
                account: account, tenant: tenant, loginDigest: Data(), ownerPublicKey: Data(),
                anchorDigest: Data(), policyDigest: anchor.hash256, scopes: ["approve_once"],
                notAfter: 1_798_754_400_000, appAttestID: Data(), codeDirectoryHash: Data())
            let review = CloudEnrollment.Review(
                binding: binding, point: anchor, transaction: Data(), expires: 1_798_750_830_000)
            let rows = review.disclosure { entries[$0]! }.components(separatedBy: "\n")
            for (row, field) in zip(rows, review.fields) {
                let (key, raw) = field
                let logical = row.replacingOccurrences(of: "\u{200B}", with: "")
                let isolated = raw.isEmpty ? "" : "\u{2066}\(raw)\u{2069}"
                check(logical == entries[key]! + ": " + isolated, "isolated display field")
                if !raw.isEmpty { checkDisplayOrder(row, raw) }
            }
            check(review.fields[0].1 == account && review.fields[1].1 == tenant, "unmodified IDs")
        }
    }
    // Review rights, not a live dialog. A one-scope plan cannot imply both privileges.
    let english = resources.appendingPathComponent("en.lproj", isDirectory: true)
    let bundle = Bundle(url: english)!
    for (variant, scopes) in [
        ("none", ["approve_once"]), ("scope", ["loosen_session"]),
        ("both", CloudHostRelease.scopes),
    ] {
        let device = try Synthetic(vector, anchor, variant)
        let review = CloudEnrollment.Review(
            binding: try device.current(), point: Data(), transaction: device.tx,
            expires: device.issued + 30_000)
        check(review.rights == ["root.presence"] + scopes, "only requested rights")
        let lines = review.rights.map {
            bundle.localizedString(forKey: $0, value: nil, table: CloudHostRelease.table)
        }
        check(lines[0].contains("does not enroll") && lines[0].contains("cannot verify answers"), "limits")
        check(lines.contains { $0.contains("without saving") } == scopes.contains("approve_once"), "once")
        check(lines.contains { $0.contains("one session") } == scopes.contains("loosen_session"), "loosen")
    }
}

private func releaseChecks() throws {
    let hash = Data(repeating: 2, count: 20)
    let app = "com.apple.application-identifier"
    let identity = "SHA2U6KT7V.com.local-operator.lopkeyagent"
    let metadata: [String: Any] = [
        kSecCodeInfoUnique as String: hash,
        kSecCodeInfoFlags as String: SecCodeSignatureFlags.runtime.rawValue,
        kSecCodeInfoEntitlementsDict as String: [app: identity],
    ]
    check(CloudHostRelease.diagnosticSupport(reviewedHash: hash) == nil, "unknown host is not eligible")
    check(CloudHostRelease.matches(metadata, hash: hash), "hardened slice metadata")
    check(!CloudHostRelease.matches(metadata, hash: Data(repeating: 3, count: 20)), "wrong slice")
    var weak = metadata
    weak[kSecCodeInfoFlags as String] = UInt32(0)
    check(!CloudHostRelease.matches(weak, hash: hash), "missing hardened runtime")
    for claims in [[app: "other"], [app: identity, "com.apple.security.get-task-allow": "yes"]] {
        weak = metadata
        weak[kSecCodeInfoEntitlementsDict as String] = claims
        check(!CloudHostRelease.matches(weak, hash: hash), "unsafe or mismatched identity")
    }
    let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        .resolvingSymlinksInPath().appendingPathComponent("Resources", isDirectory: true)
    let first = root.appendingPathComponent("en.lproj", isDirectory: true)
    let another = root.appendingPathComponent("fr.lproj", isDirectory: true)
    try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
    let keys = CloudHostRelease.disclosure + CloudHostRelease.scopes
    let complete = Dictionary(uniqueKeysWithValues: keys.map { ($0, "synthetic:" + $0) })
    func put(_ content: [String: String], in directory: URL) throws {
        let data = try PropertyListSerialization.data(fromPropertyList: content, format: .binary, options: 0)
        try data.write(to: directory.appendingPathComponent("CloudEnrollment.strings"))
    }
    check(!CloudHostRelease.hasDisclosure(in: root), "absent disclosure")
    try put(complete, in: first)
    check(CloudHostRelease.hasDisclosure(in: root), "complete disclosure")
    try FileManager.default.createDirectory(at: another, withIntermediateDirectories: true)
    check(!CloudHostRelease.hasDisclosure(in: root), "locale fallback not evidence")
    for key in keys {
        var partial = complete
        partial.removeValue(forKey: key)
        try put(partial, in: another)
        check(!CloudHostRelease.hasDisclosure(in: root), "missing disclosure field")
    }
    for value in [" ", "enroll"] {
        var placeholder = complete
        placeholder["enroll"] = value
        try put(placeholder, in: another)
        check(!CloudHostRelease.hasDisclosure(in: root), "placeholder disclosure")
    }
    try put(complete, in: another)
    check(CloudHostRelease.hasDisclosure(in: root), "all tables present")
    try put(["enroll": "enroll"], in: root)
    check(!CloudHostRelease.hasDisclosure(in: root), "incomplete root table")
    try put(complete, in: root)
    let path = another.appendingPathComponent("CloudEnrollment.strings")
    try FileManager.default.removeItem(at: path)
    try FileManager.default.createSymbolicLink(
        at: path, withDestinationURL: root.appendingPathComponent("CloudEnrollment.strings"))
    check(!CloudHostRelease.hasDisclosure(in: root), "symlinked disclosure")
}

@main struct NativeTests {
    @MainActor static func main() async throws {
        try releaseChecks()
        let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
        let vector = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let anchor = try Data(contentsOf: URL(fileURLWithPath: "anchor.json"))
        try packagedDisclosure(vector, anchor)
        let fd = open("anchor.json", O_RDONLY)
        defer { close(fd) }
        check(fd >= 0 && (try? InstalledOperatorFile.contents(fd)) == nil, "refuse staging file")
        // Parse the actual Developer ID and exact cdhash requirement without
        // consulting credentials or signing any executable.
        _ = try CloudHostRelease.requirement(for: Data(repeating: 2, count: 20))
        check((try? CloudHostRelease.requirement(for: Data())) == nil, "missing code hash")
        // In-memory ACL objects, not keychain queries or key creation.
        for protection in [
            kSecAttrAccessibleWhenPasscodeSetThisDeviceOnly, kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        ] {
            let main = SecAccessControlCreateWithFlags(
                nil, protection, [.privateKeyUsage, .userPresence], nil)!
            let window = SecAccessControlCreateWithFlags(nil, protection, [.privateKeyUsage], nil)!
            check(
                MacEnrollmentIdentity.requiresPresence(main) && !MacEnrollmentIdentity.requiresPresence(window),
                "main not window")
        }
        let disabled = try Synthetic(vector, anchor, "none")
        let unshipped = try? await CloudEnrollment(origin: disabled).collect()
        check(unshipped == nil && disabled.events.isEmpty, "unapproved executable")
        let reference = try Synthetic(vector, anchor, "none")
        let ceremony = CloudEnrollment(origin: reference, device: reference)
        let first = try await ceremony.collect()
        check(
            first.anchorDigest == anchor.hash256 && first.transaction == reference.tx
                && first.possession == reference.signature
                && first.assertion == Data("opaque synthetic response".utf8), "positive evidence")
        let retry = try? await ceremony.collect()
        check(retry == nil && reference.events == "DBRPA", "one shot")
        let cases = [
            "": [
                "no account", "unsupported", "no admission", "missing anchor", "unrelated pin", "random",
                "overgrant",
                "duplicate scope", "empty scope", "long lifetime", "wrong backend", "no ACL claim",
                "wrong point",
            ],
            "D": ["cancel code", "stale plan", "revoked before begin"],
            "DB": [
                "account", "tenant", "login", "policy", "scope", "challenge", "untrusted owner",
                "bad owner proof", "audience", "device",
                "duplicate", "extra", "newline", "revision", "rotation", "window", "expired", "future",
                "timeout",
            ],
            "DBR": ["late review", "cancel review", "replaced anchor", "policy changed"],
            "DBRP": ["no presence", "wrong signature", "bad DER", "late signature", "revoked build"],
            "DBRPA": [
                "platform failure", "empty assertion", "oversized assertion", "late assertion",
                "revoked policy",
            ],
        ]
        for (expected, faults) in cases {
            for fault in faults {
                var raw = String(decoding: anchor, as: UTF8.self)
                if fault == "wrong backend" {
                    raw = raw.replacingOccurrences(of: "secure-enclave", with: "file-only")
                }
                if fault == "no ACL claim" { raw = raw.replacingOccurrences(of: "true", with: "false") }
                if fault == "wrong point" {
                    raw = raw.replacingOccurrences(of: "\"spki\": \"04", with: "\"spki\": \"05")
                }
                let device = try Synthetic(vector, Data(raw.utf8), fault)
                let once = CloudEnrollment(origin: device, device: device)
                let refused = try? await once.collect()
                let stillRefused = try? await once.collect()
                check(refused == nil && stillRefused == nil && device.events == expected, fault)
            }
        }
        print("offline enrollment checks passed")
    }
}
