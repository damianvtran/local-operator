// Release engineering only. Never launch the target (not even `doctor`), and
// never mistake a local signature check for Apple or provisioner admission.
import Foundation
import Security

@main private struct InspectCloudHost {
    private static func slice(_ app: URL, _ architecture: String) -> String? {
        var disk: SecStaticCode?
        var info: CFDictionary?
        let attrs = [kSecCodeAttributeArchitecture: architecture] as CFDictionary
        let offline = SecCSFlags(rawValue: kSecCSStrictValidate).union(.noNetworkAccess)
        guard SecStaticCodeCreateWithPathAndAttributes(app as CFURL, [], attrs, &disk) == errSecSuccess,
            let disk, SecStaticCodeCheckValidity(disk, offline, nil) == errSecSuccess,
            SecCodeCopySigningInformation(disk, SecCSFlags(rawValue: kSecCSSigningInformation), &info)
                == errSecSuccess,
            let signed = info as? [String: Any],
            let hash = signed[kSecCodeInfoUnique as String] as? Data,
            let requirement = try? CloudHostRelease.requirement(for: hash),
            SecStaticCodeCheckValidity(disk, offline, requirement) == errSecSuccess,
            CloudHostRelease.matches(signed, hash: hash)
        else { return nil }
        return hash.hex
    }

    static func main() throws {
        guard CommandLine.arguments.count == 2 else { exit(2) }
        let url = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true).resolvingSymlinksInPath()
        var hashes: [String: String] = [:]
        if url.pathExtension == "app", let app = Bundle(url: url),
            app.bundleIdentifier == CloudHostRelease.bundleID,
            app.executableURL?.lastPathComponent == "lop-keyagent",
            let architectures = app.executableArchitectures,
            architectures.map(\.int32Value).sorted() == [CPU_TYPE_ARM64, CPU_TYPE_X86_64].sorted(),
            let arm = slice(url, "arm64"), let intel = slice(url, "x86_64"), arm != intel
        {
            hashes = ["arm64": arm, "x86_64": intel]
        }
        let resources = url.appendingPathComponent("Contents/Resources", isDirectory: true)
        let complete = !hashes.isEmpty && CloudHostRelease.hasDisclosure(in: resources)
        // A separate process cannot query the target's isSupported. Never
        // exit successfully on unverified evidence, even for a complete inventory.
        let report: [String: Any] = [
            "cdhash": hashes,
            "disclosure": hashes.isEmpty ? "unverified" : (complete ? "present" : "incomplete"),
            "app_attest": "unverified", "eligibility": complete ? "unverified" : "unsupported",
        ]
        let data = try JSONSerialization.data(withJSONObject: report, options: .sortedKeys)
        print(String(decoding: data, as: UTF8.self))
        exit(complete ? 3 : 1)
    }
}
