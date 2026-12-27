import CoreLocation
import Foundation

// LOPLocation helper — one-shot macOS CoreLocation bridge for Local Operator.
//
// Privacy & TCC contract (do not weaken):
// - `--authorization-status-json` ONLY reads `CLLocationManager` status property
//   and NEVER instantiates `CLLocationManager` or calls `requestWhenInUseAuthorization`,
//   so querying status never triggers a macOS location permission prompt.
// - `--capture-json` is called ONLY by Python after Layer-1 person consent has
//   already been granted (LOCATION_CONSENT_GATE / per-device receipt). Only that
//   explicit subcommand may create a CLLocationManager and prompt macOS if needed.
// - Coordinates are emitted ONLY on stdout as one JSON object — never on stderr,
//   never in argv, never written to disk by this binary.

let usageText = """
Usage: lop-location --authorization-status-json
       lop-location --capture-json [--precision coarse|balanced|precise] [--timeout SECONDS]
"""

func emitJSON(_ payload: [String: Any]) {
    if JSONSerialization.isValidJSONObject(payload),
       let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
       let text = String(data: data, encoding: .utf8)
    {
        FileHandle.standardOutput.write((text + "\n").data(using: .utf8)!)
    } else {
        FileHandle.standardOutput.write(Data("{\"ok\":false,\"error\":\"encode_failed\"}\n".utf8))
    }
}

func statusName(_ status: CLAuthorizationStatus) -> String {
    switch status {
    case .notDetermined: return "notDetermined"
    case .restricted: return "restricted"
    case .denied: return "denied"
    case .authorizedAlways: return "authorizedAlways"
    @unknown default: return "unknown"
    }
}

func isAuthorized(_ status: CLAuthorizationStatus) -> Bool {
    // macOS reports .authorizedAlways for both Always and When-In-Use grants.
    return status == .authorizedAlways
}

final class OneShotDelegate: NSObject, CLLocationManagerDelegate {
    private let timeout: TimeInterval
    private var finished = false
    private var deadlineTimer: Timer?

    init(timeout: TimeInterval) {
        self.timeout = timeout
        super.init()
    }

    func start(_ manager: CLLocationManager) {
        let status = manager.authorizationStatus
        if status == .denied || status == .restricted {
            emitJSON([
                "ok": false,
                "error": "os_permission_denied",
                "authorization_status": statusName(status),
            ])
            exit(2)
        }
        deadlineTimer = Timer.scheduledTimer(withTimeInterval: timeout, repeats: false) { [weak self] _ in
            guard let self = self, !self.finished else { return }
            self.finished = true
            emitJSON(["ok": false, "error": "location_timeout"])
            exit(3)
        }
        if status == .notDetermined {
            manager.requestWhenInUseAuthorization()
        } else {
            manager.requestLocation()
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        if finished { return }
        let status = manager.authorizationStatus
        if status == .notDetermined { return }
        if status == .denied || status == .restricted {
            finished = true
            deadlineTimer?.invalidate()
            emitJSON([
                "ok": false,
                "error": "os_permission_denied",
                "authorization_status": statusName(status),
            ])
            exit(2)
        }
        manager.requestLocation()
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        if finished { return }
        guard let loc = locations.last else { return }
        finished = true
        deadlineTimer?.invalidate()
        let reduced = manager.accuracyAuthorization == .reducedAccuracy
        emitJSON([
            "ok": true,
            "lat": loc.coordinate.latitude,
            "lng": loc.coordinate.longitude,
            "accuracy_m": loc.horizontalAccuracy,
            "recorded_at_ms": Int((loc.timestamp.timeIntervalSince1970 * 1000).rounded()),
            "source": "macos_corelocation",
            "os_reduced_accuracy": reduced,
        ])
        exit(0)
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        if finished { return }
        let nsError = error as NSError
        // kCLErrorLocationUnknown (1) is transient while GPS warms up; keep waiting
        // until the timeout timer fires so a warm fix can still arrive.
        if nsError.domain == kCLErrorDomain && nsError.code == CLError.locationUnknown.rawValue {
            return
        }
        finished = true
        deadlineTimer?.invalidate()
        emitJSON(["ok": false, "error": "corelocation_error"])
        exit(4)
    }
}

let args = CommandLine.arguments.dropFirst()
if args.isEmpty {
    FileHandle.standardError.write(Data((usageText + "\n").utf8))
    exit(64)
}

if args.first == "--authorization-status-json" {
    // Pure read — never allocate CLLocationManager here (allocating + delegate can
    // surface a prompt on some macOS versions when status is notDetermined).
    let manager = CLLocationManager()
    let st = withExtendedLifetime(manager) { manager.authorizationStatus }
    emitJSON([
        "ok": true,
        "status": statusName(st),
        "authorized": isAuthorized(st),
        "can_request": st == .notDetermined,
    ])
    exit(0)
}

if args.first == "--capture-json" {
    var precision = "balanced"
    var timeout: TimeInterval = 12.0
    var idx = args.startIndex + 1
    while idx < args.endIndex {
        let flag = args[idx]
        let valIndex = args.index(after: idx)
        if flag == "--precision", valIndex < args.endIndex {
            precision = String(args[valIndex])
            idx = args.index(after: valIndex)
        } else if flag == "--timeout", valIndex < args.endIndex, let t = Double(args[valIndex]), t > 0, t <= 120 {
            timeout = t
            idx = args.index(after: valIndex)
        } else {
            FileHandle.standardError.write(Data((usageText + "\n").utf8))
            exit(64)
        }
    }

    let manager = CLLocationManager()
    switch precision {
    case "coarse": manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
    case "precise": manager.desiredAccuracy = kCLLocationAccuracyBest
    default: manager.desiredAccuracy = kCLLocationAccuracyNearestTenMeters
    }
    let delegate = OneShotDelegate(timeout: timeout)
    manager.delegate = delegate
    manager.allowsBackgroundLocationUpdates = false
    _ = delegate // retain until process exit (RunLoop holds timer + delegate)
    withExtendedLifetime(delegate) {
        delegate.start(manager)
        RunLoop.main.run(until: Date(timeIntervalSinceNow: timeout + 1.0))
    }
    emitJSON(["ok": false, "error": "location_timeout"])
    exit(3)
}

FileHandle.standardError.write(Data((usageText + "\n").utf8))
exit(64)
