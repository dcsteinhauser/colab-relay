// Colab Relay.app: Native macOS companion to Euler Relay.app.
//
// Shows whether ~/colab-relay runs, displays live Google Colab Compute Unit balance, burn rate,
// active/warm VMs, and unfinished batches, and starts/stops the relay in tmux session "colab-relay".
//
// From a shell: "Colab Relay.app/Contents/MacOS/Colab Relay" --status | --start | --stop | --stop-warm
import AppKit
import SwiftUI

// MARK: Paths & settings

func setting(_ key: String, _ fallback: String) -> String {
    ProcessInfo.processInfo.environment[key] ?? fallback
}
func resolved(_ path: String) -> String {
    guard let p = realpath(path, nil) else { return path }
    defer { free(p) }
    return String(cString: p)
}

let userHome = NSHomeDirectory()
let relayHome = resolved(setting("COLAB_RELAY_APP_HOME", userHome + "/colab-relay"))
let tmuxSocket = setting("COLAB_RELAY_TMUX_SOCKET", "default")
let relayScript = relayHome + "/relay.py"
let relayLog = relayHome + "/state/relay.log"
let loadFile = relayHome + "/state/LOAD"
let heartbeatFile = relayHome + "/state/heartbeat"
let pidFile = relayHome + "/state/relay.pid"
let runtimeFile = relayHome + "/state/runtime_state.json"

// MARK: Kernel process inspection (low-energy, no `ps` polling)

struct Proc {
    let pid: pid_t, ppid: pid_t, started: Date, name: String
}

func processes() -> [Proc]? {
    var query = [CTL_KERN, KERN_PROC, KERN_PROC_UID, Int32(bitPattern: getuid())]
    let stride = MemoryLayout<kinfo_proc>.stride
    for _ in 0..<5 {
        var size = 0
        guard sysctl(&query, 4, nil, &size, nil, 0) == 0 else { return nil }
        var list = [kinfo_proc](repeating: kinfo_proc(), count: size / stride + 32)
        size = list.count * stride
        guard sysctl(&query, 4, &list, &size, nil, 0) == 0 else { continue }
        return list.prefix(size / stride).filter { Int32($0.kp_proc.p_stat) != SZOMB }.map { info in
            let t = info.kp_proc.p_un.__p_starttime
            let name = withUnsafeBytes(of: info.kp_proc.p_comm) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
            return Proc(pid: info.kp_proc.p_pid, ppid: info.kp_eproc.e_ppid,
                        started: Date(timeIntervalSince1970: Double(t.tv_sec) + Double(t.tv_usec) / 1e6), name: name)
        }
    }
    return nil
}

func arguments(of pid: pid_t) -> [String] {
    var query = [CTL_KERN, KERN_PROCARGS2, pid]
    var size = 0
    guard sysctl(&query, 3, nil, &size, nil, 0) == 0 else { return [] }
    var bytes = [UInt8](repeating: 0, count: size)
    guard sysctl(&query, 3, &bytes, &size, nil, 0) == 0, size > 4 else { return [] }
    let count = bytes.withUnsafeBytes { Int($0.loadUnaligned(as: Int32.self)) }
    var rest = bytes[4..<size].drop { $0 != 0 }.drop { $0 == 0 }
    var result: [String] = []
    while result.count < count, !rest.isEmpty {
        let argument = rest.prefix { $0 != 0 }
        result.append(String(decoding: argument, as: UTF8.self))
        rest = rest.dropFirst(argument.count + 1)
    }
    return result
}

func isColabRelayDaemon(_ p: Proc) -> Bool {
    let args = arguments(of: p.pid)
    guard args.count >= 2 else { return false }
    let matchesLegacy = args.contains { ($0 as NSString).lastPathComponent == "relay.py" && $0.contains("colab-relay") }
        || args.contains { $0 == relayScript }
    let matchesModule = args.contains { $0 == "colab_relay.relay" }
    let matchesEntry = args.contains { ($0 as NSString).lastPathComponent == "colab-relay" }
    return (matchesLegacy || matchesModule || matchesEntry) && args.contains("run")
}

func descendants(of pid: pid_t, in procs: [Proc]) -> [pid_t] {
    procs.filter { $0.ppid == pid }.flatMap { [$0.pid] + descendants(of: $0.pid, in: procs) }
}

@discardableResult
func runCmd(_ args: [String]) -> (code: Int32, out: String) {
    let p = Process(), pipe = Pipe()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    p.arguments = args
    var env = ProcessInfo.processInfo.environment
    env["PATH"] = "\(userHome)/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    env["COLAB_RELAY_HOME"] = relayHome
    env["COLAB_RELAY_TMUX_SOCKET"] = tmuxSocket
    if env["LANG"] == nil { env["LANG"] = "en_US.UTF-8" }
    p.environment = env
    p.standardOutput = pipe
    p.standardError = pipe
    p.standardInput = FileHandle.nullDevice
    do { try p.run() } catch { return (127, error.localizedDescription) }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    return (p.terminationStatus, String(decoding: data, as: UTF8.self))
}

// MARK: Daemon lifecycle control

func findRelay(in procs: [Proc]) -> Proc? {
    if let text = try? String(contentsOfFile: pidFile, encoding: .utf8),
       let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)),
       let found = procs.first(where: { $0.pid == pid && isColabRelayDaemon($0) }) {
        return found
    }
    return procs.first(where: isColabRelayDaemon)
}

func relayCmd(_ subArgs: [String]) -> [String] {
    if FileManager.default.fileExists(atPath: relayScript) {
        return ["python3", relayScript] + subArgs
    } else if runCmd(["which", "colab-relay"]).code == 0 {
        return ["colab-relay"] + subArgs
    }
    return ["python3", "-m", "colab_relay.relay"] + subArgs
}

func startRelay() -> String? {
    guard let procs = processes() else { return "macOS did not list processes." }
    if findRelay(in: procs) != nil { return nil }
    let r = runCmd(relayCmd(["start-daemon"]))
    guard r.code == 0 else { return r.out.trimmingCharacters(in: .whitespacesAndNewlines) }
    for _ in 0..<20 where processes().flatMap(findRelay(in:)) == nil { usleep(150_000) }
    return nil
}

/// Graceful stop: relay.py catches SIGTERM, finishes its active poll/submit round cleanly, and exits.
func stopRelay(force: () -> Bool = { false }) {
    var sentTerm = false
    while true {
        guard let procs = processes() else { usleep(250_000); continue }
        guard let daemon = findRelay(in: procs) else { return }
        if !sentTerm {
            kill(daemon.pid, SIGTERM)
            sentTerm = true
        } else if force() {
            for child in descendants(of: daemon.pid, in: procs) { kill(child, SIGKILL) }
            kill(daemon.pid, SIGKILL)
        }
        usleep(250_000)
    }
}

// MARK: File caches

func modified(_ path: String) -> Date? {
    (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date
}

final class FromFiles<Value> {
    private let paths: [String], compute: () -> Value
    private var stamps: [Date?] = [], value: Value?
    init(_ paths: [String], _ compute: @escaping () -> Value) { (self.paths, self.compute) = (paths, compute) }
    func get() -> Value {
        let now = paths.map(modified)
        if let value, now == stamps { return value }
        let new = compute()
        (stamps, value) = (now, new)
        return new
    }
}

struct BatchSummary: Equatable {
    let label: String
    let state: String
}

struct Snapshot {
    var daemon: Proc?
    var heartbeat: Date?
    var load: [String: String] = [:]
    var activeBatches: [BatchSummary] = []

    private static let loadCache = FromFiles([loadFile], readLoad)
    private static let batchCache = FromFiles([runtimeFile], readActiveBatches)

    static func take() -> Snapshot? {
        guard let procs = processes() else { return nil }
        var s = Snapshot()
        s.daemon = findRelay(in: procs)
        s.heartbeat = modified(heartbeatFile)
        s.load = loadCache.get()
        s.activeBatches = batchCache.get()
        return s
    }

    static func readLoad() -> [String: String] {
        guard let text = try? String(contentsOfFile: loadFile, encoding: .utf8) else { return [:] }
        var out: [String: String] = [:]
        for raw in text.split(separator: "\n") {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            guard let eq = line.firstIndex(of: "=") else { continue }
            let k = String(line[..<eq]).trimmingCharacters(in: .whitespaces)
            let v = String(line[line.index(after: eq)...]).trimmingCharacters(in: .whitespaces)
            out[k] = v
        }
        return out
    }

    static func readActiveBatches() -> [BatchSummary] {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: runtimeFile)),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let batches = root["batches"] as? [String: [String: Any]] else { return [] }
        var list: [BatchSummary] = []
        for (key, b) in batches.sorted(by: { $0.key < $1.key }) {
            let st = (b["state"] as? String) ?? ""
            if st == "RUNNING" || st == "QUEUED" || st.hasPrefix("HELD_") {
                let hw = (b["accelerator"] as? String) ?? "GPU"
                let stLabel: String
                if st == "QUEUED", let qpos = b["queue_pos"] as? Int {
                    stLabel = "QUEUED #\(qpos)"
                } else {
                    stLabel = st
                }
                list.append(BatchSummary(label: "\(key) [\(hw) · \(stLabel)]", state: st))
            }
        }
        return list
    }
}

// MARK: Presentation state

enum Light {
    case good, warning, busy, off
    var symbol: String {
        switch self {
        case .good: return "checkmark.circle.fill"
        case .warning: return "exclamationmark.triangle.fill"
        case .busy: return "ellipsis.circle.fill"
        case .off: return "stop.circle.fill"
        }
    }
    var color: NSColor {
        switch self {
        case .good: return .systemGreen
        case .warning: return .systemOrange
        case .busy: return .systemBlue
        case .off: return .systemRed
        }
    }
}

struct RelayRowState: Equatable {
    var light = Light.busy
    var text = "Checking…"
    var running = false
    var stopping = false
    var canForce = false
}

struct ComputeRowState: Equatable {
    var light = Light.busy
    var headline = "Reading Compute Unit status…"
    var detail = "Caps enforced from ~/colab-relay/caps."
    var needsAuth = false
    var warmVMs = 0
    var activeVMs = 0
}

func ago(_ date: Date) -> String {
    let s = max(0, Int(-date.timeIntervalSinceNow))
    if s < 90 { return "\(s) s ago" }
    if s < 5400 { return "\(s / 60) min ago" }
    return "\(s / 3600) h ago"
}

func since(_ date: Date) -> String {
    let f = DateFormatter()
    f.dateFormat = Calendar.current.isDateInToday(date) ? "HH:mm" : "d MMM HH:mm"
    return "Running since " + f.string(from: date)
}

func batchFooterText(_ batches: [BatchSummary]) -> String {
    switch batches.count {
    case 0: return "No active, queued, or held batches on Colab"
    case 1: return "1 active/queued batch: \(batches[0].label)"
    default: return "\(batches.count) active/queued/held batches on Colab"
    }
}

final class Model: ObservableObject {
    @Published var relayRow = RelayRowState()
    @Published var computeRow = ComputeRowState()
    @Published var batches: [BatchSummary] = []
    @Published var busyAction = false
    var onChange: () -> Void = {}

    private var last = Snapshot()
    private var known = false
    private var startingAt: Date?
    private var stoppingAt: Date?
    private var forceStop = false
    private var note: String?
    private let reader = DispatchQueue(label: "colab-relay.status", qos: .utility)
    private let worker = DispatchQueue(label: "colab-relay.worker")
    private let lock = NSLock()

    var isRunning: Bool { last.daemon != nil || startingAt != nil }
    var totalManagedVMs: Int { computeRow.activeVMs + computeRow.warmVMs }

    func refresh(then done: (() -> Void)? = nil) {
        reader.async {
            let s = Snapshot.take()
            DispatchQueue.main.async { if let s { self.apply(s) }; done?() }
        }
    }

    func refreshNow() {
        if let s = reader.sync(execute: Snapshot.take) { apply(s) }
    }

    func start() {
        guard last.daemon == nil, startingAt == nil else { return }
        startingAt = Date()
        note = nil
        show()
        worker.async {
            let err = startRelay()
            DispatchQueue.main.async {
                if let err { self.startingAt = nil; self.note = err }
                self.refresh()
            }
        }
    }

    func stop(stopVMs: Bool = false, then done: @escaping () -> Void = {}) {
        guard isRunning, stoppingAt == nil else {
            if stopVMs {
                worker.async {
                    _ = runCmd(relayCmd(["stop-all"]))
                    DispatchQueue.main.async { done() }
                }
            } else {
                done()
            }
            return
        }
        stoppingAt = Date()
        note = nil
        show()
        DispatchQueue.global().async {
            self.worker.sync {}
            stopRelay(force: { self.lock.withLock { self.forceStop } })
            if stopVMs {
                _ = runCmd(relayCmd(["stop-all"]))
            }
            self.refresh {
                self.stoppingAt = nil
                self.lock.withLock { self.forceStop = false }
                self.show()
                done()
            }
        }
    }

    func force() { lock.withLock { forceStop = true } }

    func pollOnceNow() {
        guard !busyAction else { return }
        busyAction = true
        worker.async {
            _ = runCmd(relayCmd(["once"]))
            DispatchQueue.main.async {
                self.busyAction = false
                self.refresh()
            }
        }
    }

    func stopWarmNow() {
        guard !busyAction else { return }
        busyAction = true
        worker.async {
            _ = runCmd(relayCmd(["stop-warm"]))
            _ = runCmd(relayCmd(["once"]))
            DispatchQueue.main.async {
                self.busyAction = false
                self.refresh()
            }
        }
    }

    func stopAllVMsNow() {
        guard !busyAction else { return }
        busyAction = true
        worker.async {
            _ = runCmd(relayCmd(["stop-all"]))
            _ = runCmd(relayCmd(["once"]))
            DispatchQueue.main.async {
                self.busyAction = false
                self.refresh()
            }
        }
    }

    func openInteractiveAuth() {
        let checkCmd = FileManager.default.fileExists(atPath: relayHome + "/relay.sh")
            ? "bash '\(relayHome)/relay.sh' check"
            : "colab-relay check"
        let script = "tell application \"Terminal\"\nactivate\ndo script \"\(checkCmd)\"\nend tell"
        DispatchQueue.global().async {
            _ = runCmd(["osascript", "-e", script])
        }
    }

    private func apply(_ s: Snapshot) {
        if s.daemon != nil {
            startingAt = nil
            note = nil
        } else if last.daemon != nil, stoppingAt == nil {
            note = "Ended outside this app."
            notify("Colab Relay daemon stopped.")
        } else if let t = startingAt, -t.timeIntervalSinceNow > 10 {
            startingAt = nil
            note = "Failed to start — check relay.log."
        }
        last = s
        known = true
        show()
    }

    private func show() {
        guard known else { return }
        let newRelay = computeRelayRow()
        let newComp = computeUsageRow()
        if newRelay != relayRow { relayRow = newRelay }
        if newComp != computeRow { computeRow = newComp }
        if last.activeBatches != batches { batches = last.activeBatches }
        onChange()
    }

    private func computeRelayRow() -> RelayRowState {
        if let t = stoppingAt {
            let waited = -t.timeIntervalSinceNow
            return RelayRowState(light: .busy,
                                 text: waited < 3 ? "Stopping…" : "Finishing active poll round before stopping…",
                                 running: true, stopping: true, canForce: waited > 60)
        }
        guard let p = last.daemon else {
            if startingAt != nil { return RelayRowState(light: .busy, text: "Starting…") }
            return RelayRowState(light: .off, text: note.map { "Not running. " + $0 } ?? "Not running")
        }
        guard let beat = last.heartbeat, beat > p.started.addingTimeInterval(-3) else {
            let slow = -p.started.timeIntervalSinceNow > 60
            return RelayRowState(light: slow ? .warning : .busy,
                                 text: slow ? "Waiting on initial Colab CLI check…" : "Checking Colab CLI…",
                                 running: true)
        }
        if -beat.timeIntervalSinceNow > 300 {
            return RelayRowState(light: .warning, text: "Running, last check \(ago(beat)) (stale).", running: true)
        }
        if last.load["AUTH_OK"] == "0" {
            return RelayRowState(light: .warning, text: "\(since(p.started)) · waiting for Colab OAuth sign-in", running: true)
        }
        return RelayRowState(light: .good, text: "\(since(p.started)), last check \(ago(beat))", running: true)
    }

    private func computeUsageRow() -> ComputeRowState {
        let l = last.load
        if l.isEmpty {
            return ComputeRowState(light: .busy, headline: "No usage snapshot yet", detail: "Start relay or click Refresh CU.")
        }
        let active = Int(l["ACTIVE_RELAY_VMS"] ?? "0") ?? 0
        let warm = Int(l["WARM_POOL_VMS"] ?? "0") ?? 0
        let ext = Int(l["EXTERNAL_COLAB_SESSIONS"] ?? "0") ?? 0
        let maxVMs = l["MAX_CONCURRENT_VMS"] ?? "1"
        let used30 = l["RELAY_30D_CONSUMED_CU"] ?? "0.00"
        let cap30 = l["MAX_ROLLING_30D_CU"] ?? "800.0"

        var vmParts = "Relay VMs: \(active) active, \(warm) warm (max \(maxVMs))"
        if ext > 0 { vmParts += " · \(ext) manual session(s)" }
        vmParts += " · 30d relay: \(used30) / \(cap30) CU"

        if l["AUTH_OK"] == "0" {
            return ComputeRowState(
                light: .warning,
                headline: "Colab CLI not signed in yet",
                detail: "Click Sign In… once to connect your Gemini Ultra 1,000 CU account.",
                needsAuth: true,
                warmVMs: warm,
                activeVMs: active
            )
        }

        let balStr = l["ACCOUNT_BALANCE_CU"] ?? "UNKNOWN"
        let rateStr = l["ACCOUNT_BURN_RATE_CU_HR"] ?? "0.00"
        let bal = Double(balStr) ?? -1
        let reserve = Double(l["MIN_ACCOUNT_CU_RESERVE"] ?? "150") ?? 150
        let lowBal = bal >= 0 && bal < reserve

        let headline = bal >= 0
            ? String(format: "%.1f CU available · burn %@ CU/hr", bal, rateStr)
            : "Balance: \(balStr) · burn \(rateStr) CU/hr"

        return ComputeRowState(
            light: lowBal ? .warning : .good,
            headline: lowBal ? headline + " (below \(Int(reserve)) CU reserve)" : headline,
            detail: vmParts,
            needsAuth: false,
            warmVMs: warm,
            activeVMs: active
        )
    }

    private func notify(_ text: String) {
        DispatchQueue.global().async {
            _ = runCmd(["osascript", "-e", "display notification \"\(text)\" with title \"Colab Relay\""])
        }
    }
}

// MARK: SwiftUI Window

struct ContentView: View {
    @ObservedObject var model: Model

    var body: some View {
        VStack(spacing: 0) {
            // Row 1: Daemon control
            HStack(spacing: 14) {
                Image(systemName: model.relayRow.light.symbol)
                    .font(.system(size: 28))
                    .foregroundStyle(Color(nsColor: model.relayRow.light.color))
                    .frame(width: 34)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Colab Relay").font(.headline)
                    Text(model.relayRow.text).fixedSize(horizontal: false, vertical: true)
                    Text("Submits GPU/TPU batches headlessly and stops idle VMs.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                Spacer(minLength: 12)
                if model.relayRow.canForce {
                    Button("Force Stop") { model.force() }
                        .help("Kills the daemon mid-round.")
                } else if model.relayRow.running {
                    Button("Stop") { model.stop() }.disabled(model.relayRow.stopping)
                } else {
                    Button("Start") { model.start() }.disabled(model.relayRow.light == .busy)
                }
            }
            .controlSize(.large)
            .padding(.horizontal, 20)
            .padding(.vertical, 16)

            Divider()

            // Row 2: Live Compute Units & Warm Pool
            HStack(spacing: 14) {
                Image(systemName: model.computeRow.light.symbol)
                    .font(.system(size: 28))
                    .foregroundStyle(Color(nsColor: model.computeRow.light.color))
                    .frame(width: 34)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Compute Units & VMs").font(.headline)
                    Text(model.computeRow.headline).fixedSize(horizontal: false, vertical: true)
                    Text(model.computeRow.detail).font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 12)
                if model.computeRow.needsAuth {
                    Button("Sign In…") { model.openInteractiveAuth() }
                } else if model.computeRow.warmVMs > 0 {
                    Button("Stop Warm (\(model.computeRow.warmVMs))") { model.stopWarmNow() }
                        .disabled(model.busyAction)
                        .help("Immediately release idle warm-pool VMs to stop CU burn.")
                } else {
                    Button("Refresh") { model.pollOnceNow() }
                        .disabled(model.busyAction)
                }
            }
            .controlSize(.large)
            .padding(.horizontal, 20)
            .padding(.vertical, 16)

            Divider()

            // Footer
            HStack {
                Text(batchFooterText(model.batches))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .help(model.batches.map(\.label).joined(separator: "\n"))
                Spacer()
                Button("Show Relay Log") { openLog() }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
        }
        .frame(width: 530)
    }
}

func openLog() {
    if !FileManager.default.fileExists(atPath: relayLog) {
        FileManager.default.createFile(atPath: relayLog, contents: Data())
    }
    NSWorkspace.shared.open([URL(fileURLWithPath: relayLog)],
                            withApplicationAt: URL(fileURLWithPath: "/System/Applications/Utilities/Console.app"),
                            configuration: NSWorkspace.OpenConfiguration())
}

// MARK: Menu Bar Vector Icon (Apple-native monochrome Colab logo + privacy-indicator dot)

struct MenuBarState: Equatable {
    let light: Light
    let vmActive: Bool
}

func colabMenuBarImage(for state: MenuBarState) -> NSImage {
    let dotColor: NSColor? = {
        switch state.light {
        case .warning: return .systemOrange
        case .good: return state.vmActive ? .systemGreen : nil
        case .busy, .off: return nil
        }
    }()
    let size = NSSize(width: 24, height: 18)
    let image = NSImage(size: size, flipped: true) { rect in
        guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
        let alpha: CGFloat = {
            switch state.light {
            case .good, .warning: return 1.0
            case .busy: return 0.65
            case .off: return 0.35
            }
        }()

        // When drawing a colored status dot, isTemplate must be false so AppKit preserves
        // the dot hue; resolve menu-bar foreground dynamically from the current appearance.
        let fgColor: NSColor
        if dotColor == nil {
            fgColor = .black
        } else {
            let match = NSAppearance.currentDrawing().bestMatch(from: [.darkAqua, .vibrantDark, .aqua, .vibrantLight])
            fgColor = (match == .darkAqua || match == .vibrantDark) ? .white : .black
        }

        // Original geometric compute-chip / relay glyph (18x18 centered inside 24x18 pt).
        ctx.saveGState()
        ctx.setAlpha(alpha)
        ctx.setStrokeColor(fgColor.cgColor)
        ctx.setFillColor(fgColor.cgColor)

        // Outer chip body
        let chipRect = CGRect(x: 6.0, y: 3.5, width: 11.0, height: 11.0)
        let chipPath = CGPath(roundedRect: chipRect, cornerWidth: 2.3, cornerHeight: 2.3, transform: nil)
        ctx.setLineWidth(1.45)
        ctx.addPath(chipPath)
        ctx.strokePath()

        // Chip pins (top, bottom, left, right)
        ctx.setLineWidth(1.25)
        ctx.setLineCap(.round)
        let pinOffsets: [CGFloat] = [8.5, 11.5, 14.5]
        for x in pinOffsets {
            ctx.move(to: CGPoint(x: x, y: 1.5))
            ctx.addLine(to: CGPoint(x: x, y: 3.3))
            ctx.move(to: CGPoint(x: x, y: 14.7))
            ctx.addLine(to: CGPoint(x: x, y: 16.5))
        }
        let sideOffsets: [CGFloat] = [6.2, 9.0, 11.8]
        for y in sideOffsets {
            ctx.move(to: CGPoint(x: 4.0, y: y))
            ctx.addLine(to: CGPoint(x: 5.8, y: y))
            ctx.move(to: CGPoint(x: 17.2, y: y))
            ctx.addLine(to: CGPoint(x: 19.0, y: y))
        }
        ctx.strokePath()

        // Inner bidirectional relay chevrons (up left, down right)
        ctx.setLineWidth(1.3)
        ctx.setLineJoin(.round)
        ctx.move(to: CGPoint(x: 9.7, y: 11.6))
        ctx.addLine(to: CGPoint(x: 9.7, y: 6.5))
        ctx.move(to: CGPoint(x: 8.2, y: 8.1))
        ctx.addLine(to: CGPoint(x: 9.7, y: 6.4))
        ctx.addLine(to: CGPoint(x: 11.2, y: 8.1))

        ctx.move(to: CGPoint(x: 13.3, y: 6.4))
        ctx.addLine(to: CGPoint(x: 13.3, y: 11.5))
        ctx.move(to: CGPoint(x: 11.8, y: 9.9))
        ctx.addLine(to: CGPoint(x: 13.3, y: 11.6))
        ctx.addLine(to: CGPoint(x: 14.8, y: 9.9))
        ctx.strokePath()

        ctx.restoreGState()

        if let dotColor {
            let dotCenter = CGPoint(x: 20.6, y: 14.2)
            ctx.saveGState()
            ctx.setBlendMode(.clear)
            ctx.fillEllipse(in: CGRect(x: dotCenter.x - 2.8, y: dotCenter.y - 2.8, width: 5.6, height: 5.6))
            ctx.restoreGState()
            ctx.setFillColor(dotColor.cgColor)
            ctx.fillEllipse(in: CGRect(x: dotCenter.x - 1.9, y: dotCenter.y - 1.9, width: 3.8, height: 3.8))
        }
        return true
    }
    image.isTemplate = (dotColor == nil)
    image.accessibilityDescription = "Colab Relay"
    return image
}

// MARK: AppKit Delegate & Menu Bar

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate, NSWindowDelegate {
    let model = Model()
    var window: NSWindow!
    var item: NSStatusItem!
    var quitting = false
    var timer: Timer?
    var shown: MenuBarState?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.mainMenu = mainMenu()
        window = NSWindow(contentViewController: NSHostingController(rootView: ContentView(model: model)))
        window.title = "Colab Relay"
        window.styleMask = [.titled, .closable, .miniaturizable]
        window.isReleasedWhenClosed = false
        window.center()
        window.setFrameAutosaveName("colab_relay_main")

        item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        item.button?.imagePosition = .imageOnly
        let menu = NSMenu()
        menu.delegate = self
        item.menu = menu
        model.onChange = { [weak self] in self?.showOverall() }
        showOverall()

        // Match Euler Relay.app: opening the app starts the relay if not already running.
        model.refresh { self.model.start() }
        window.delegate = self
        showWindow()
        schedule()
    }

    func schedule() {
        let interval = window.occlusionState.contains(.visible) ? 5.0 : 30.0
        if let timer, timer.isValid, timer.timeInterval == interval { return }
        timer?.invalidate()
        let new = Timer(timeInterval: interval, repeats: true) { _ in self.model.refresh() }
        new.tolerance = interval / 5
        RunLoop.main.add(new, forMode: .common)
        timer = new
    }

    func windowDidChangeOcclusionState(_ notification: Notification) {
        schedule()
        if window.occlusionState.contains(.visible) { model.refresh() }
    }

    @objc func showWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        showWindow()
        return false
    }

    func overallLight() -> Light {
        let r = model.relayRow.light
        let c = model.computeRow.light
        if r == .off { return .off }
        if r == .warning || c == .warning { return .warning }
        if r == .busy || c == .busy { return .busy }
        return .good
    }

    func showOverall() {
        let light = overallLight()
        let summary = "Colab Relay: \(model.relayRow.text)\n\(model.computeRow.headline)\n\(model.computeRow.detail)"
        if item.button?.toolTip != summary { item.button?.toolTip = summary }
        let state = MenuBarState(light: light, vmActive: model.totalManagedVMs > 0)
        if state == shown { return }
        shown = state
        item.button?.image = colabMenuBarImage(for: state)
        item.button?.title = ""
        NSApp.dockTile.badgeLabel = light == .off ? "off" : light == .warning ? "!" : nil
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        model.refreshNow()
        menu.removeAllItems()

        let rStatus = NSMenuItem(title: "Relay: \(model.relayRow.text)", action: nil, keyEquivalent: "")
        rStatus.image = NSImage(systemSymbolName: model.relayRow.light.symbol, accessibilityDescription: nil)?
            .withSymbolConfiguration(.init(paletteColors: [.white, model.relayRow.light.color]))
        menu.addItem(rStatus)

        let toggleItem = NSMenuItem(
            title: model.relayRow.running ? "Stop Relay" : "Start Relay",
            action: model.relayRow.stopping || (!model.relayRow.running && model.relayRow.light == .busy) ? nil : #selector(toggleRelay),
            keyEquivalent: ""
        )
        toggleItem.target = self
        menu.addItem(toggleItem)
        menu.addItem(.separator())

        menu.addItem(NSMenuItem(title: model.computeRow.headline, action: nil, keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: model.computeRow.detail, action: nil, keyEquivalent: ""))

        if model.computeRow.needsAuth {
            let authItem = NSMenuItem(title: "Sign In to Colab CLI…", action: #selector(signInCLI), keyEquivalent: "")
            authItem.target = self
            menu.addItem(authItem)
        }
        if model.computeRow.warmVMs > 0 {
            let sw = NSMenuItem(title: "Stop Warm VMs (\(model.computeRow.warmVMs))", action: #selector(stopWarm), keyEquivalent: "")
            sw.target = self
            menu.addItem(sw)
        }
        if model.totalManagedVMs > 0 {
            let sa = NSMenuItem(title: "Emergency Stop All Relay VMs", action: #selector(stopAllVMs), keyEquivalent: "")
            sa.target = self
            menu.addItem(sa)
        }

        menu.addItem(.separator())
        menu.addItem(NSMenuItem(title: batchFooterText(model.batches), action: nil, keyEquivalent: ""))
        menu.addItem(.separator())
        let showIt = NSMenuItem(title: "Show Window", action: #selector(showWindow), keyEquivalent: "")
        showIt.target = self
        menu.addItem(showIt)
        menu.addItem(withTitle: "Quit…", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "")
    }

    @objc func toggleRelay() {
        if model.relayRow.running { model.stop() } else { model.start() }
    }
    @objc func signInCLI() { model.openInteractiveAuth() }
    @objc func stopWarm() { model.stopWarmNow() }
    @objc func stopAllVMs() { model.stopAllVMsNow() }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        model.refreshNow()
        if quitting || !model.isRunning { return .terminateNow }
        if NSAppleEventManager.shared().currentAppleEvent?.attributeDescriptor(forKeyword: AEKeyword(0x7768_793F)) != nil {
            return .terminateNow
        }
        let alert = NSAlert()
        let vms = model.totalManagedVMs
        alert.messageText = "Stop the Colab relay as well?"
        if vms > 0 {
            alert.informativeText = "\(vms) relay Colab VM(s) are currently allocated. Unlike Slurm, Colab VMs keep burning Compute Units until stopped — either stop them now or keep the relay running so it tears them down when done."
            alert.addButton(withTitle: "Stop Relay & VMs, Quit")
            alert.addButton(withTitle: "Cancel")
            alert.addButton(withTitle: "Quit, Keep Relay Running")
        } else {
            alert.informativeText = batchFooterText(model.batches) + "."
            alert.addButton(withTitle: "Stop and Quit")
            alert.addButton(withTitle: "Cancel")
            alert.addButton(withTitle: "Quit, Keep Running")
        }
        NSApp.activate(ignoringOtherApps: true)
        switch alert.runModal() {
        case .alertFirstButtonReturn:
            showWindow()
            model.stop(stopVMs: vms > 0) {
                self.quitting = true
                NSApp.terminate(nil)
            }
            return .terminateCancel
        case .alertThirdButtonReturn:
            return .terminateNow
        default:
            return .terminateCancel
        }
    }

    private func mainMenu() -> NSMenu {
        let main = NSMenu()
        func submenu(_ title: String, _ items: [NSMenuItem]) {
            let holder = NSMenuItem(), menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            holder.submenu = menu
            main.addItem(holder)
        }
        submenu("Colab Relay", [
            NSMenuItem(title: "Hide Colab Relay", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h"),
            .separator(),
            NSMenuItem(title: "Quit Colab Relay", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"),
        ])
        submenu("Window", [
            NSMenuItem(title: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w"),
            NSMenuItem(title: "Minimise", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m"),
        ])
        return main
    }
}

// MARK: CLI mode or GUI App

let options = Array(CommandLine.arguments.dropFirst())
if let opt = options.first, ["--status", "--start", "--stop", "--stop-warm"].contains(opt) {
    switch opt {
    case "--start":
        if let err = startRelay() { print(err); exit(1) }
    case "--stop":
        stopRelay()
    case "--stop-warm":
        let r = runCmd(relayCmd(["stop-warm"]))
        print(r.out.trimmingCharacters(in: .whitespacesAndNewlines))
        exit(r.code)
    case "--status":
        guard let s = Snapshot.take() else { print("macOS did not list processes."); exit(1) }
        print("relay: " + (s.daemon.map { "running, pid \($0.pid), since \($0.started)" } ?? "off"))
        print("heartbeat: " + (s.heartbeat.map(ago) ?? "never"))
        print("auth_ok: \(s.load["AUTH_OK"] ?? "unknown")")
        print("balance_cu: \(s.load["ACCOUNT_BALANCE_CU"] ?? "unknown")")
        print("burn_rate_cu_hr: \(s.load["ACCOUNT_BURN_RATE_CU_HR"] ?? "unknown")")
        print("active_vms: \(s.load["ACTIVE_RELAY_VMS"] ?? "0"), warm_vms: \(s.load["WARM_POOL_VMS"] ?? "0")")
        print("active_batches: \(s.activeBatches.map(\.label))")
    default:
        print("usage: --status | --start | --stop | --stop-warm")
        exit(2)
    }
    exit(0)
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
