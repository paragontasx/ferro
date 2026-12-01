import Foundation

struct TestFailure: Error, CustomStringConvertible {
    let description: String
}

func expect(_ condition: Bool, _ message: String, file: String = #fileID, line: Int = #line) throws {
    if !condition {
        throw TestFailure(description: "\(file):\(line): \(message)")
    }
}

func expectEqual<T: Equatable>(_ lhs: T, _ rhs: T, _ message: String = "", file: String = #fileID, line: Int = #line) throws {
    if lhs != rhs {
        throw TestFailure(description: "\(file):\(line): expected \(rhs), got \(lhs). \(message)")
    }
}

final class MockCommandRunner: CommandRunning, @unchecked Sendable {
    struct Call: Equatable {
        let executable: String
        let arguments: [String]
    }

    private let lock = NSLock()
    private var handler: ([String]) -> CommandResult
    private(set) var calls: [Call] = []

    init(handler: @escaping ([String]) -> CommandResult) {
        self.handler = handler
    }

    func setHandler(_ newHandler: @escaping ([String]) -> CommandResult) {
        lock.lock()
        defer { lock.unlock() }
        self.handler = newHandler
    }

    func run(executable: String, arguments: [String]) async throws -> CommandResult {
        let h = recordAndGetHandler(executable: executable, arguments: arguments)
        return h(arguments)
    }

    private func recordAndGetHandler(executable: String, arguments: [String]) -> ([String]) -> CommandResult {
        lock.withLock {
            calls.append(Call(executable: executable, arguments: arguments))
            return handler
        }
    }

    func recordedCalls() -> [Call] {
        lock.lock()
        defer { lock.unlock() }
        return calls
    }
}

// MARK: - 1. Config tests

func testConfigLoadFromPlistAndFallbacks() throws {
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("hivengine-menu-cfg-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let plistURL = tmpDir.appendingPathComponent("custom.plist")
    let plistDict: [String: Any] = [
        "Label": "com.hivengine.speed-v1",
        "ProgramArguments": [
            "/Users/inference/hive-exl3-data/builds/hivengine-main-1437125",
            "--serve",
            "--model",
            "/Users/inference/hive-exl3-data/packs/inkling2-hrnax-speed-v1",
            "--host=127.0.0.1",
            "--port",
            "18669",
            "--max-concurrent",
            "4",
            "--ctx-size",
            "262144",
            "--kv-dtype",
            "q8",
            "--act-dtype",
            "f16",
            "--drafter-dtype",
            "bf16",
            "--prefill-chunk",
            "4096",
            "--max-resident-mem",
            "72GB",
            "--no-drafter",
            "--api-key-env=HIVE_TEST_SECRET",
        ],
        "EnvironmentVariables": [
            "HIVE_TEST_SECRET": "secret-from-plist",
        ],
        "StandardOutPath": "\(tmpDir.path)/out.log",
        "StandardErrorPath": "\(tmpDir.path)/err.log",
    ]
    let data = try PropertyListSerialization.data(fromPropertyList: plistDict, format: .xml, options: 0)
    try data.write(to: plistURL)

    let cfg = ServiceConfig.load(plistURL: plistURL, labelOverride: nil, env: [:], homeDirectory: tmpDir)
    try expectEqual(cfg.label, "com.hivengine.speed-v1")
    try expectEqual(cfg.host, "127.0.0.1")
    try expectEqual(cfg.port, 18669)
    try expectEqual(cfg.slots, 4)
    try expectEqual(cfg.ctxSize, 262_144)
    try expectEqual(cfg.totalContextTokens, 1_048_576)
    try expectEqual(cfg.modelPath?.path, "/Users/inference/hive-exl3-data/packs/inkling2-hrnax-speed-v1")
    try expectEqual(cfg.modelFallbackName, "inkling2-hrnax-speed-v1")
    try expectEqual(cfg.kvDtype, "q8")
    try expectEqual(cfg.actDtype, "f16")
    try expectEqual(cfg.drafterDtype, "bf16")
    try expectEqual(cfg.noDrafter, true)
    try expectEqual(cfg.prefillChunk, 4096)
    try expectEqual(cfg.maxResidentMemBytes, 72 * 1_073_741_824)
    try expectEqual(cfg.apiKey, "secret-from-plist")
    try expectEqual(cfg.stdoutLogPath.path, "\(tmpDir.path)/out.log")
    try expectEqual(cfg.stderrLogPath.path, "\(tmpDir.path)/err.log")
    try expectEqual(cfg.statsURL.absoluteString, "http://127.0.0.1:18669/stats")
    try expectEqual(cfg.dashboardURL.absoluteString, "http://127.0.0.1:18669/dashboard")

    // Missing plist falls back gracefully to defaults.
    let missingURL = tmpDir.appendingPathComponent("does-not-exist.plist")
    let fallback = ServiceConfig.load(plistURL: missingURL, labelOverride: nil, env: [:], homeDirectory: tmpDir)
    try expectEqual(fallback.label, "com.hivengine.speed-v1")
    try expectEqual(fallback.host, "127.0.0.1")
    try expectEqual(fallback.port, 18661)
    try expectEqual(fallback.slots, ServiceConfig.defaultSlots)
    try expectEqual(fallback.ctxSize, ServiceConfig.defaultCtxSize)
    try expectEqual(fallback.modelFallbackName, "hivengine")
    try expect(fallback.apiKey == nil, "missing plist must have nil apiKey")

    // CLIOptions parsing
    let opts = CLIOptions.parse(arguments: ["HivengineMenu", "--plist=\(plistURL.path)", "--label", "com.test.svc", "--allow-multiple"])
    try expectEqual(opts.plistURL, plistURL)
    try expectEqual(opts.labelOverride, "com.test.svc")
    try expectEqual(opts.allowMultiple, true)
}

// MARK: - 2. StatsClient decoding & formatting tests

func testStatsDecodingAndFormatting() throws {
    let json = """
    {
      "schema": 1,
      "now_unix_ms": 1796163955341,
      "uptime_s": 4126,
      "state": "ready",
      "model": "inkling2-hrnax-speed-v1",
      "fingerprint": "hivengine-0.5.0-1437125",
      "config": {
        "slots": 2,
        "ctx_size": 1048576,
        "mem_budget_bytes": 77309411328
      },
      "counters": {
        "slots": 2,
        "ctx_size": 1048576,
        "num_requests_running": 1,
        "num_requests_waiting": 0
      },
      "memory": {
        "footprint_bytes": 61144264720
      },
      "cache": {
        "prompt_tokens": 321567,
        "cached_tokens": 255965
      },
      "history": {
        "interval_ms": 1000,
        "columns": [
          "t_unix_ms",
          "generation_tokens_live",
          "prefill_tokens_computed",
          "running",
          "waiting",
          "kv_tokens_held",
          "footprint_bytes",
          "prefill_tokens_cached"
        ],
        "samples": [
          [1000, 100, 0, 1, 0, 100, null, 0],
          [2000, 150, 0, 1, 0, 150, 61000000000, 0],
          [3000, 200, 0, 1, 0, 200, 61000000000, 0],
          [4000, 244, 0, 1, 0, 244, 61144264720, 0]
        ]
      }
    }
    """
    let snap = StatsParser.decode(Data(json.utf8))
    try expect(snap != nil, "expected valid StatsSnapshot")
    let s = snap!
    try expectEqual(s.state, "ready")
    try expectEqual(s.model, "inkling2-hrnax-speed-v1")
    try expectEqual(s.uptimeSeconds, 4126)
    try expectEqual(s.runningSlots, 1)
    try expectEqual(s.waitingSlots, 0)
    try expectEqual(s.totalSlots, 2)
    try expectEqual(s.ctxSize, 1_048_576)
    try expectEqual(s.footprintBytes, 61144264720)
    try expectEqual(s.budgetBytes, 77309411328)
    // (244 - 100) / 3.0 = 48.0 tok/s
    try expect(abs(s.decodeTokPerSec - 48.0) < 0.001, "expected ~48.0 tok/s, got \(s.decodeTokPerSec)")
    // 255965 / 321567 * 100 = 79.599...%
    try expect(s.cacheHitPercent != nil, "expected cacheHitPercent")
    try expect(abs((s.cacheHitPercent ?? 0) - 79.599) < 0.01, "expected ~79.6%, got \(String(describing: s.cacheHitPercent))")

    // Zero denominators and empty history never yield NaN/Inf.
    let emptyJson = """
    {
      "schema": 1,
      "state": "loading",
      "model": "test",
      "uptime_s": 5,
      "cache": { "prompt_tokens": 0, "cached_tokens": 0 },
      "history": { "columns": ["t_unix_ms", "generation_tokens_live"], "samples": [] }
    }
    """
    let emptySnap = StatsParser.decode(Data(emptyJson.utf8))!
    try expectEqual(emptySnap.decodeTokPerSec, 0.0)
    try expect(emptySnap.decodeTokPerSec.isFinite, "rate must be finite")
    try expect(emptySnap.cacheHitPercent == nil, "0 prompt tokens -> nil cache hit")

    // Formatters
    try expectEqual(StatsFormatter.formatMemory(footprint: 61_144_264_720, budget: 77_309_411_328), "56.9 / 72.0 GiB")
    try expectEqual(StatsFormatter.formatMemory(footprint: nil, budget: 77_309_411_328), "—")
    try expectEqual(StatsFormatter.formatUptime(45), "<1m")
    try expectEqual(StatsFormatter.formatUptime(4126), "1h 8m")
    try expectEqual(StatsFormatter.formatUptime(90000), "1d 1h")
    try expectEqual(StatsFormatter.formatRate(Double.nan), "0.0 tok/s")
    try expectEqual(StatsFormatter.formatPercent(nil), "—")
}

// MARK: - 3 & 4. LaunchdController tests

func testLaunchdParseAndLifecycle() async throws {
    let runningOut = """
    gui/501/com.hivengine.speed-v1 = {
        active count = 1
        state = running
        pid = 4191
    }
    """
    try expectEqual(
        LaunchctlServiceController.parsePrintOutput(exitCode: 0, stdout: runningOut),
        .loaded(pid: 4191, state: "running")
    )
    try expectEqual(
        LaunchctlServiceController.parsePrintOutput(exitCode: 113, stdout: "Could not find service"),
        .unloaded
    )

    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("hivengine-menu-launchd-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }
    let plistURL = tmpDir.appendingPathComponent("com.hivengine.speed-v1.plist")
    try Data("<plist/>".utf8).write(to: plistURL)

    // pauseService: bootout succeeds -> polls until unloaded.
    let runner = MockCommandRunner { args in
        if args.first == "bootout" {
            return CommandResult(exitCode: 0, stdout: "", stderr: "")
        }
        if args.first == "print" {
            return CommandResult(exitCode: 113, stdout: "", stderr: "Could not find service")
        }
        return CommandResult(exitCode: 0, stdout: "", stderr: "")
    }
    let controller = LaunchctlServiceController(
        label: "com.hivengine.speed-v1",
        plistPath: plistURL,
        uid: 501,
        runner: runner,
        pollIntervalNanoseconds: 1_000_000,
        pauseTimeoutSeconds: 1.0
    )

    try await controller.pauseService()
    let pauseCalls = runner.recordedCalls()
    try expectEqual(pauseCalls.first?.arguments, ["bootout", "gui/501/com.hivengine.speed-v1"])

    // pauseService: exit 113 on bootout is treated as idempotent success.
    runner.setHandler { args in
        if args.first == "bootout" {
            return CommandResult(exitCode: 113, stdout: "", stderr: "Could not find service")
        }
        return CommandResult(exitCode: 113, stdout: "", stderr: "")
    }
    try await controller.pauseService()

    // startService: calls enable then bootstrap.
    let startRunner = MockCommandRunner { _ in
        CommandResult(exitCode: 0, stdout: "", stderr: "")
    }
    let startController = LaunchctlServiceController(
        label: "com.hivengine.speed-v1",
        plistPath: plistURL,
        uid: 501,
        runner: startRunner,
        pollIntervalNanoseconds: 1_000_000,
        pauseTimeoutSeconds: 1.0
    )
    try await startController.startService()
    let startCalls = startRunner.recordedCalls()
    try expectEqual(startCalls.count, 2)
    try expectEqual(startCalls[0].arguments, ["enable", "gui/501/com.hivengine.speed-v1"])
    try expectEqual(startCalls[1].arguments, ["bootstrap", "gui/501", plistURL.path])

    // startService: if bootstrap returns non-zero because already loaded, falls back to kickstart.
    let kickRunner = MockCommandRunner { args in
        if args.first == "bootstrap" {
            return CommandResult(exitCode: 5, stdout: "", stderr: "Bootstrap failed: 5: Input/output error")
        }
        if args.first == "print" {
            return CommandResult(exitCode: 0, stdout: "state = spawn scheduled\n", stderr: "")
        }
        return CommandResult(exitCode: 0, stdout: "", stderr: "")
    }
    let kickController = LaunchctlServiceController(
        label: "com.hivengine.speed-v1",
        plistPath: plistURL,
        uid: 501,
        runner: kickRunner,
        pollIntervalNanoseconds: 1_000_000,
        pauseTimeoutSeconds: 1.0
    )
    try await kickController.startService()
    let kickCalls = kickRunner.recordedCalls()
    try expectEqual(kickCalls.last?.arguments, ["kickstart", "gui/501/com.hivengine.speed-v1"])

    // startService: throws missingPlist if plist does not exist.
    let missingController = LaunchctlServiceController(
        label: "com.hivengine.speed-v1",
        plistPath: tmpDir.appendingPathComponent("missing.plist"),
        uid: 501,
        runner: startRunner
    )
    var threwMissing = false
    do {
        try await missingController.startService()
    } catch LaunchctlError.missingPlist {
        threwMissing = true
    }
    try expect(threwMissing, "expected LaunchctlError.missingPlist")
}

// MARK: - 5. StateMachine tests

func testStateMachine() throws {
    let readyStats = StatsSnapshot(
        state: "ready",
        model: "inkling2",
        fingerprint: "fp",
        uptimeSeconds: 100,
        runningSlots: 0,
        waitingSlots: 0,
        totalSlots: 2,
        footprintBytes: 1000,
        budgetBytes: 2000,
        decodeTokPerSec: 12.5,
        cacheHitPercent: 50.0
    )
    let loadingStats = StatsSnapshot(
        state: "loading",
        model: "inkling2",
        fingerprint: "fp",
        uptimeSeconds: 2,
        runningSlots: 0,
        waitingSlots: 0,
        totalSlots: 2,
        footprintBytes: nil,
        budgetBytes: 2000,
        decodeTokPerSec: 0,
        cacheHitPercent: nil
    )
    let stoppingStats = StatsSnapshot(
        state: "stopping",
        model: "inkling2",
        fingerprint: "fp",
        uptimeSeconds: 101,
        runningSlots: 0,
        waitingSlots: 0,
        totalSlots: 2,
        footprintBytes: 1000,
        budgetBytes: 2000,
        decodeTokPerSec: 0,
        cacheHitPercent: nil
    )

    try expectEqual(
        resolvePhase(launchd: .loaded(pid: 1, state: "running"), stats: readyStats, pendingTransition: nil, lastError: nil),
        .running(readyStats)
    )
    try expectEqual(
        resolvePhase(launchd: .loaded(pid: 1, state: "running"), stats: nil, pendingTransition: nil, lastError: nil),
        .loading(nil)
    )
    try expectEqual(
        resolvePhase(launchd: .loaded(pid: 1, state: "running"), stats: loadingStats, pendingTransition: nil, lastError: nil),
        .loading(loadingStats)
    )
    try expectEqual(
        resolvePhase(launchd: .loaded(pid: 1, state: "running"), stats: stoppingStats, pendingTransition: nil, lastError: nil),
        .stopping(stoppingStats)
    )
    try expectEqual(
        resolvePhase(launchd: .unloaded, stats: nil, pendingTransition: nil, lastError: nil),
        .paused
    )
    try expectEqual(
        resolvePhase(launchd: .unloaded, stats: readyStats, pendingTransition: nil, lastError: nil),
        .externalRunning(readyStats)
    )
    try expectEqual(
        resolvePhase(launchd: .unloaded, stats: nil, pendingTransition: .starting, lastError: nil),
        .starting
    )
    try expectEqual(
        resolvePhase(launchd: .loaded(pid: 1, state: "running"), stats: readyStats, pendingTransition: .pausing, lastError: nil),
        .pausing
    )
    try expectEqual(
        resolvePhase(launchd: .unloaded, stats: nil, pendingTransition: nil, lastError: "boot failed"),
        .error("boot failed")
    )

    try expectEqual(shouldStopServiceOnQuit(phase: .running(readyStats), launchd: .loaded(pid: 1, state: "running")), true)
    try expectEqual(shouldStopServiceOnQuit(phase: .paused, launchd: .unloaded), false)
    try expectEqual(shouldStopServiceOnQuit(phase: .externalRunning(readyStats), launchd: .unloaded), false)
}

// MARK: - 5b. Launch config formatting, store & pending-restart tests

func testLaunchConfigFormatAndStore() throws {
    // Formatting
    try expectEqual(LaunchConfigFormat.formatContextTokens(32_768), "32K")
    try expectEqual(LaunchConfigFormat.formatContextTokens(131_072), "128K")
    try expectEqual(LaunchConfigFormat.formatContextTokens(1_048_576), "1M")
    try expectEqual(LaunchConfigFormat.formatContextTokens(200_000), "200,000")

    // Parsing slots
    try expectEqual(LaunchConfigFormat.parseSlots(" 1 "), 1)
    try expectEqual(LaunchConfigFormat.parseSlots("64"), 64)
    try expect(LaunchConfigFormat.parseSlots("0") == nil, "0 slots invalid")
    try expect(LaunchConfigFormat.parseSlots("65") == nil, "65 slots invalid")
    try expect(LaunchConfigFormat.parseSlots("abc") == nil, "non-numeric slots invalid")

    // Parsing context tokens
    try expectEqual(LaunchConfigFormat.parseContextTokens("131,072"), 131_072)
    try expectEqual(LaunchConfigFormat.parseContextTokens("128k"), 131_072)
    try expectEqual(LaunchConfigFormat.parseContextTokens("256K"), 262_144)
    try expectEqual(LaunchConfigFormat.parseContextTokens("1M"), 1_048_576)
    try expect(LaunchConfigFormat.parseContextTokens("0") == nil, "0 ctx invalid")
    try expect(LaunchConfigFormat.parseContextTokens("2M") == nil, "2M ctx invalid")
    try expect(LaunchConfigFormat.parseContextTokens("99999999999999999999K") == nil, "overflow invalid")
    try expect(LaunchConfigFormat.parseContextTokens("nope") == nil, "garbage invalid")

    // ProgramArguments updating: in-place two-token replacement, dedupe, append-when-missing.
    let replaced = try LaunchConfigStore.updatingProgramArguments(
        ["/bin/hivengine", "--serve", "--ctx-size=65536", "--kv-dtype", "q8", "--ctx-size", "32768", "--max-concurrent", "2"],
        slots: 4,
        ctxSize: 131_072
    )
    try expectEqual(
        replaced,
        ["/bin/hivengine", "--serve", "--ctx-size", "131072", "--kv-dtype", "q8", "--max-concurrent", "4"]
    )

    let appended = try LaunchConfigStore.updatingProgramArguments(
        ["/bin/hivengine", "--serve", "--model", "/pack"],
        slots: 6,
        ctxSize: 262_144
    )
    try expectEqual(
        appended,
        ["/bin/hivengine", "--serve", "--model", "/pack", "--max-concurrent", "6", "--ctx-size", "262144"]
    )

    // Out of range rejection
    var threwSlots = false
    do {
        _ = try LaunchConfigStore.updatingProgramArguments(["/bin/hivengine"], slots: 0, ctxSize: 32_768)
    } catch LaunchConfigError.invalidSlots(0) {
        threwSlots = true
    }
    try expect(threwSlots, "expected LaunchConfigError.invalidSlots")

    var threwCtx = false
    do {
        _ = try LaunchConfigStore.updatingProgramArguments(["/bin/hivengine"], slots: 1, ctxSize: 2_000_000)
    } catch LaunchConfigError.invalidCtxSize(2_000_000) {
        threwCtx = true
    }
    try expect(threwCtx, "expected LaunchConfigError.invalidCtxSize")

    // Temp plist save + round-trip preserving all other keys
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("hivengine-menu-save-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let plistURL = tmpDir.appendingPathComponent("com.hivengine.speed-v1.plist")
    let initialPlist: [String: Any] = [
        "Label": "com.hivengine.speed-v1",
        "ProgramArguments": [
            "/Users/inference/hive-exl3-data/builds/hivengine-main-1437125",
            "--serve",
            "--model",
            "/Users/inference/hive-exl3-data/packs/inkling2-hrnax-speed-v1",
            "--ctx-size",
            "1048576",
            "--max-concurrent",
            "2",
            "--kv-dtype",
            "q8",
            "--max-resident-mem",
            "72GB",
        ],
        "EnvironmentVariables": ["HOME": "/Users/inference"],
        "RunAtLoad": true,
        "KeepAlive": true,
        "StandardOutPath": "\(tmpDir.path)/out.log",
        "StandardErrorPath": "\(tmpDir.path)/err.log",
    ]
    let initialData = try PropertyListSerialization.data(fromPropertyList: initialPlist, format: .xml, options: 0)
    try initialData.write(to: plistURL)

    try LaunchConfigStore.save(plistURL: plistURL, slots: 4, ctxSize: 524_288)
    let reloaded = ServiceConfig.load(plistURL: plistURL, labelOverride: nil, env: [:], homeDirectory: tmpDir)
    try expectEqual(reloaded.slots, 4)
    try expectEqual(reloaded.ctxSize, 524_288)
    try expectEqual(reloaded.modelFallbackName, "inkling2-hrnax-speed-v1")

    let savedRaw = try PropertyListSerialization.propertyList(from: Data(contentsOf: plistURL), options: [], format: nil) as! [String: Any]
    try expectEqual(savedRaw["RunAtLoad"] as? Bool, true)
    try expectEqual(savedRaw["KeepAlive"] as? Bool, true)
    try expectEqual((savedRaw["EnvironmentVariables"] as? [String: String])?["HOME"], "/Users/inference")
    let savedArgs = savedRaw["ProgramArguments"] as! [String]
    try expect(savedArgs.contains("--kv-dtype") && savedArgs.contains("q8"), "preserved --kv-dtype")
    try expect(savedArgs.contains("--max-resident-mem") && savedArgs.contains("72GB"), "preserved --max-resident-mem")

    // hasPendingConfigRestart
    let matchingStats = StatsSnapshot(
        state: "ready",
        model: "inkling2",
        fingerprint: "fp",
        uptimeSeconds: 10,
        runningSlots: 0,
        waitingSlots: 0,
        totalSlots: 4,
        ctxSize: 524_288,
        footprintBytes: 1000,
        budgetBytes: 2000,
        decodeTokPerSec: 0,
        cacheHitPercent: nil
    )
    try expectEqual(hasPendingConfigRestart(phase: .running(matchingStats), config: reloaded), false)
    try expectEqual(hasPendingConfigRestart(phase: .paused, config: reloaded), false)
    try expectEqual(hasPendingConfigRestart(phase: .externalRunning(matchingStats), config: reloaded), false)

    let diffSlotsStats = StatsSnapshot(
        state: "ready",
        model: "inkling2",
        fingerprint: "fp",
        uptimeSeconds: 10,
        runningSlots: 0,
        waitingSlots: 0,
        totalSlots: 2,
        ctxSize: 524_288,
        footprintBytes: 1000,
        budgetBytes: 2000,
        decodeTokPerSec: 0,
        cacheHitPercent: nil
    )
    try expectEqual(hasPendingConfigRestart(phase: .running(diffSlotsStats), config: reloaded), true)
    try expectEqual(hasPendingConfigRestart(phase: .loading(diffSlotsStats), config: reloaded), true)

    let diffCtxStats = StatsSnapshot(
        state: "ready",
        model: "inkling2",
        fingerprint: "fp",
        uptimeSeconds: 10,
        runningSlots: 0,
        waitingSlots: 0,
        totalSlots: 4,
        ctxSize: 1_048_576,
        footprintBytes: 1000,
        budgetBytes: 2000,
        decodeTokPerSec: 0,
        cacheHitPercent: nil
    )
    try expectEqual(hasPendingConfigRestart(phase: .running(diffCtxStats), config: reloaded), true)
}

// MARK: - 6. LoginItemController tests

func testLoginItemController() throws {
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("hivengine-menu-login-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let login = LoginItemController(
        launchAgentsDir: tmpDir,
        executablePath: "/Users/inference/Applications/HivengineMenu.app/Contents/MacOS/HivengineMenu"
    )
    try expectEqual(login.isEnabled(), false)

    try login.setEnabled(true)
    try expectEqual(login.isEnabled(), true)

    let data = try Data(contentsOf: login.plistURL)
    let raw = try PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any]
    try expectEqual(raw?["Label"] as? String, "com.hivengine.menubar")
    try expectEqual(raw?["RunAtLoad"] as? Bool, true)
    try expectEqual(raw?["KeepAlive"] as? Bool, false)
    try expectEqual(raw?["LimitLoadToSessionType"] as? String, "Aqua")

    try login.setEnabled(false)
    try expectEqual(login.isEnabled(), false)
    // Idempotent removal when already absent.
    try login.setEnabled(false)
}

// MARK: - 7. Loopback HTTPStatsClient test

func testLoopbackHTTPStatsClient() async throws {
    guard let portStr = ProcessInfo.processInfo.environment["HIVENGINE_TEST_PORT"],
          let port = Int(portStr) else {
        throw TestFailure(description: "HIVENGINE_TEST_PORT not set")
    }
    let key = ProcessInfo.processInfo.environment["HIVENGINE_TEST_KEY"] ?? "test-secret"
    let cfg = ServiceConfig(
        label: "com.hivengine.test",
        plistPath: URL(fileURLWithPath: "/tmp/nonexistent.plist"),
        host: "127.0.0.1",
        port: port,
        modelFallbackName: "fallback",
        apiKey: key,
        stdoutLogPath: URL(fileURLWithPath: "/tmp/out.log"),
        stderrLogPath: URL(fileURLWithPath: "/tmp/err.log")
    )
    let client = HTTPStatsClient()
    let snap = await client.fetch(from: cfg)
    try expect(snap != nil, "expected HTTPStatsClient to decode loopback /stats")
    try expectEqual(snap?.state, "ready")
    try expectEqual(snap?.model, "loopback-inkling2")
    try expectEqual(snap?.runningSlots, 1)
    try expectEqual(snap?.totalSlots, 2)
    try expectEqual(snap?.ctxSize, 1_048_576)
    try expect(abs((snap?.decodeTokPerSec ?? 0) - 25.0) < 0.01, "expected 25.0 tok/s from loopback")

    // Wrong API key should get 401 -> nil.
    let badCfg = ServiceConfig(
        label: cfg.label,
        plistPath: cfg.plistPath,
        host: cfg.host,
        port: cfg.port,
        modelFallbackName: cfg.modelFallbackName,
        apiKey: "wrong-key",
        stdoutLogPath: cfg.stdoutLogPath,
        stderrLogPath: cfg.stderrLogPath
    )
    let badSnap = await client.fetch(from: badCfg)
    try expect(badSnap == nil, "expected 401 response to yield nil")
}

// MARK: - 8. RamEstimator tests

func testRamEstimator() throws {
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("hivengine-menu-ram-\(UUID().uuidString)", isDirectory: true)
    let packDir = tmpDir.appendingPathComponent("pack", isDirectory: true)
    let dflashDir = packDir.appendingPathComponent("dflash2", isDirectory: true)
    try FileManager.default.createDirectory(at: dflashDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let packConfig = """
    {
      "text_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window_size": 1024,
        "sconv_kernel_size": 4,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3 }
      },
      "vision_config": {}
    }
    """
    try Data(packConfig.utf8).write(to: packDir.appendingPathComponent("config.json"))

    let shardURL = packDir.appendingPathComponent("model.safetensors")
    FileManager.default.createFile(atPath: shardURL.path, contents: nil)
    let fh = try FileHandle(forWritingTo: shardURL)
    try fh.truncate(atOffset: 14_800_000_000)
    try fh.close()

    let drafterCfg = """
    {
      "num_hidden_layers": 5,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "sliding_window": 2048,
      "hidden_size": 2304
    }
    """
    try Data(drafterCfg.utf8).write(to: dflashDir.appendingPathComponent("config.json"))
    let drafterTargetURL = tmpDir.appendingPathComponent("real-drafter.safetensors")
    FileManager.default.createFile(atPath: drafterTargetURL.path, contents: nil)
    let dfh = try FileHandle(forWritingTo: drafterTargetURL)
    try dfh.truncate(atOffset: 990_000_000)
    try dfh.close()
    try FileManager.default.createSymbolicLink(at: dflashDir.appendingPathComponent("model.safetensors"), withDestinationURL: drafterTargetURL)

    let hvIds = Array(0..<1000)
    try JSONEncoder().encode(hvIds).write(to: dflashDir.appendingPathComponent("hot_vocab.json"))

    let cfg = ServiceConfig(
        label: "com.hivengine.speed-v1",
        plistPath: tmpDir.appendingPathComponent("dummy.plist"),
        host: "127.0.0.1",
        port: 18661,
        slots: 2,
        ctxSize: 1_048_576,
        modelPath: packDir,
        modelFallbackName: "pack",
        kvDtype: "q8",
        actDtype: "f16",
        drafterDtype: "i8",
        noDrafter: false,
        prefillChunk: 2048,
        maxResidentMemBytes: 72 * 1_073_741_824,
        apiKey: nil,
        stdoutLogPath: tmpDir.appendingPathComponent("out.log"),
        stderrLogPath: tmpDir.appendingPathComponent("err.log")
    )

    let geom = RamEstimator.loadGeometry(from: cfg)
    try expect(geom != nil, "expected PackGeometry to load")
    let g = geom!
    try expectEqual(g.fullVisits, 8)
    try expectEqual(g.slidingVisits, 40)
    try expectEqual(g.hasVision, true)
    let expectedDrafterWeights: UInt64 = 990_000_000 / 2
    let expectedHotVocabWeights: UInt64 = 1000 * (2304 / 2 + 6)
    let expectedWeights: UInt64 = 14_800_000_000 + expectedDrafterWeights + expectedHotVocabWeights
    try expectEqual(g.weightsBytes, expectedWeights)

    let est2x1M = RamEstimator.estimate(geometry: g, config: cfg, slots: 2, ctxSize: 1_048_576)
    try expectEqual(est2x1M.scratchBytes, (5 << 29) + (1 << 30))
    try expectEqual(est2x1M.safetyBytes, 1 << 30)
    let stateGiB = Double(est2x1M.stateBytes) / 1_073_741_824.0
    try expect(abs(stateGiB - 38.27) < 0.05, "expected ~38.27 GiB state for 2x1M Q8, got \(stateGiB)")
    try expectEqual(est2x1M.exceedsBudget, false)
    try expect(RamEstimator.formatLine(est2x1M).contains("(budget 72.0 GiB)"), "expected budget text")

    let est4x1M = RamEstimator.estimate(geometry: g, config: cfg, slots: 4, ctxSize: 1_048_576)
    try expectEqual(est4x1M.exceedsBudget, true)
    try expect(RamEstimator.formatLine(est4x1M).contains("exceeds 72.0 GiB budget"), "expected exceeds budget warning")

    let est4x256K = RamEstimator.estimate(geometry: g, config: cfg, slots: 4, ctxSize: 262_144)
    try expectEqual(est4x256K.exceedsBudget, false)

    let cfgBf16 = ServiceConfig(
        label: cfg.label, plistPath: cfg.plistPath, host: cfg.host, port: cfg.port,
        slots: 2, ctxSize: 1_048_576, modelPath: packDir, modelFallbackName: "pack",
        kvDtype: "bf16", actDtype: "f16", drafterDtype: "i8", noDrafter: false,
        prefillChunk: 2048, maxResidentMemBytes: cfg.maxResidentMemBytes, apiKey: nil,
        stdoutLogPath: cfg.stdoutLogPath, stderrLogPath: cfg.stderrLogPath
    )
    let estBf16 = RamEstimator.estimate(geometry: g, config: cfgBf16, slots: 2, ctxSize: 1_048_576)
    try expect(estBf16.stateBytes > est2x1M.stateBytes * 17 / 10, "expected BF16 state to be nearly 2x Q8")
}

// MARK: - Runner

@main
struct TestRunner {
    static func main() async {
        let tests: [(String, () async throws -> Void)] = [
            ("Config load & fallbacks", { try testConfigLoadFromPlistAndFallbacks() }),
            ("StatsClient decode & formatting", { try testStatsDecodingAndFormatting() }),
            ("LaunchdController parse & lifecycle", testLaunchdParseAndLifecycle),
            ("StateMachine transitions & quit policy", { try testStateMachine() }),
            ("LaunchConfig format, store & restart check", { try testLaunchConfigFormatAndStore() }),
            ("RamEstimator geometry & bill scaling", { try testRamEstimator() }),
            ("LoginItemController plist lifecycle", { try testLoginItemController() }),
            ("HTTPStatsClient loopback", testLoopbackHTTPStatsClient),
        ]

        var passed = 0
        for (name, body) in tests {
            do {
                try await body()
                passed += 1
                print("PASS: \(name)")
            } catch {
                fputs("FAIL: \(name): \(error)\n", stderr)
                exit(1)
            }
        }
        print("All \(passed)/\(tests.count) HivengineMenu tests passed.")
    }
}
