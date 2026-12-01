import Darwin
import Foundation

public struct CommandResult: Sendable, Equatable {
    public let exitCode: Int32
    public let stdout: String
    public let stderr: String

    public init(exitCode: Int32, stdout: String, stderr: String) {
        self.exitCode = exitCode
        self.stdout = stdout
        self.stderr = stderr
    }
}

public protocol CommandRunning: Sendable {
    func run(executable: String, arguments: [String]) async throws -> CommandResult
}

public struct ProcessCommandRunner: CommandRunning {
    public init() {}

    public func run(executable: String, arguments: [String]) async throws -> CommandResult {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments

                let outPipe = Pipe()
                let errPipe = Pipe()
                process.standardOutput = outPipe
                process.standardError = errPipe

                do {
                    try process.run()
                } catch {
                    continuation.resume(throwing: error)
                    return
                }

                final class DataBox: @unchecked Sendable {
                    var data = Data()
                }
                let outBox = DataBox()
                let errBox = DataBox()
                let group = DispatchGroup()

                group.enter()
                DispatchQueue.global(qos: .userInitiated).async {
                    outBox.data = outPipe.fileHandleForReading.readDataToEndOfFile()
                    group.leave()
                }

                group.enter()
                DispatchQueue.global(qos: .userInitiated).async {
                    errBox.data = errPipe.fileHandleForReading.readDataToEndOfFile()
                    group.leave()
                }

                process.waitUntilExit()
                group.wait()

                let stdout = String(data: outBox.data, encoding: .utf8) ?? ""
                let stderr = String(data: errBox.data, encoding: .utf8) ?? ""
                continuation.resume(returning: CommandResult(
                    exitCode: process.terminationStatus,
                    stdout: stdout,
                    stderr: stderr
                ))
            }
        }
    }
}

public enum LaunchdStatus: Sendable, Equatable {
    case loaded(pid: Int?, state: String)
    case unloaded

    public var isLoaded: Bool {
        if case .loaded = self {
            return true
        }
        return false
    }
}

public enum LaunchctlError: LocalizedError, Equatable {
    case missingPlist(String)
    case commandFailed(action: String, exitCode: Int32, detail: String)
    case drainTimeout

    public var errorDescription: String? {
        switch self {
        case .missingPlist(let path):
            return "LaunchAgent plist not found at \(path)"
        case .commandFailed(let action, let code, let detail):
            if detail.isEmpty {
                return "launchctl \(action) failed (exit \(code))"
            }
            return "launchctl \(action) failed (exit \(code)): \(detail)"
        case .drainTimeout:
            return "Timed out waiting for service to unload"
        }
    }
}

public protocol ServiceControlling: Sendable {
    func status() async -> LaunchdStatus
    func pauseService() async throws
    func startService() async throws
}

public struct LaunchctlServiceController: ServiceControlling {
    private static let launchctlPath = "/bin/launchctl"

    public let label: String
    public let plistPath: URL
    public let uid: UInt32
    public let runner: any CommandRunning
    public let pollIntervalNanoseconds: UInt64
    public let pauseTimeoutSeconds: TimeInterval

    public var domainTarget: String {
        "gui/\(uid)"
    }

    public var serviceTarget: String {
        "gui/\(uid)/\(label)"
    }

    public init(
        label: String,
        plistPath: URL,
        uid: UInt32 = getuid(),
        runner: any CommandRunning = ProcessCommandRunner(),
        pollIntervalNanoseconds: UInt64 = 500_000_000,
        pauseTimeoutSeconds: TimeInterval = 25.0
    ) {
        self.label = label
        self.plistPath = plistPath
        self.uid = uid
        self.runner = runner
        self.pollIntervalNanoseconds = pollIntervalNanoseconds
        self.pauseTimeoutSeconds = pauseTimeoutSeconds
    }

    public static func parsePrintOutput(exitCode: Int32, stdout: String) -> LaunchdStatus {
        guard exitCode == 0 else {
            return .unloaded
        }
        var parsedState: String?
        var parsedPID: Int?
        for rawLine in stdout.split(separator: "\n", omittingEmptySubsequences: true) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.hasPrefix("state = ") {
                parsedState = String(line.dropFirst("state = ".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            } else if line.hasPrefix("pid = ") {
                let val = String(line.dropFirst("pid = ".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                parsedPID = Int(val)
            }
        }
        return .loaded(pid: parsedPID, state: parsedState ?? "loaded")
    }

    public func status() async -> LaunchdStatus {
        guard let result = try? await runner.run(
            executable: Self.launchctlPath,
            arguments: ["print", serviceTarget]
        ) else {
            return .unloaded
        }
        return Self.parsePrintOutput(exitCode: result.exitCode, stdout: result.stdout)
    }

    public func pauseService() async throws {
        let result = try await runner.run(
            executable: Self.launchctlPath,
            arguments: ["bootout", serviceTarget]
        )
        // 0 = booted out; 3 / 113 = already unloaded / not found in gui domain.
        if result.exitCode != 0 && result.exitCode != 3 && result.exitCode != 113 {
            let detail = firstNonEmptyLine(result.stderr, result.stdout)
            throw LaunchctlError.commandFailed(action: "bootout", exitCode: result.exitCode, detail: detail)
        }

        let deadline = Date().addingTimeInterval(pauseTimeoutSeconds)
        while Date() < deadline {
            if await status() == .unloaded {
                return
            }
            try await Task.sleep(nanoseconds: pollIntervalNanoseconds)
        }
        if await status() == .unloaded {
            return
        }
        throw LaunchctlError.drainTimeout
    }

    public func startService() async throws {
        guard FileManager.default.fileExists(atPath: plistPath.path) else {
            throw LaunchctlError.missingPlist(plistPath.path)
        }

        _ = try? await runner.run(
            executable: Self.launchctlPath,
            arguments: ["enable", serviceTarget]
        )

        let bootResult = try await runner.run(
            executable: Self.launchctlPath,
            arguments: ["bootstrap", domainTarget, plistPath.path]
        )
        if bootResult.exitCode == 0 {
            return
        }

        // If already bootstrapped (e.g. exit 5 / 37), kickstart instead of failing.
        if case .loaded = await status() {
            let kickResult = try await runner.run(
                executable: Self.launchctlPath,
                arguments: ["kickstart", serviceTarget]
            )
            if kickResult.exitCode == 0 {
                return
            }
            let detail = firstNonEmptyLine(kickResult.stderr, kickResult.stdout)
            throw LaunchctlError.commandFailed(action: "kickstart", exitCode: kickResult.exitCode, detail: detail)
        }

        let detail = firstNonEmptyLine(bootResult.stderr, bootResult.stdout)
        throw LaunchctlError.commandFailed(action: "bootstrap", exitCode: bootResult.exitCode, detail: detail)
    }

    private func firstNonEmptyLine(_ primary: String, _ secondary: String) -> String {
        for text in [primary, secondary] {
            for line in text.split(separator: "\n") {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    return trimmed
                }
            }
        }
        return ""
    }
}

public struct LoginItemController: Sendable {
    public static let label = "com.hivengine.menubar"

    public let launchAgentsDir: URL
    public let executablePath: String

    public var plistURL: URL {
        launchAgentsDir.appendingPathComponent("\(Self.label).plist", isDirectory: false)
    }

    public init(
        launchAgentsDir: URL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("LaunchAgents", isDirectory: true),
        executablePath: String = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Applications", isDirectory: true)
            .appendingPathComponent("HivengineMenu.app", isDirectory: true)
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("MacOS", isDirectory: true)
            .appendingPathComponent("HivengineMenu", isDirectory: false)
            .path
    ) {
        self.launchAgentsDir = launchAgentsDir
        self.executablePath = executablePath
    }

    public func isEnabled() -> Bool {
        FileManager.default.fileExists(atPath: plistURL.path)
    }

    public func setEnabled(_ enabled: Bool) throws {
        let fm = FileManager.default
        if enabled {
            try fm.createDirectory(at: launchAgentsDir, withIntermediateDirectories: true)
            let plist: [String: Any] = [
                "Label": Self.label,
                "ProgramArguments": [executablePath],
                "RunAtLoad": true,
                "KeepAlive": false,
                "LimitLoadToSessionType": "Aqua",
                "ProcessType": "Interactive",
            ]
            let data = try PropertyListSerialization.data(
                fromPropertyList: plist,
                format: .xml,
                options: 0
            )
            try data.write(to: plistURL, options: .atomic)
        } else if fm.fileExists(atPath: plistURL.path) {
            try fm.removeItem(at: plistURL)
        }
    }
}
