import Foundation

public struct CLIOptions: Sendable, Equatable {
    public let plistURL: URL?
    public let labelOverride: String?
    public let allowMultiple: Bool

    public init(plistURL: URL? = nil, labelOverride: String? = nil, allowMultiple: Bool = false) {
        self.plistURL = plistURL
        self.labelOverride = labelOverride
        self.allowMultiple = allowMultiple
    }

    public static func parse(arguments: [String]) -> CLIOptions {
        var plistURL: URL?
        var labelOverride: String?
        var allowMultiple = false

        var i = 1
        while i < arguments.count {
            let arg = arguments[i]
            if arg == "--plist", i + 1 < arguments.count {
                plistURL = URL(fileURLWithPath: NSString(string: arguments[i + 1]).expandingTildeInPath)
                i += 2
            } else if arg.hasPrefix("--plist=") {
                let value = String(arg.dropFirst("--plist=".count))
                plistURL = URL(fileURLWithPath: NSString(string: value).expandingTildeInPath)
                i += 1
            } else if arg == "--label", i + 1 < arguments.count {
                labelOverride = arguments[i + 1]
                i += 2
            } else if arg.hasPrefix("--label=") {
                labelOverride = String(arg.dropFirst("--label=".count))
                i += 1
            } else if arg == "--allow-multiple" {
                allowMultiple = true
                i += 1
            } else {
                i += 1
            }
        }
        return CLIOptions(plistURL: plistURL, labelOverride: labelOverride, allowMultiple: allowMultiple)
    }
}

public struct ServiceConfig: Sendable, Equatable {
    public static let defaultLabel = "com.hivengine.speed-v1"
    public static let defaultHost = "127.0.0.1"
    public static let defaultPort = 18661

    public let label: String
    public let plistPath: URL
    public let host: String
    public let port: Int
    public let modelFallbackName: String
    public let apiKey: String?
    public let stdoutLogPath: URL
    public let stderrLogPath: URL

    public var logsDir: URL {
        stderrLogPath.deletingLastPathComponent()
    }

    public var connectHost: String {
        if host == "0.0.0.0" || host == "::" || host.isEmpty {
            return Self.defaultHost
        }
        return host
    }

    public var displayAddress: String {
        "\(connectHost):\(port)"
    }

    public var statsURL: URL {
        URL(string: "http://\(connectHost):\(port)/stats")!
    }

    public var dashboardURL: URL {
        URL(string: "http://\(connectHost):\(port)/dashboard")!
    }

    public init(
        label: String,
        plistPath: URL,
        host: String,
        port: Int,
        modelFallbackName: String,
        apiKey: String?,
        stdoutLogPath: URL,
        stderrLogPath: URL
    ) {
        self.label = label
        self.plistPath = plistPath
        self.host = host
        self.port = port
        self.modelFallbackName = modelFallbackName
        self.apiKey = apiKey
        self.stdoutLogPath = stdoutLogPath
        self.stderrLogPath = stderrLogPath
    }

    public static func defaultPlistURL(homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser) -> URL {
        homeDirectory
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("LaunchAgents", isDirectory: true)
            .appendingPathComponent("\(defaultLabel).plist", isDirectory: false)
    }

    public static func load(
        plistURL: URL? = nil,
        labelOverride: String? = nil,
        env: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> ServiceConfig {
        let resolvedPlistURL: URL
        if let plistURL {
            resolvedPlistURL = plistURL
        } else if let envPath = env["HIVENGINE_MENU_PLIST"], !envPath.isEmpty {
            resolvedPlistURL = URL(fileURLWithPath: NSString(string: envPath).expandingTildeInPath)
        } else {
            resolvedPlistURL = defaultPlistURL(homeDirectory: homeDirectory)
        }

        let defaultLogsDir = homeDirectory
            .appendingPathComponent(".hivengine", isDirectory: true)
            .appendingPathComponent("logs", isDirectory: true)
        var label = defaultLabel
        var host = defaultHost
        var port = defaultPort
        var modelFallbackName = "hivengine"
        var apiKeyEnvVar: String?
        var plistEnv: [String: String] = [:]
        var stdoutLogPath = defaultLogsDir.appendingPathComponent("hivengine-speed-v1.out.log")
        var stderrLogPath = defaultLogsDir.appendingPathComponent("hivengine-speed-v1.err.log")

        if let data = try? Data(contentsOf: resolvedPlistURL),
           let raw = try? PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any] {
            if let plistLabel = raw["Label"] as? String, !plistLabel.isEmpty {
                label = plistLabel
            }
            if let envDict = raw["EnvironmentVariables"] as? [String: Any] {
                for (k, v) in envDict {
                    if let str = v as? String {
                        plistEnv[k] = str
                    }
                }
            }
            if let outStr = raw["StandardOutPath"] as? String, !outStr.isEmpty {
                stdoutLogPath = URL(fileURLWithPath: NSString(string: outStr).expandingTildeInPath)
            }
            if let errStr = raw["StandardErrorPath"] as? String, !errStr.isEmpty {
                stderrLogPath = URL(fileURLWithPath: NSString(string: errStr).expandingTildeInPath)
            }
            if let args = raw["ProgramArguments"] as? [String] {
                let parsed = parseProgramArguments(args)
                if let h = parsed.host, !h.isEmpty { host = h }
                if let p = parsed.port { port = p }
                if let m = parsed.modelName, !m.isEmpty { modelFallbackName = m }
                apiKeyEnvVar = parsed.apiKeyEnvVar
            }
        }

        if let labelOverride, !labelOverride.isEmpty {
            label = labelOverride
        }

        let apiKey: String?
        if let varName = apiKeyEnvVar, !varName.isEmpty {
            let candidate = plistEnv[varName] ?? env[varName]
            apiKey = (candidate?.isEmpty == false) ? candidate : nil
        } else {
            apiKey = nil
        }

        return ServiceConfig(
            label: label,
            plistPath: resolvedPlistURL,
            host: host,
            port: port,
            modelFallbackName: modelFallbackName,
            apiKey: apiKey,
            stdoutLogPath: stdoutLogPath,
            stderrLogPath: stderrLogPath
        )
    }

    private struct ParsedProgramArgs {
        var host: String?
        var port: Int?
        var modelName: String?
        var apiKeyEnvVar: String?
    }

    private static func parseProgramArguments(_ args: [String]) -> ParsedProgramArgs {
        var result = ParsedProgramArgs()
        var i = 0
        while i < args.count {
            let arg = args[i]
            if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--host", indexStep: &i) {
                result.host = value
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--port", indexStep: &i) {
                if let parsedPort = Int(value), (1...65535).contains(parsedPort) {
                    result.port = parsedPort
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--model", indexStep: &i) {
                let base = URL(fileURLWithPath: value).lastPathComponent
                if !base.isEmpty {
                    result.modelName = base
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--api-key-env", indexStep: &i) {
                result.apiKeyEnvVar = value
            } else {
                i += 1
            }
        }
        return result
    }

    private static func flagValue(_ arg: String, next: String?, flag: String, indexStep: inout Int) -> String? {
        if arg == flag {
            if let next {
                indexStep += 2
                return next
            }
            indexStep += 1
            return nil
        }
        let prefix = "\(flag)="
        if arg.hasPrefix(prefix) {
            indexStep += 1
            return String(arg.dropFirst(prefix.count))
        }
        return nil
    }
}
