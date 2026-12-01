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
    public static let defaultSlots = 1
    public static let minSlots = 1
    public static let maxSlots = 64
    public static let defaultCtxSize: UInt64 = 32_768
    public static let minCtxSize: UInt64 = 1
    public static let maxCtxSize: UInt64 = 1_048_576
    public static let slotPresets: [Int] = [1, 2, 4, 6, 8]
    public static let ctxSizePresets: [UInt64] = [32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]

    public let label: String
    public let plistPath: URL
    public let host: String
    public let port: Int
    public let slots: Int
    public let ctxSize: UInt64
    public let modelPath: URL?
    public let modelFallbackName: String
    public let kvDtype: String
    public let actDtype: String
    public let drafterDtype: String
    public let noDrafter: Bool
    public let prefillChunk: Int
    public let maxResidentMemBytes: UInt64?
    public let apiKey: String?
    public let stdoutLogPath: URL
    public let stderrLogPath: URL

    public var totalContextTokens: UInt64 {
        UInt64(slots) * ctxSize
    }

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
        slots: Int = ServiceConfig.defaultSlots,
        ctxSize: UInt64 = ServiceConfig.defaultCtxSize,
        modelPath: URL? = nil,
        modelFallbackName: String,
        kvDtype: String = "bf16",
        actDtype: String = "f16",
        drafterDtype: String = "i8",
        noDrafter: Bool = false,
        prefillChunk: Int = 2048,
        maxResidentMemBytes: UInt64? = nil,
        apiKey: String?,
        stdoutLogPath: URL,
        stderrLogPath: URL
    ) {
        self.label = label
        self.plistPath = plistPath
        self.host = host
        self.port = port
        self.slots = slots
        self.ctxSize = ctxSize
        self.modelPath = modelPath
        self.modelFallbackName = modelFallbackName
        self.kvDtype = kvDtype
        self.actDtype = actDtype
        self.drafterDtype = drafterDtype
        self.noDrafter = noDrafter
        self.prefillChunk = prefillChunk
        self.maxResidentMemBytes = maxResidentMemBytes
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
        var slots = defaultSlots
        var ctxSize = defaultCtxSize
        var modelPath: URL?
        var modelFallbackName = "hivengine"
        var kvDtype = "bf16"
        var actDtype = "f16"
        var drafterDtype = "i8"
        var noDrafter = false
        var prefillChunk = 2048
        var maxResidentMemBytes: UInt64?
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
                if let s = parsed.slots { slots = s }
                if let c = parsed.ctxSize { ctxSize = c }
                if let mp = parsed.modelPath { modelPath = mp }
                if let m = parsed.modelName, !m.isEmpty { modelFallbackName = m }
                if let kv = parsed.kvDtype { kvDtype = kv }
                if let act = parsed.actDtype { actDtype = act }
                if let dd = parsed.drafterDtype { drafterDtype = dd }
                if parsed.noDrafter { noDrafter = true }
                if let pc = parsed.prefillChunk { prefillChunk = pc }
                if let mb = parsed.maxResidentMemBytes { maxResidentMemBytes = mb }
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
            slots: slots,
            ctxSize: ctxSize,
            modelPath: modelPath,
            modelFallbackName: modelFallbackName,
            kvDtype: kvDtype,
            actDtype: actDtype,
            drafterDtype: drafterDtype,
            noDrafter: noDrafter,
            prefillChunk: prefillChunk,
            maxResidentMemBytes: maxResidentMemBytes,
            apiKey: apiKey,
            stdoutLogPath: stdoutLogPath,
            stderrLogPath: stderrLogPath
        )
    }

    private struct ParsedProgramArgs {
        var host: String?
        var port: Int?
        var slots: Int?
        var ctxSize: UInt64?
        var modelPath: URL?
        var modelName: String?
        var kvDtype: String?
        var actDtype: String?
        var drafterDtype: String?
        var noDrafter = false
        var prefillChunk: Int?
        var maxResidentMemBytes: UInt64?
        var apiKeyEnvVar: String?
    }

    private static func parseProgramArguments(_ args: [String]) -> ParsedProgramArgs {
        var result = ParsedProgramArgs()
        var i = 0
        while i < args.count {
            let arg = args[i]
            if arg == "--no-drafter" {
                result.noDrafter = true
                i += 1
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--host", indexStep: &i) {
                result.host = value
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--port", indexStep: &i) {
                if let parsedPort = Int(value), (1...65535).contains(parsedPort) {
                    result.port = parsedPort
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--max-concurrent", indexStep: &i) {
                if let parsedSlots = Int(value), (minSlots...maxSlots).contains(parsedSlots) {
                    result.slots = parsedSlots
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--ctx-size", indexStep: &i) {
                if let parsedCtx = UInt64(value), (minCtxSize...maxCtxSize).contains(parsedCtx) {
                    result.ctxSize = parsedCtx
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--model", indexStep: &i) {
                let expanded = NSString(string: value).expandingTildeInPath
                if !expanded.isEmpty {
                    let url = URL(fileURLWithPath: expanded)
                    result.modelPath = url
                    let base = url.lastPathComponent
                    if !base.isEmpty {
                        result.modelName = base
                    }
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--kv-dtype", indexStep: &i) {
                result.kvDtype = value.lowercased()
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--act-dtype", indexStep: &i) {
                result.actDtype = value.lowercased()
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--drafter-dtype", indexStep: &i) {
                result.drafterDtype = value.lowercased()
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--prefill-chunk", indexStep: &i) {
                if let parsedChunk = Int(value), parsedChunk > 0 {
                    result.prefillChunk = parsedChunk
                }
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--max-resident-mem", indexStep: &i) {
                result.maxResidentMemBytes = parseResidentMemGB(value)
            } else if let value = flagValue(arg, next: i + 1 < args.count ? args[i + 1] : nil, flag: "--api-key-env", indexStep: &i) {
                result.apiKeyEnvVar = value
            } else {
                i += 1
            }
        }
        return result
    }

    private static func parseResidentMemGB(_ raw: String) -> UInt64? {
        guard raw.hasSuffix("GB") else { return nil }
        let digits = String(raw.dropLast(2))
        guard !digits.isEmpty, digits.allSatisfy(\.isASCII), digits.allSatisfy(\.isNumber),
              let gb = UInt64(digits), (1...4096).contains(gb) else {
            return nil
        }
        return gb * 1_073_741_824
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

public enum LaunchConfigFormat {
    public static func formatContextTokens(_ tokens: UInt64) -> String {
        if tokens == 1_048_576 {
            return "1M"
        }
        if tokens >= 1_024 && tokens % 1_024 == 0 {
            return "\(tokens / 1_024)K"
        }
        return formatDecimal(tokens)
    }

    public static func formatDecimal(_ value: UInt64) -> String {
        let digits = String(value)
        var out = ""
        for (idx, ch) in digits.reversed().enumerated() {
            if idx > 0 && idx % 3 == 0 {
                out.append(",")
            }
            out.append(ch)
        }
        return String(out.reversed())
    }

    public static func parseSlots(_ raw: String) -> Int? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.allSatisfy(\.isASCII), trimmed.allSatisfy(\.isNumber),
              let val = Int(trimmed),
              (ServiceConfig.minSlots...ServiceConfig.maxSlots).contains(val) else {
            return nil
        }
        return val
    }

    public static func parseContextTokens(_ raw: String) -> UInt64? {
        let cleaned = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: ",", with: "")
            .replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: " ", with: "")
        guard !cleaned.isEmpty else {
            return nil
        }

        let multiplier: UInt64
        let numberPart: String
        if cleaned.hasSuffix("K") || cleaned.hasSuffix("k") {
            multiplier = 1_024
            numberPart = String(cleaned.dropLast())
        } else if cleaned.hasSuffix("M") || cleaned.hasSuffix("m") {
            multiplier = 1_048_576
            numberPart = String(cleaned.dropLast())
        } else {
            multiplier = 1
            numberPart = cleaned
        }

        guard !numberPart.isEmpty,
              numberPart.allSatisfy(\.isASCII),
              numberPart.allSatisfy(\.isNumber),
              let base = UInt64(numberPart) else {
            return nil
        }

        let (total, overflow) = base.multipliedReportingOverflow(by: multiplier)
        guard !overflow, (ServiceConfig.minCtxSize...ServiceConfig.maxCtxSize).contains(total) else {
            return nil
        }
        return total
    }
}

public enum LaunchConfigError: LocalizedError, Equatable {
    case missingPlist(String)
    case invalidPlist(String)
    case invalidSlots(Int)
    case invalidCtxSize(UInt64)

    public var errorDescription: String? {
        switch self {
        case .missingPlist(let path):
            return "LaunchAgent plist not found at \(path)"
        case .invalidPlist(let detail):
            return "Invalid LaunchAgent plist: \(detail)"
        case .invalidSlots(let slots):
            return "Slots must be between \(ServiceConfig.minSlots) and \(ServiceConfig.maxSlots) (got \(slots))"
        case .invalidCtxSize(let ctx):
            return "Context size must be between \(ServiceConfig.minCtxSize) and \(ServiceConfig.maxCtxSize) (got \(ctx))"
        }
    }
}

public enum LaunchConfigStore {
    public static func updatingProgramArguments(_ args: [String], slots: Int, ctxSize: UInt64) throws -> [String] {
        guard (ServiceConfig.minSlots...ServiceConfig.maxSlots).contains(slots) else {
            throw LaunchConfigError.invalidSlots(slots)
        }
        guard (ServiceConfig.minCtxSize...ServiceConfig.maxCtxSize).contains(ctxSize) else {
            throw LaunchConfigError.invalidCtxSize(ctxSize)
        }

        var updated: [String] = []
        updated.reserveCapacity(args.count + 4)
        var wroteSlots = false
        var wroteCtxSize = false

        var i = 0
        while i < args.count {
            let arg = args[i]
            if arg == "--max-concurrent" {
                if !wroteSlots {
                    updated.append("--max-concurrent")
                    updated.append("\(slots)")
                    wroteSlots = true
                }
                i += (i + 1 < args.count && !args[i + 1].hasPrefix("--")) ? 2 : 1
            } else if arg.hasPrefix("--max-concurrent=") {
                if !wroteSlots {
                    updated.append("--max-concurrent")
                    updated.append("\(slots)")
                    wroteSlots = true
                }
                i += 1
            } else if arg == "--ctx-size" {
                if !wroteCtxSize {
                    updated.append("--ctx-size")
                    updated.append("\(ctxSize)")
                    wroteCtxSize = true
                }
                i += (i + 1 < args.count && !args[i + 1].hasPrefix("--")) ? 2 : 1
            } else if arg.hasPrefix("--ctx-size=") {
                if !wroteCtxSize {
                    updated.append("--ctx-size")
                    updated.append("\(ctxSize)")
                    wroteCtxSize = true
                }
                i += 1
            } else {
                updated.append(arg)
                i += 1
            }
        }

        if !wroteSlots {
            updated.append("--max-concurrent")
            updated.append("\(slots)")
        }
        if !wroteCtxSize {
            updated.append("--ctx-size")
            updated.append("\(ctxSize)")
        }

        return updated
    }

    public static func save(plistURL: URL, slots: Int, ctxSize: UInt64) throws {
        guard (ServiceConfig.minSlots...ServiceConfig.maxSlots).contains(slots) else {
            throw LaunchConfigError.invalidSlots(slots)
        }
        guard (ServiceConfig.minCtxSize...ServiceConfig.maxCtxSize).contains(ctxSize) else {
            throw LaunchConfigError.invalidCtxSize(ctxSize)
        }
        guard FileManager.default.fileExists(atPath: plistURL.path) else {
            throw LaunchConfigError.missingPlist(plistURL.path)
        }

        let data: Data
        do {
            data = try Data(contentsOf: plistURL)
        } catch {
            throw LaunchConfigError.invalidPlist(error.localizedDescription)
        }

        guard var plist = try? PropertyListSerialization.propertyList(
            from: data,
            options: [],
            format: nil
        ) as? [String: Any] else {
            throw LaunchConfigError.invalidPlist("root is not a dictionary")
        }

        guard let args = plist["ProgramArguments"] as? [String] else {
            throw LaunchConfigError.invalidPlist("missing ProgramArguments array")
        }

        plist["ProgramArguments"] = try updatingProgramArguments(args, slots: slots, ctxSize: ctxSize)

        let xmlData = try PropertyListSerialization.data(
            fromPropertyList: plist,
            format: .xml,
            options: 0
        )
        try xmlData.write(to: plistURL, options: .atomic)
    }
}
