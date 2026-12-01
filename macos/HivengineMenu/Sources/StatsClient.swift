import Foundation

public struct StatsSnapshot: Sendable, Equatable {
    public let state: String
    public let model: String
    public let fingerprint: String
    public let uptimeSeconds: UInt64
    public let runningSlots: UInt64
    public let waitingSlots: UInt64
    public let totalSlots: UInt64
    public let ctxSize: UInt64
    public let footprintBytes: UInt64?
    public let budgetBytes: UInt64?
    public let decodeTokPerSec: Double
    public let cacheHitPercent: Double?

    public init(
        state: String,
        model: String,
        fingerprint: String,
        uptimeSeconds: UInt64,
        runningSlots: UInt64,
        waitingSlots: UInt64,
        totalSlots: UInt64,
        ctxSize: UInt64 = 0,
        footprintBytes: UInt64?,
        budgetBytes: UInt64?,
        decodeTokPerSec: Double,
        cacheHitPercent: Double?
    ) {
        self.state = state
        self.model = model
        self.fingerprint = fingerprint
        self.uptimeSeconds = uptimeSeconds
        self.runningSlots = runningSlots
        self.waitingSlots = waitingSlots
        self.totalSlots = totalSlots
        self.ctxSize = ctxSize
        self.footprintBytes = footprintBytes
        self.budgetBytes = budgetBytes
        self.decodeTokPerSec = decodeTokPerSec
        self.cacheHitPercent = cacheHitPercent
    }
}

public enum StatsFormatter {
    private static let bytesPerGiB = 1_073_741_824.0

    public static func formatGiB(_ bytes: UInt64) -> String {
        let gib = Double(bytes) / bytesPerGiB
        return String(format: "%.1f GiB", gib)
    }

    public static func formatMemory(footprint: UInt64?, budget: UInt64?) -> String {
        switch (footprint, budget) {
        case let (.some(fp), .some(b)) where b > 0:
            let fpGiB = Double(fp) / bytesPerGiB
            let bGiB = Double(b) / bytesPerGiB
            return String(format: "%.1f / %.1f GiB", fpGiB, bGiB)
        case let (.some(fp), _):
            return formatGiB(fp)
        default:
            return "—"
        }
    }

    public static func formatUptime(_ seconds: UInt64) -> String {
        if seconds < 60 {
            return "<1m"
        }
        let days = seconds / 86_400
        let hours = (seconds % 86_400) / 3_600
        let minutes = (seconds % 3_600) / 60
        if days > 0 {
            return "\(days)d \(hours)h"
        }
        if hours > 0 {
            return "\(hours)h \(minutes)m"
        }
        return "\(minutes)m"
    }

    public static func formatRate(_ tokPerSec: Double) -> String {
        let safe = (tokPerSec.isFinite && tokPerSec >= 0) ? tokPerSec : 0.0
        return String(format: "%.1f tok/s", safe)
    }

    public static func formatPercent(_ pct: Double?) -> String {
        guard let pct, pct.isFinite, pct >= 0 else {
            return "—"
        }
        return String(format: "%.1f%%", min(pct, 100.0))
    }
}

public protocol StatsFetching: Sendable {
    func fetch(from config: ServiceConfig) async -> StatsSnapshot?
}

public enum StatsParser {
    private enum JSONCell: Decodable {
        case number(Double)
        case null

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if container.decodeNil() {
                self = .null
            } else if let n = try? container.decode(Double.self) {
                self = .number(n)
            } else {
                self = .null
            }
        }

        var doubleValue: Double? {
            switch self {
            case .number(let v):
                return v.isFinite ? v : nil
            case .null:
                return nil
            }
        }
    }

    private struct RawStatsResponse: Decodable {
        let state: String
        let model: String
        let fingerprint: String?
        let uptime_s: UInt64?
        let config: RawConfig?
        let counters: RawCounters?
        let memory: RawMemory?
        let cache: RawCache?
        let history: RawHistory?
    }

    private struct RawConfig: Decodable {
        let slots: UInt64?
        let ctx_size: UInt64?
        let mem_budget_bytes: UInt64?
    }

    private struct RawCounters: Decodable {
        let slots: UInt64?
        let ctx_size: UInt64?
        let num_requests_running: UInt64?
        let num_requests_waiting: UInt64?
    }

    private struct RawMemory: Decodable {
        let footprint_bytes: UInt64?
    }

    private struct RawCache: Decodable {
        let prompt_tokens: UInt64?
        let cached_tokens: UInt64?
    }

    private struct RawHistory: Decodable {
        let columns: [String]
        let samples: [[JSONCell]]
    }

    public static func decode(_ data: Data) -> StatsSnapshot? {
        guard let raw = try? JSONDecoder().decode(RawStatsResponse.self, from: data) else {
            return nil
        }

        let runningSlots = raw.counters?.num_requests_running ?? 0
        let waitingSlots = raw.counters?.num_requests_waiting ?? 0
        let totalSlots = raw.counters?.slots ?? raw.config?.slots ?? 0
        let ctxSize = raw.counters?.ctx_size ?? raw.config?.ctx_size ?? 0

        let decodeTokPerSec = computeDecodeRate(history: raw.history)
        let cacheHitPercent: Double?
        if let prompt = raw.cache?.prompt_tokens, let cached = raw.cache?.cached_tokens, prompt > 0 {
            let pct = (Double(cached) / Double(prompt)) * 100.0
            cacheHitPercent = pct.isFinite ? pct : nil
        } else {
            cacheHitPercent = nil
        }

        return StatsSnapshot(
            state: raw.state,
            model: raw.model,
            fingerprint: raw.fingerprint ?? "",
            uptimeSeconds: raw.uptime_s ?? 0,
            runningSlots: runningSlots,
            waitingSlots: waitingSlots,
            totalSlots: totalSlots,
            ctxSize: ctxSize,
            footprintBytes: raw.memory?.footprint_bytes,
            budgetBytes: raw.config?.mem_budget_bytes,
            decodeTokPerSec: decodeTokPerSec,
            cacheHitPercent: cacheHitPercent
        )
    }

    private static func computeDecodeRate(history: RawHistory?) -> Double {
        guard let history,
              let tIdx = history.columns.firstIndex(of: "t_unix_ms"),
              let genIdx = history.columns.firstIndex(of: "generation_tokens_live"),
              history.samples.count >= 2
        else {
            return 0.0
        }

        let samples = history.samples
        let newest = samples[samples.count - 1]
        guard newest.count > max(tIdx, genIdx),
              let newestT = newest[tIdx].doubleValue,
              let newestGen = newest[genIdx].doubleValue
        else {
            return 0.0
        }

        // Prefer ~3s window matching the web dashboard hero card, falling back to oldest available.
        var earlierSample: [JSONCell]?
        for idx in stride(from: samples.count - 2, through: 0, by: -1) {
            let candidate = samples[idx]
            guard candidate.count > max(tIdx, genIdx),
                  let candT = candidate[tIdx].doubleValue,
                  candidate[genIdx].doubleValue != nil
            else {
                continue
            }
            earlierSample = candidate
            if newestT - candT >= 3_000.0 {
                break
            }
        }

        guard let earlier = earlierSample,
              let earlierT = earlier[tIdx].doubleValue,
              let earlierGen = earlier[genIdx].doubleValue
        else {
            return 0.0
        }

        let deltaMs = newestT - earlierT
        let deltaTokens = newestGen - earlierGen
        guard deltaMs > 0.0, deltaTokens >= 0.0 else {
            return 0.0
        }
        let rate = deltaTokens / (deltaMs / 1_000.0)
        return (rate.isFinite && rate >= 0.0) ? rate : 0.0
    }
}

public struct HTTPStatsClient: StatsFetching {
    private let session: URLSession

    public init() {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 1.5
        cfg.timeoutIntervalForResource = 2.0
        cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        self.session = URLSession(configuration: cfg)
    }

    public func fetch(from config: ServiceConfig) async -> StatsSnapshot? {
        var req = URLRequest(url: config.statsURL)
        req.httpMethod = "GET"
        req.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        req.timeoutInterval = 1.5
        if let apiKey = config.apiKey, !apiKey.isEmpty {
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }

        do {
            let (data, response) = try await session.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                return nil
            }
            return StatsParser.decode(data)
        } catch {
            return nil
        }
    }
}
