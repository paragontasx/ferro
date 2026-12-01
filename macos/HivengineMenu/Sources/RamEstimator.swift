import Foundation

public struct PackGeometry: Sendable, Equatable {
    public let weightsBytes: UInt64
    public let hasVision: Bool
    public let fullVisits: UInt64
    public let slidingVisits: UInt64
    public let kvWidth: UInt64
    public let hiddenSize: UInt64
    public let slidingWindow: UInt64
    public let convK: UInt64
    public let drafterRingBytesPerSlot: UInt64

    public init(
        weightsBytes: UInt64,
        hasVision: Bool,
        fullVisits: UInt64,
        slidingVisits: UInt64,
        kvWidth: UInt64,
        hiddenSize: UInt64,
        slidingWindow: UInt64,
        convK: UInt64,
        drafterRingBytesPerSlot: UInt64
    ) {
        self.weightsBytes = weightsBytes
        self.hasVision = hasVision
        self.fullVisits = fullVisits
        self.slidingVisits = slidingVisits
        self.kvWidth = kvWidth
        self.hiddenSize = hiddenSize
        self.slidingWindow = slidingWindow
        self.convK = convK
        self.drafterRingBytesPerSlot = drafterRingBytesPerSlot
    }
}

public struct RamEstimate: Sendable, Equatable {
    public let weightsBytes: UInt64
    public let stateBytes: UInt64
    public let scratchBytes: UInt64
    public let safetyBytes: UInt64
    public let totalBytes: UInt64
    public let budgetBytes: UInt64?

    public var exceedsBudget: Bool {
        budgetBytes.map { totalBytes > $0 } ?? false
    }

    public init(
        weightsBytes: UInt64,
        stateBytes: UInt64,
        scratchBytes: UInt64,
        safetyBytes: UInt64,
        totalBytes: UInt64,
        budgetBytes: UInt64?
    ) {
        self.weightsBytes = weightsBytes
        self.stateBytes = stateBytes
        self.scratchBytes = scratchBytes
        self.safetyBytes = safetyBytes
        self.totalBytes = totalBytes
        self.budgetBytes = budgetBytes
    }
}

public enum RamEstimator {
    private static let spareRows: UInt64 = 16
    private static let gib: UInt64 = 1 << 30
    private static let scratchTextF16: UInt64 = 5 << 29
    private static let scratchTextF32: UInt64 = 7 << 29
    private static let scratchTextF16_4K: UInt64 = 9 << 29
    private static let scratchTextF32_4K: UInt64 = 6 << 30
    private static let scratchVisionBytes: UInt64 = 1 << 30
    private static let safetyReserveBytes: UInt64 = 1 << 30

    private struct RawLoopConfig: Decodable {
        let core_start: Int
        let core_end: Int
        let num_passes: Int
    }

    private struct RawTextConfig: Decodable {
        let num_hidden_layers: Int
        let hidden_size: UInt64
        let num_key_value_heads: UInt64
        let head_dim: UInt64
        let sliding_window_size: UInt64?
        let sconv_kernel_size: UInt64?
        let local_layer_ids: [Int]?
        let loop_config: RawLoopConfig?
    }

    private struct RawVisionPresence: Decodable {}

    private struct RawPackConfig: Decodable {
        let text_config: RawTextConfig
        let vision_config: RawVisionPresence?
    }

    private struct RawDrafterConfig: Decodable {
        let num_hidden_layers: UInt64
        let num_key_value_heads: UInt64
        let head_dim: UInt64
        let sliding_window: UInt64
        let hidden_size: UInt64
    }

    public static func loadGeometry(from config: ServiceConfig) -> PackGeometry? {
        guard let modelPath = config.modelPath else {
            return nil
        }

        let configURL = modelPath.appendingPathComponent("config.json", isDirectory: false)
        guard let cfgData = try? Data(contentsOf: configURL),
              let packCfg = try? JSONDecoder().decode(RawPackConfig.self, from: cfgData)
        else {
            return nil
        }

        let text = packCfg.text_config
        guard text.num_hidden_layers > 0 else {
            return nil
        }

        let visits: [Int]
        if let loop = text.loop_config,
           loop.core_start >= 0,
           loop.core_end >= loop.core_start,
           loop.core_end <= text.num_hidden_layers,
           loop.num_passes > 0 {
            var v: [Int] = []
            v.append(contentsOf: 0..<loop.core_start)
            for _ in 0..<loop.num_passes {
                v.append(contentsOf: loop.core_start..<loop.core_end)
            }
            v.append(contentsOf: loop.core_end..<text.num_hidden_layers)
            visits = v
        } else {
            visits = Array(0..<text.num_hidden_layers)
        }

        let localSet = Set(text.local_layer_ids ?? [])
        let slidingVisits = UInt64(visits.filter { localSet.contains($0) }.count)
        let fullVisits = UInt64(visits.count) - slidingVisits
        let kvWidth = text.num_key_value_heads * text.head_dim

        let fm = FileManager.default
        var weightsBytes: UInt64 = 0
        if let entries = try? fm.contentsOfDirectory(at: modelPath, includingPropertiesForKeys: nil) {
            for entry in entries where entry.pathExtension == "safetensors" {
                weightsBytes &+= resolvedFileSize(at: entry)
            }
        }

        var drafterRingBytesPerSlot: UInt64 = 0
        if !config.noDrafter {
            let dflashDir = modelPath.appendingPathComponent("dflash2", isDirectory: true)
            let dflashCfgURL = dflashDir.appendingPathComponent("config.json", isDirectory: false)
            if let dData = try? Data(contentsOf: dflashCfgURL),
               let dCfg = try? JSONDecoder().decode(RawDrafterConfig.self, from: dData) {
                let win = dCfg.sliding_window > 0 ? dCfg.sliding_window - 1 : 0
                drafterRingBytesPerSlot = dCfg.num_hidden_layers * 2 * dCfg.num_key_value_heads * dCfg.head_dim * 2 * win

                let dWeightsURL = dflashDir.appendingPathComponent("model.safetensors", isDirectory: false)
                let dRawSize = resolvedFileSize(at: dWeightsURL)
                let ddNorm = config.drafterDtype.lowercased()
                if ddNorm == "i8" || ddNorm == "int8" {
                    weightsBytes &+= dRawSize / 2
                } else {
                    weightsBytes &+= dRawSize
                }

                let hotVocabURL = dflashDir.appendingPathComponent("hot_vocab.json", isDirectory: false)
                if let hvData = try? Data(contentsOf: hotVocabURL),
                   let ids = try? JSONDecoder().decode([UInt32].self, from: hvData) {
                    let hotN = UInt64(ids.count)
                    weightsBytes &+= hotN * (dCfg.hidden_size / 2 + 6)
                }
            }
        }

        return PackGeometry(
            weightsBytes: weightsBytes,
            hasVision: packCfg.vision_config != nil,
            fullVisits: fullVisits,
            slidingVisits: slidingVisits,
            kvWidth: kvWidth,
            hiddenSize: text.hidden_size,
            slidingWindow: text.sliding_window_size ?? 0,
            convK: text.sconv_kernel_size ?? 4,
            drafterRingBytesPerSlot: drafterRingBytesPerSlot
        )
    }

    public static func estimate(
        geometry g: PackGeometry,
        config: ServiceConfig,
        slots: Int,
        ctxSize: UInt64
    ) -> RamEstimate {
        let kvNorm = config.kvDtype.lowercased()
        let isQ8 = (kvNorm == "q8")
        let isF32 = (kvNorm == "f32")

        let fullRowBytes: UInt64
        if isQ8 {
            let grp = (g.kvWidth > 0 && g.kvWidth % 128 == 0) ? 128 : max(g.kvWidth, 1)
            fullRowBytes = 2 * (g.kvWidth + 4 * (g.kvWidth / grp))
        } else if isF32 {
            fullRowBytes = 8 * g.kvWidth
        } else {
            fullRowBytes = 4 * g.kvWidth
        }

        let ringElemBytes: UInt64 = isF32 ? 4 : 2
        let ringRows = g.slidingWindow > 0 ? (g.slidingWindow + spareRows) : 0
        let fullKVPerSlot = g.fullVisits * ctxSize * fullRowBytes
        let ringsPerSlot = g.slidingVisits * 2 * ringElemBytes * g.kvWidth * ringRows

        let tailChannelSum = 2 * g.kvWidth + 2 * g.hiddenSize
        let totalVisits = g.fullVisits + g.slidingVisits
        let convHist = g.convK > 0 ? (g.convK - 1) : 0
        let tailsPerSlot = totalVisits * 4 * tailChannelSum * (convHist + spareRows)
        let ckptStatePerSlot = ringsPerSlot + totalVisits * 4 * tailChannelSum * convHist
        let nCkpt: UInt64 = isF32 ? 6 : 12

        let perSlotState = fullKVPerSlot
            + ringsPerSlot
            + tailsPerSlot
            + g.drafterRingBytesPerSlot
            + nCkpt * (ckptStatePerSlot + g.drafterRingBytesPerSlot)

        let stateBytes = UInt64(max(slots, 1)) * perSlotState

        let actF32 = (config.actDtype.lowercased() == "f32")
        let chunk4k = (config.prefillChunk > 2048)
        let scratchText: UInt64
        switch (chunk4k, actF32) {
        case (false, false):
            scratchText = scratchTextF16
        case (false, true):
            scratchText = scratchTextF32
        case (true, false):
            scratchText = scratchTextF16_4K
        case (true, true):
            scratchText = scratchTextF32_4K
        }
        let scratchVision = g.hasVision ? scratchVisionBytes : 0
        let scratchBytes = scratchText + scratchVision
        let safetyBytes = safetyReserveBytes
        let totalBytes = g.weightsBytes + stateBytes + scratchBytes + safetyBytes

        return RamEstimate(
            weightsBytes: g.weightsBytes,
            stateBytes: stateBytes,
            scratchBytes: scratchBytes,
            safetyBytes: safetyBytes,
            totalBytes: totalBytes,
            budgetBytes: config.maxResidentMemBytes
        )
    }

    public static func formatLine(_ est: RamEstimate) -> String {
        let estStr = StatsFormatter.formatGiB(est.totalBytes)
        if let budget = est.budgetBytes, budget > 0 {
            let budgetStr = StatsFormatter.formatGiB(budget)
            if est.exceedsBudget {
                return "Est. RAM: ~\(estStr) — exceeds \(budgetStr) budget"
            }
            return "Est. RAM: ~\(estStr) (budget \(budgetStr))"
        }
        return "Est. RAM: ~\(estStr)"
    }

    private static func resolvedFileSize(at url: URL) -> UInt64 {
        let resolved = url.resolvingSymlinksInPath()
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.path),
              let size = attrs[.size] as? NSNumber
        else {
            return 0
        }
        return size.uint64Value
    }
}
