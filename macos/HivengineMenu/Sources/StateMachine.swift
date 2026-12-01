import Foundation

public enum TransitionKind: Sendable, Equatable {
    case starting
    case pausing
}

public enum ServicePhase: Sendable, Equatable {
    case running(StatsSnapshot)
    case loading(StatsSnapshot?)
    case stopping(StatsSnapshot?)
    case paused
    case externalRunning(StatsSnapshot)
    case starting
    case pausing
    case error(String)

    public var isLaunchdManagedActive: Bool {
        switch self {
        case .running, .loading:
            return true
        case .stopping, .paused, .externalRunning, .starting, .pausing, .error:
            return false
        }
    }

    public var isDashboardReachable: Bool {
        switch self {
        case .running, .loading, .stopping, .externalRunning:
            return true
        case .paused, .starting, .pausing, .error:
            return false
        }
    }
}

public func resolvePhase(
    launchd: LaunchdStatus,
    stats: StatsSnapshot?,
    pendingTransition: TransitionKind?,
    lastError: String?
) -> ServicePhase {
    if let pendingTransition {
        switch pendingTransition {
        case .pausing:
            return .pausing
        case .starting:
            return .starting
        }
    }

    switch launchd {
    case .loaded:
        if let stats {
            switch stats.state {
            case "ready":
                return .running(stats)
            case "stopping":
                return .stopping(stats)
            default:
                return .loading(stats)
            }
        }
        return .loading(nil)

    case .unloaded:
        if let stats {
            if stats.state == "stopping" {
                return .stopping(stats)
            }
            return .externalRunning(stats)
        }
        if let lastError, !lastError.isEmpty {
            return .error(lastError)
        }
        return .paused
    }
}

public func shouldStopServiceOnQuit(phase: ServicePhase, launchd: LaunchdStatus) -> Bool {
    _ = phase
    return launchd.isLoaded
}

public func hasPendingConfigRestart(phase: ServicePhase, config: ServiceConfig) -> Bool {
    let stats: StatsSnapshot
    switch phase {
    case .running(let s):
        stats = s
    case .loading(.some(let s)):
        stats = s
    case .loading(.none), .stopping, .paused, .externalRunning, .starting, .pausing, .error:
        return false
    }

    let slotsChanged = stats.totalSlots > 0 && stats.totalSlots != UInt64(config.slots)
    let ctxChanged = stats.ctxSize > 0 && stats.ctxSize != config.ctxSize
    return slotsChanged || ctxChanged
}
