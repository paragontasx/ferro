import AppKit
import Foundation

@MainActor
public final class MenuBarController: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private let config: ServiceConfig
    private let serviceController: any ServiceControlling
    private let statsClient: any StatsFetching
    private let loginItemController: LoginItemController

    private var statusItem: NSStatusItem!
    private let menu = NSMenu()
    private var pollTimer: Timer?

    private var launchdStatus: LaunchdStatus = .unloaded
    private var latestStats: StatsSnapshot?
    private var pendingTransition: TransitionKind?
    private var lastError: String?
    private var isRefreshing = false
    private var isMenuOpen = false

    public init(
        config: ServiceConfig,
        serviceController: any ServiceControlling,
        statsClient: any StatsFetching,
        loginItemController: LoginItemController = LoginItemController()
    ) {
        self.config = config
        self.serviceController = serviceController
        self.statsClient = statsClient
        self.loginItemController = loginItemController
        super.init()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        statusItem.button?.imagePosition = .imageOnly

        menu.autoenablesItems = false
        menu.delegate = self
        statusItem.menu = menu

        renderUI()
        triggerRefresh()
        scheduleTimer(interval: 3.0)
    }

    public func applicationWillTerminate(_ notification: Notification) {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    public func menuWillOpen(_ menu: NSMenu) {
        isMenuOpen = true
        renderUI()
        triggerRefresh()
        scheduleTimer(interval: 1.0)
    }

    public func menuDidClose(_ menu: NSMenu) {
        isMenuOpen = false
        scheduleTimer(interval: 3.0)
    }

    private func scheduleTimer(interval: TimeInterval) {
        pollTimer?.invalidate()
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.triggerRefresh()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        pollTimer = timer
    }

    private func triggerRefresh() {
        guard !isRefreshing else {
            return
        }
        isRefreshing = true

        let controller = serviceController
        let fetcher = statsClient
        let cfg = config

        Task { @MainActor [weak self] in
            async let statusTask = controller.status()
            async let statsTask = fetcher.fetch(from: cfg)
            let (newStatus, newStats) = await (statusTask, statsTask)

            guard let self else {
                return
            }
            self.launchdStatus = newStatus
            self.latestStats = newStats
            if newStatus.isLoaded && newStats != nil {
                self.lastError = nil
            }
            self.isRefreshing = false
            self.renderUI()
        }
    }

    private var currentPhase: ServicePhase {
        resolvePhase(
            launchd: launchdStatus,
            stats: latestStats,
            pendingTransition: pendingTransition,
            lastError: lastError
        )
    }

    private func renderUI() {
        let phase = currentPhase

        if let button = statusItem.button {
            button.image = StatusIcon.makeImage(for: phase)
            button.toolTip = tooltipText(for: phase)
        }

        rebuildMenu(for: phase)
    }

    private func tooltipText(for phase: ServicePhase) -> String {
        switch phase {
        case .running(let s):
            let mem = StatsFormatter.formatMemory(footprint: s.footprintBytes, budget: s.budgetBytes)
            return "Hivengine: Ready (\(mem))"
        case .loading:
            return "Hivengine: Loading…"
        case .stopping:
            return "Hivengine: Stopping…"
        case .paused:
            return "Hivengine: Paused"
        case .externalRunning(let s):
            let mem = StatsFormatter.formatMemory(footprint: s.footprintBytes, budget: s.budgetBytes)
            return "Hivengine: Running manually (\(mem))"
        case .starting:
            return "Hivengine: Starting…"
        case .pausing:
            return "Hivengine: Pausing…"
        case .error(let msg):
            return "Hivengine: Error — \(msg)"
        }
    }

    private func rebuildMenu(for phase: ServicePhase) {
        menu.removeAllItems()

        // 1. Status header
        menu.addItem(disabledInfoItem(statusHeaderText(for: phase)))

        // 2-4. Model, RAM/Slots, Speed/Cache/Uptime
        switch phase {
        case .running(let s):
            addLiveStatsItems(s)
        case .externalRunning(let s):
            addLiveStatsItems(s)
        case .loading(let maybeStats):
            let modelName = maybeStats?.model ?? config.modelFallbackName
            menu.addItem(disabledInfoItem("Model: \(modelName)"))
            if let s = maybeStats {
                menu.addItem(disabledInfoItem(memoryAndSlotsText(s)))
            }
        case .stopping(let maybeStats):
            let modelName = maybeStats?.model ?? config.modelFallbackName
            menu.addItem(disabledInfoItem("Model: \(modelName)"))
            if let s = maybeStats {
                menu.addItem(disabledInfoItem(memoryAndSlotsText(s)))
            }
        case .paused, .starting, .pausing, .error:
            menu.addItem(disabledInfoItem("Model: \(config.modelFallbackName)"))
        }

        // 5. Error line (if any)
        if let err = lastError, !err.isEmpty {
            let truncated = err.count > 72 ? String(err.prefix(69)) + "…" : err
            menu.addItem(disabledInfoItem("Error: \(truncated)"))
        }

        menu.addItem(.separator())

        // 7. Primary Start / Pause action
        switch phase {
        case .paused, .error:
            menu.addItem(actionItem("Start Service", action: #selector(handleStartService), enabled: true))
        case .running, .loading:
            menu.addItem(actionItem("Pause Service (Free RAM)", action: #selector(handlePauseService), enabled: true))
        case .starting:
            menu.addItem(disabledInfoItem("Starting…"))
        case .pausing:
            menu.addItem(disabledInfoItem("Pausing…"))
        case .stopping:
            menu.addItem(disabledInfoItem("Stopping…"))
        case .externalRunning:
            menu.addItem(disabledInfoItem("Managed Externally (not launchd)"))
        }

        // 8. Restart Service
        menu.addItem(actionItem(
            "Restart Service",
            action: #selector(handleRestartService),
            enabled: phase.isLaunchdManagedActive && pendingTransition == nil
        ))

        menu.addItem(.separator())

        // 10-12. Dashboard & Logs
        menu.addItem(actionItem(
            "Open Dashboard",
            action: #selector(handleOpenDashboard),
            enabled: phase.isDashboardReachable
        ))
        menu.addItem(actionItem(
            "View Error Log",
            action: #selector(handleViewErrorLog),
            enabled: FileManager.default.fileExists(atPath: config.stderrLogPath.path)
        ))
        menu.addItem(actionItem(
            "Open Logs Folder",
            action: #selector(handleOpenLogsFolder),
            enabled: FileManager.default.fileExists(atPath: config.logsDir.path)
        ))

        menu.addItem(.separator())

        // 14. Start Menu Bar at Login
        let loginItem = actionItem(
            "Start Menu Bar at Login",
            action: #selector(handleToggleLoginItem),
            enabled: true
        )
        loginItem.state = loginItemController.isEnabled() ? .on : .off
        menu.addItem(loginItem)

        menu.addItem(.separator())

        // 16. Quit Hivengine (stops service if loaded, then quits)
        menu.addItem(actionItem(
            "Quit Hivengine",
            action: #selector(handleQuitAndStop),
            enabled: pendingTransition == nil
        ))

        // 17. Option-alternate: Quit Menu Bar Only (Keep Service Running)
        let quitOnly = actionItem(
            "Quit Menu Bar Only (Keep Service Running)",
            action: #selector(handleQuitMenuOnly),
            enabled: true
        )
        quitOnly.isAlternate = true
        quitOnly.keyEquivalentModifierMask = [.option]
        menu.addItem(quitOnly)
    }

    private func addLiveStatsItems(_ s: StatsSnapshot) {
        let modelName = s.model.isEmpty ? config.modelFallbackName : s.model
        menu.addItem(disabledInfoItem("Model: \(modelName)"))
        menu.addItem(disabledInfoItem(memoryAndSlotsText(s)))

        let rate = StatsFormatter.formatRate(s.decodeTokPerSec)
        let cache = StatsFormatter.formatPercent(s.cacheHitPercent)
        let up = StatsFormatter.formatUptime(s.uptimeSeconds)
        menu.addItem(disabledInfoItem("Speed: \(rate) · Cache: \(cache) · Up \(up)"))
    }

    private func memoryAndSlotsText(_ s: StatsSnapshot) -> String {
        let mem = StatsFormatter.formatMemory(footprint: s.footprintBytes, budget: s.budgetBytes)
        var text = "RAM: \(mem) · Slots: \(s.runningSlots)/\(s.totalSlots)"
        if s.waitingSlots > 0 {
            text += " · Wait: \(s.waitingSlots)"
        }
        return text
    }

    private func statusHeaderText(for phase: ServicePhase) -> String {
        switch phase {
        case .running:
            return "Hivengine — Ready · \(config.displayAddress)"
        case .loading:
            return "Hivengine — Loading…"
        case .stopping:
            return "Hivengine — Stopping…"
        case .paused:
            return "Hivengine — Paused"
        case .externalRunning:
            return "Hivengine — Running (manual) · \(config.displayAddress)"
        case .starting:
            return "Hivengine — Starting…"
        case .pausing:
            return "Hivengine — Pausing…"
        case .error:
            return "Hivengine — Error"
        }
    }

    private func disabledInfoItem(_ title: String) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        item.isEnabled = false
        return item
    }

    private func actionItem(_ title: String, action: Selector, enabled: Bool) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
        item.target = self
        item.isEnabled = enabled
        return item
    }

    @objc private func handleStartService(_ sender: Any?) {
        guard pendingTransition == nil else { return }
        pendingTransition = .starting
        lastError = nil
        renderUI()

        let controller = serviceController
        Task { @MainActor [weak self] in
            do {
                try await controller.startService()
            } catch {
                self?.lastError = error.localizedDescription
            }
            self?.pendingTransition = nil
            self?.triggerRefresh()
        }
    }

    @objc private func handlePauseService(_ sender: Any?) {
        guard pendingTransition == nil else { return }
        pendingTransition = .pausing
        lastError = nil
        renderUI()

        let controller = serviceController
        Task { @MainActor [weak self] in
            do {
                try await controller.pauseService()
                self?.latestStats = nil
            } catch {
                self?.lastError = error.localizedDescription
            }
            self?.pendingTransition = nil
            self?.triggerRefresh()
        }
    }

    @objc private func handleRestartService(_ sender: Any?) {
        guard pendingTransition == nil else { return }
        pendingTransition = .pausing
        lastError = nil
        renderUI()

        let controller = serviceController
        Task { @MainActor [weak self] in
            do {
                try await controller.pauseService()
                self?.latestStats = nil
                self?.pendingTransition = .starting
                self?.renderUI()
                try await controller.startService()
            } catch {
                self?.lastError = error.localizedDescription
            }
            self?.pendingTransition = nil
            self?.triggerRefresh()
        }
    }

    @objc private func handleOpenDashboard(_ sender: Any?) {
        NSWorkspace.shared.open(config.dashboardURL)
    }

    @objc private func handleViewErrorLog(_ sender: Any?) {
        NSWorkspace.shared.open(config.stderrLogPath)
    }

    @objc private func handleOpenLogsFolder(_ sender: Any?) {
        NSWorkspace.shared.open(config.logsDir)
    }

    @objc private func handleToggleLoginItem(_ sender: Any?) {
        do {
            try loginItemController.setEnabled(!loginItemController.isEnabled())
            lastError = nil
        } catch {
            lastError = error.localizedDescription
        }
        renderUI()
    }

    @objc private func handleQuitAndStop(_ sender: Any?) {
        guard pendingTransition == nil else { return }
        pendingTransition = .pausing
        lastError = nil
        renderUI()

        let controller = serviceController
        Task { @MainActor [weak self] in
            let latestLaunchd = await controller.status()
            guard let self else {
                NSApp.terminate(nil)
                return
            }
            if shouldStopServiceOnQuit(phase: self.currentPhase, launchd: latestLaunchd) {
                do {
                    try await controller.pauseService()
                    NSApp.terminate(nil)
                } catch {
                    self.lastError = error.localizedDescription
                    self.pendingTransition = nil
                    self.triggerRefresh()
                }
            } else {
                NSApp.terminate(nil)
            }
        }
    }

    @objc private func handleQuitMenuOnly(_ sender: Any?) {
        NSApp.terminate(nil)
    }
}
