import AppKit
import Foundation

@MainActor
public final class MenuBarController: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var config: ServiceConfig
    private let labelOverride: String?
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
        labelOverride: String? = nil,
        serviceController: any ServiceControlling,
        statsClient: any StatsFetching,
        loginItemController: LoginItemController = LoginItemController()
    ) {
        self.config = config
        self.labelOverride = labelOverride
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
        reloadConfigFromDisk()
        renderUI()
        triggerRefresh()
        scheduleTimer(interval: 1.0)
    }

    private func reloadConfigFromDisk() {
        config = ServiceConfig.load(plistURL: config.plistPath, labelOverride: labelOverride)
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
            let ctxLabel = LaunchConfigFormat.formatContextTokens(config.ctxSize)
            let totalLabel = LaunchConfigFormat.formatContextTokens(config.totalContextTokens)
            let slotWord = config.slots == 1 ? "slot" : "slots"
            menu.addItem(disabledInfoItem("Launch: \(config.slots) \(slotWord) × \(ctxLabel) ctx (\(totalLabel) total)"))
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

        // 8. Restart Service (highlights pending launch config changes)
        let restartTitle = hasPendingConfigRestart(phase: phase, config: config)
            ? "Restart to Apply (\(config.slots) × \(LaunchConfigFormat.formatContextTokens(config.ctxSize)))"
            : "Restart Service"
        menu.addItem(actionItem(
            restartTitle,
            action: #selector(handleRestartService),
            enabled: phase.isLaunchdManagedActive && pendingTransition == nil
        ))

        menu.addItem(.separator())

        // 9. Launch Config (Slots & Context / Slot)
        let plistExists = FileManager.default.fileExists(atPath: config.plistPath.path)
        let configEditable = plistExists && pendingTransition == nil

        let slotsItem = NSMenuItem(title: "Slots: \(config.slots)", action: nil, keyEquivalent: "")
        slotsItem.submenu = buildSlotsSubmenu(enabled: configEditable)
        menu.addItem(slotsItem)

        let ctxLabel = LaunchConfigFormat.formatContextTokens(config.ctxSize)
        let ctxItem = NSMenuItem(title: "Context / Slot: \(ctxLabel)", action: nil, keyEquivalent: "")
        ctxItem.submenu = buildCtxSizeSubmenu(enabled: configEditable)
        menu.addItem(ctxItem)

        menu.addItem(actionItem(
            "Configure Slots & Context…",
            action: #selector(handleConfigureLaunch),
            enabled: configEditable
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
        if s.ctxSize > 0 {
            text += " · Ctx: \(LaunchConfigFormat.formatContextTokens(s.ctxSize))"
        }
        if s.waitingSlots > 0 {
            text += " · Wait: \(s.waitingSlots)"
        }
        return text
    }

    private func buildSlotsSubmenu(enabled: Bool) -> NSMenu {
        let sub = NSMenu()
        sub.autoenablesItems = false

        for preset in ServiceConfig.slotPresets {
            let item = actionItem("\(preset)", action: #selector(handleSelectSlotsPreset), enabled: enabled)
            item.representedObject = NSNumber(value: preset)
            item.state = (preset == config.slots) ? .on : .off
            sub.addItem(item)
        }

        if !ServiceConfig.slotPresets.contains(config.slots) {
            let customCurrent = disabledInfoItem("\(config.slots) (custom)")
            customCurrent.state = .on
            sub.addItem(customCurrent)
        }

        sub.addItem(.separator())
        sub.addItem(actionItem("Custom…", action: #selector(handleConfigureLaunch), enabled: enabled))
        return sub
    }

    private func buildCtxSizeSubmenu(enabled: Bool) -> NSMenu {
        let sub = NSMenu()
        sub.autoenablesItems = false

        for preset in ServiceConfig.ctxSizePresets {
            let short = LaunchConfigFormat.formatContextTokens(preset)
            let exact = LaunchConfigFormat.formatDecimal(preset)
            let item = actionItem("\(short) (\(exact))", action: #selector(handleSelectCtxSizePreset), enabled: enabled)
            item.representedObject = NSNumber(value: preset)
            item.state = (preset == config.ctxSize) ? .on : .off
            sub.addItem(item)
        }

        if !ServiceConfig.ctxSizePresets.contains(config.ctxSize) {
            let short = LaunchConfigFormat.formatContextTokens(config.ctxSize)
            let exact = LaunchConfigFormat.formatDecimal(config.ctxSize)
            let customCurrent = disabledInfoItem("\(short) (\(exact)) — custom")
            customCurrent.state = .on
            sub.addItem(customCurrent)
        }

        sub.addItem(.separator())
        sub.addItem(actionItem("Custom…", action: #selector(handleConfigureLaunch), enabled: enabled))
        return sub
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

    @objc private func handleSelectSlotsPreset(_ sender: NSMenuItem) {
        guard let num = sender.representedObject as? NSNumber else { return }
        saveLaunchConfig(slots: num.intValue, ctxSize: config.ctxSize)
    }

    @objc private func handleSelectCtxSizePreset(_ sender: NSMenuItem) {
        guard let num = sender.representedObject as? NSNumber else { return }
        saveLaunchConfig(slots: config.slots, ctxSize: num.uint64Value)
    }

    private func saveLaunchConfig(slots: Int, ctxSize: UInt64) {
        do {
            try LaunchConfigStore.save(plistURL: config.plistPath, slots: slots, ctxSize: ctxSize)
            reloadConfigFromDisk()
            lastError = nil
        } catch {
            lastError = error.localizedDescription
        }
        renderUI()
    }

    @objc private func handleConfigureLaunch(_ sender: Any?) {
        guard pendingTransition == nil else { return }
        reloadConfigFromDisk()

        let phase = currentPhase
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = "Engine Launch Configuration"
        alert.informativeText = "Saved to \(config.plistPath.lastPathComponent). Changes take effect on next start or restart."

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 280, height: 108))

        let slotsLabel = NSTextField(labelWithString: "Slots (\(ServiceConfig.minSlots)–\(ServiceConfig.maxSlots))")
        slotsLabel.frame = NSRect(x: 0, y: 86, width: 280, height: 18)
        container.addSubview(slotsLabel)

        let slotsField = NSTextField(string: "\(config.slots)")
        slotsField.frame = NSRect(x: 0, y: 58, width: 280, height: 24)
        slotsField.placeholderString = "2"
        container.addSubview(slotsField)

        let ctxLabel = NSTextField(labelWithString: "Context per slot (e.g. 128K, 256K, 1M)")
        ctxLabel.frame = NSRect(x: 0, y: 32, width: 280, height: 18)
        container.addSubview(ctxLabel)

        let ctxField = NSTextField(string: LaunchConfigFormat.formatContextTokens(config.ctxSize))
        ctxField.frame = NSRect(x: 0, y: 4, width: 280, height: 24)
        ctxField.placeholderString = "1M"
        container.addSubview(ctxField)

        alert.accessoryView = container
        alert.window.initialFirstResponder = slotsField

        enum DialogAction {
            case saveOnly
            case saveAndStart
            case saveAndRestart
        }

        let isPaused: Bool
        if case .paused = phase {
            isPaused = true
        } else {
            isPaused = false
        }

        let firstAction: DialogAction
        if phase.isLaunchdManagedActive {
            alert.addButton(withTitle: "Save & Restart")
            alert.addButton(withTitle: "Save")
            alert.addButton(withTitle: "Cancel")
            firstAction = .saveAndRestart
        } else if isPaused {
            alert.addButton(withTitle: "Save & Start")
            alert.addButton(withTitle: "Save")
            alert.addButton(withTitle: "Cancel")
            firstAction = .saveAndStart
        } else {
            alert.addButton(withTitle: "Save")
            alert.addButton(withTitle: "Cancel")
            firstAction = .saveOnly
        }

        NSApp.activate()
        let response = alert.runModal()

        let chosenAction: DialogAction?
        if response == .alertFirstButtonReturn {
            chosenAction = firstAction
        } else if response == .alertSecondButtonReturn && firstAction != .saveOnly {
            chosenAction = .saveOnly
        } else {
            chosenAction = nil
        }

        guard let chosenAction else { return }

        guard let newSlots = LaunchConfigFormat.parseSlots(slotsField.stringValue) else {
            showInvalidConfigAlert("Slots must be an integer between \(ServiceConfig.minSlots) and \(ServiceConfig.maxSlots).")
            return
        }
        guard let newCtxSize = LaunchConfigFormat.parseContextTokens(ctxField.stringValue) else {
            showInvalidConfigAlert("Context per slot must be between 1 and 1M (1,048,576) tokens, e.g. 128K, 256K, 1M, or 200000.")
            return
        }

        saveLaunchConfig(slots: newSlots, ctxSize: newCtxSize)
        guard lastError == nil else { return }

        switch chosenAction {
        case .saveOnly:
            break
        case .saveAndStart:
            handleStartService(nil)
        case .saveAndRestart:
            handleRestartService(nil)
        }
    }

    private func showInvalidConfigAlert(_ message: String) {
        let warn = NSAlert()
        warn.alertStyle = .warning
        warn.messageText = "Invalid Launch Configuration"
        warn.informativeText = message
        warn.addButton(withTitle: "OK")
        NSApp.activate()
        warn.runModal()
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
