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

    // Persistent menu items (updated in place so open submenus are never dismissed on refresh).
    private let headerItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let modelItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let detailLine1Item = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let detailLine2Item = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let errorItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")

    private let primaryActionItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let restartItem = NSMenuItem(title: "Restart Service", action: nil, keyEquivalent: "")

    private let slotsItem = NSMenuItem(title: "Slots", action: nil, keyEquivalent: "")
    private let slotsSubmenu = NSMenu()
    private var slotsPresetItems: [(Int, NSMenuItem)] = []
    private let slotsCustomCurrentItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let slotsCustomActionItem = NSMenuItem(title: "Custom…", action: nil, keyEquivalent: "")

    private let ctxItem = NSMenuItem(title: "Context / Slot", action: nil, keyEquivalent: "")
    private let ctxSubmenu = NSMenu()
    private var ctxPresetItems: [(UInt64, NSMenuItem)] = []
    private let ctxCustomCurrentItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let ctxCustomActionItem = NSMenuItem(title: "Custom…", action: nil, keyEquivalent: "")

    private let configureItem = NSMenuItem(title: "Configure Slots & Context…", action: nil, keyEquivalent: "")
    private let estRamItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")

    private let dashboardItem = NSMenuItem(title: "Open Dashboard", action: nil, keyEquivalent: "")
    private let errorLogItem = NSMenuItem(title: "View Error Log", action: nil, keyEquivalent: "")
    private let logsFolderItem = NSMenuItem(title: "Open Logs Folder", action: nil, keyEquivalent: "")
    private let loginItem = NSMenuItem(title: "Start Menu Bar at Login", action: nil, keyEquivalent: "")
    private let quitItem = NSMenuItem(title: "Quit Hivengine", action: nil, keyEquivalent: "")
    private let quitMenuOnlyItem = NSMenuItem(title: "Quit Menu Bar Only (Keep Service Running)", action: nil, keyEquivalent: "")

    private var launchdStatus: LaunchdStatus = .unloaded
    private var latestStats: StatsSnapshot?
    private var pendingTransition: TransitionKind?
    private var lastError: String?
    private var isRefreshing = false
    private var isMenuOpen = false
    private var cachedGeometry: PackGeometry?
    private var cachedGeometryModelPath: URL?
    private var cachedGeometryNoDrafter = false
    private var cachedGeometryDrafterDtype = ""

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

        setupMenu()
        statusItem.menu = menu

        refreshGeometryIfNeeded()
        renderUI()
        triggerRefresh()
        scheduleTimer(interval: 3.0)
    }

    public func applicationWillTerminate(_ notification: Notification) {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    public func menuWillOpen(_ menu: NSMenu) {
        guard menu === self.menu else { return }
        isMenuOpen = true
        reloadConfigFromDisk()
        renderUI()
        triggerRefresh()
        scheduleTimer(interval: 1.0)
    }

    private func reloadConfigFromDisk() {
        config = ServiceConfig.load(plistURL: config.plistPath, labelOverride: labelOverride)
        refreshGeometryIfNeeded()
    }

    private func refreshGeometryIfNeeded() {
        if cachedGeometry == nil
            || cachedGeometryModelPath != config.modelPath
            || cachedGeometryNoDrafter != config.noDrafter
            || cachedGeometryDrafterDtype != config.drafterDtype {
            cachedGeometry = RamEstimator.loadGeometry(from: config)
            cachedGeometryModelPath = config.modelPath
            cachedGeometryNoDrafter = config.noDrafter
            cachedGeometryDrafterDtype = config.drafterDtype
        }
    }

    public func menuDidClose(_ menu: NSMenu) {
        guard menu === self.menu else { return }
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

        updateMenu(for: phase)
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

    private func setupMenu() {
        menu.autoenablesItems = false
        menu.delegate = self

        for item in [headerItem, modelItem, detailLine1Item, detailLine2Item, errorItem] {
            item.isEnabled = false
            menu.addItem(item)
        }
        menu.addItem(.separator())

        primaryActionItem.target = self
        menu.addItem(primaryActionItem)

        restartItem.target = self
        restartItem.action = #selector(handleRestartService)
        menu.addItem(restartItem)

        menu.addItem(.separator())

        slotsSubmenu.autoenablesItems = false
        slotsPresetItems = ServiceConfig.slotPresets.map { preset in
            let item = NSMenuItem(title: "\(preset)", action: #selector(handleSelectSlotsPreset), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: preset)
            slotsSubmenu.addItem(item)
            return (preset, item)
        }
        slotsCustomCurrentItem.isEnabled = false
        slotsCustomCurrentItem.state = .on
        slotsCustomCurrentItem.isHidden = true
        slotsSubmenu.addItem(slotsCustomCurrentItem)
        slotsSubmenu.addItem(.separator())
        slotsCustomActionItem.target = self
        slotsCustomActionItem.action = #selector(handleConfigureLaunch)
        slotsSubmenu.addItem(slotsCustomActionItem)
        slotsItem.submenu = slotsSubmenu
        menu.addItem(slotsItem)

        ctxSubmenu.autoenablesItems = false
        ctxPresetItems = ServiceConfig.ctxSizePresets.map { preset in
            let short = LaunchConfigFormat.formatContextTokens(preset)
            let exact = LaunchConfigFormat.formatDecimal(preset)
            let item = NSMenuItem(title: "\(short) (\(exact))", action: #selector(handleSelectCtxSizePreset), keyEquivalent: "")
            item.target = self
            item.representedObject = NSNumber(value: preset)
            ctxSubmenu.addItem(item)
            return (preset, item)
        }
        ctxCustomCurrentItem.isEnabled = false
        ctxCustomCurrentItem.state = .on
        ctxCustomCurrentItem.isHidden = true
        ctxSubmenu.addItem(ctxCustomCurrentItem)
        ctxSubmenu.addItem(.separator())
        ctxCustomActionItem.target = self
        ctxCustomActionItem.action = #selector(handleConfigureLaunch)
        ctxSubmenu.addItem(ctxCustomActionItem)
        ctxItem.submenu = ctxSubmenu
        menu.addItem(ctxItem)

        configureItem.target = self
        configureItem.action = #selector(handleConfigureLaunch)
        menu.addItem(configureItem)

        estRamItem.isEnabled = false
        menu.addItem(estRamItem)

        menu.addItem(.separator())

        dashboardItem.target = self
        dashboardItem.action = #selector(handleOpenDashboard)
        menu.addItem(dashboardItem)

        errorLogItem.target = self
        errorLogItem.action = #selector(handleViewErrorLog)
        menu.addItem(errorLogItem)

        logsFolderItem.target = self
        logsFolderItem.action = #selector(handleOpenLogsFolder)
        menu.addItem(logsFolderItem)

        menu.addItem(.separator())

        loginItem.target = self
        loginItem.action = #selector(handleToggleLoginItem)
        menu.addItem(loginItem)

        menu.addItem(.separator())

        quitItem.target = self
        quitItem.action = #selector(handleQuitAndStop)
        menu.addItem(quitItem)

        quitMenuOnlyItem.target = self
        quitMenuOnlyItem.action = #selector(handleQuitMenuOnly)
        quitMenuOnlyItem.isAlternate = true
        quitMenuOnlyItem.keyEquivalentModifierMask = [.option]
        menu.addItem(quitMenuOnlyItem)
    }

    private func updateMenu(for phase: ServicePhase) {
        setTitle(headerItem, statusHeaderText(for: phase))

        switch phase {
        case .running(let s), .externalRunning(let s):
            let modelName = s.model.isEmpty ? config.modelFallbackName : s.model
            setTitle(modelItem, "Model: \(modelName)")
            setHidden(modelItem, false)

            setTitle(detailLine1Item, memoryAndSlotsText(s))
            setHidden(detailLine1Item, false)

            let rate = StatsFormatter.formatRate(s.decodeTokPerSec)
            let cache = StatsFormatter.formatPercent(s.cacheHitPercent)
            let up = StatsFormatter.formatUptime(s.uptimeSeconds)
            setTitle(detailLine2Item, "Speed: \(rate) · Cache: \(cache) · Up \(up)")
            setHidden(detailLine2Item, false)

        case .loading(let maybeStats), .stopping(let maybeStats):
            let modelName = maybeStats?.model ?? config.modelFallbackName
            setTitle(modelItem, "Model: \(modelName)")
            setHidden(modelItem, false)

            if let s = maybeStats {
                setTitle(detailLine1Item, memoryAndSlotsText(s))
                setHidden(detailLine1Item, false)
            } else {
                setHidden(detailLine1Item, true)
            }
            setHidden(detailLine2Item, true)

        case .paused, .starting, .pausing, .error:
            setTitle(modelItem, "Model: \(config.modelFallbackName)")
            setHidden(modelItem, false)

            let ctxLabel = LaunchConfigFormat.formatContextTokens(config.ctxSize)
            let totalLabel = LaunchConfigFormat.formatContextTokens(config.totalContextTokens)
            let slotWord = config.slots == 1 ? "slot" : "slots"
            setTitle(detailLine1Item, "Launch: \(config.slots) \(slotWord) × \(ctxLabel) ctx (\(totalLabel) total)")
            setHidden(detailLine1Item, false)
            setHidden(detailLine2Item, true)
        }

        if let err = lastError, !err.isEmpty {
            let truncated = err.count > 72 ? String(err.prefix(69)) + "…" : err
            setTitle(errorItem, "Error: \(truncated)")
            setHidden(errorItem, false)
        } else {
            setHidden(errorItem, true)
        }

        switch phase {
        case .paused, .error:
            setTitle(primaryActionItem, "Start Service")
            setAction(primaryActionItem, #selector(handleStartService))
            setEnabled(primaryActionItem, true)
        case .running, .loading:
            setTitle(primaryActionItem, "Pause Service (Free RAM)")
            setAction(primaryActionItem, #selector(handlePauseService))
            setEnabled(primaryActionItem, true)
        case .starting:
            setTitle(primaryActionItem, "Starting…")
            setAction(primaryActionItem, nil)
            setEnabled(primaryActionItem, false)
        case .pausing:
            setTitle(primaryActionItem, "Pausing…")
            setAction(primaryActionItem, nil)
            setEnabled(primaryActionItem, false)
        case .stopping:
            setTitle(primaryActionItem, "Stopping…")
            setAction(primaryActionItem, nil)
            setEnabled(primaryActionItem, false)
        case .externalRunning:
            setTitle(primaryActionItem, "Managed Externally (not launchd)")
            setAction(primaryActionItem, nil)
            setEnabled(primaryActionItem, false)
        }

        let restartTitle = hasPendingConfigRestart(phase: phase, config: config)
            ? "Restart to Apply (\(config.slots) × \(LaunchConfigFormat.formatContextTokens(config.ctxSize)))"
            : "Restart Service"
        setTitle(restartItem, restartTitle)
        setEnabled(restartItem, phase.isLaunchdManagedActive && pendingTransition == nil)

        let plistExists = FileManager.default.fileExists(atPath: config.plistPath.path)
        let configEditable = plistExists && pendingTransition == nil

        setTitle(slotsItem, "Slots: \(config.slots)")
        setEnabled(slotsItem, configEditable)
        for (preset, item) in slotsPresetItems {
            setEnabled(item, configEditable)
            setState(item, preset == config.slots ? .on : .off)
        }
        if !ServiceConfig.slotPresets.contains(config.slots) {
            setTitle(slotsCustomCurrentItem, "\(config.slots) (custom)")
            setHidden(slotsCustomCurrentItem, false)
        } else {
            setHidden(slotsCustomCurrentItem, true)
        }
        setEnabled(slotsCustomActionItem, configEditable)

        let ctxLabel = LaunchConfigFormat.formatContextTokens(config.ctxSize)
        setTitle(ctxItem, "Context / Slot: \(ctxLabel)")
        setEnabled(ctxItem, configEditable)
        for (preset, item) in ctxPresetItems {
            setEnabled(item, configEditable)
            setState(item, preset == config.ctxSize ? .on : .off)
        }
        if !ServiceConfig.ctxSizePresets.contains(config.ctxSize) {
            let exact = LaunchConfigFormat.formatDecimal(config.ctxSize)
            setTitle(ctxCustomCurrentItem, "\(ctxLabel) (\(exact)) — custom")
            setHidden(ctxCustomCurrentItem, false)
        } else {
            setHidden(ctxCustomCurrentItem, true)
        }
        setEnabled(ctxCustomActionItem, configEditable)

        setEnabled(configureItem, configEditable)
        if let geom = cachedGeometry {
            let est = RamEstimator.estimate(geometry: geom, config: config, slots: config.slots, ctxSize: config.ctxSize)
            setTitle(estRamItem, RamEstimator.formatLine(est))
        } else {
            setTitle(estRamItem, "Est. RAM: —")
        }
        setHidden(estRamItem, false)

        setEnabled(dashboardItem, phase.isDashboardReachable)
        setEnabled(errorLogItem, FileManager.default.fileExists(atPath: config.stderrLogPath.path))
        setEnabled(logsFolderItem, FileManager.default.fileExists(atPath: config.logsDir.path))
        setState(loginItem, loginItemController.isEnabled() ? .on : .off)
        setEnabled(quitItem, pendingTransition == nil)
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

    private func setTitle(_ item: NSMenuItem, _ title: String) {
        if item.title != title {
            item.title = title
        }
    }

    private func setHidden(_ item: NSMenuItem, _ hidden: Bool) {
        if item.isHidden != hidden {
            item.isHidden = hidden
        }
    }

    private func setEnabled(_ item: NSMenuItem, _ enabled: Bool) {
        if item.isEnabled != enabled {
            item.isEnabled = enabled
        }
    }

    private func setState(_ item: NSMenuItem, _ state: NSControl.StateValue) {
        if item.state != state {
            item.state = state
        }
    }

    private func setAction(_ item: NSMenuItem, _ action: Selector?) {
        if item.action != action {
            item.action = action
        }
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

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 290, height: 132))

        let slotsLabel = NSTextField(labelWithString: "Slots (\(ServiceConfig.minSlots)–\(ServiceConfig.maxSlots))")
        slotsLabel.frame = NSRect(x: 0, y: 110, width: 290, height: 18)
        container.addSubview(slotsLabel)

        let slotsField = NSTextField(string: "\(config.slots)")
        slotsField.frame = NSRect(x: 0, y: 82, width: 290, height: 24)
        slotsField.placeholderString = "2"
        container.addSubview(slotsField)

        let ctxLabel = NSTextField(labelWithString: "Context per slot (e.g. 128K, 256K, 1M)")
        ctxLabel.frame = NSRect(x: 0, y: 56, width: 290, height: 18)
        container.addSubview(ctxLabel)

        let ctxField = NSTextField(string: LaunchConfigFormat.formatContextTokens(config.ctxSize))
        ctxField.frame = NSRect(x: 0, y: 28, width: 290, height: 24)
        ctxField.placeholderString = "1M"
        container.addSubview(ctxField)

        let estLabel = NSTextField(labelWithString: "")
        estLabel.frame = NSRect(x: 0, y: 4, width: 290, height: 18)
        estLabel.font = NSFont.systemFont(ofSize: NSFont.smallSystemFontSize)
        container.addSubview(estLabel)

        let previewDelegate = LaunchDialogPreviewDelegate(
            slotsField: slotsField,
            ctxField: ctxField,
            estLabel: estLabel,
            geometry: cachedGeometry,
            config: config
        )
        slotsField.delegate = previewDelegate
        ctxField.delegate = previewDelegate
        previewDelegate.updateEstimate()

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
        let response = withExtendedLifetime(previewDelegate) {
            alert.runModal()
        }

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

@MainActor
private final class LaunchDialogPreviewDelegate: NSObject, NSTextFieldDelegate {
    private let slotsField: NSTextField
    private let ctxField: NSTextField
    private let estLabel: NSTextField
    private let geometry: PackGeometry?
    private let config: ServiceConfig

    init(
        slotsField: NSTextField,
        ctxField: NSTextField,
        estLabel: NSTextField,
        geometry: PackGeometry?,
        config: ServiceConfig
    ) {
        self.slotsField = slotsField
        self.ctxField = ctxField
        self.estLabel = estLabel
        self.geometry = geometry
        self.config = config
    }

    func controlTextDidChange(_ obj: Notification) {
        updateEstimate()
    }

    func updateEstimate() {
        guard let geometry else {
            estLabel.stringValue = "Est. RAM: —"
            estLabel.textColor = .secondaryLabelColor
            return
        }
        guard let slots = LaunchConfigFormat.parseSlots(slotsField.stringValue),
              let ctx = LaunchConfigFormat.parseContextTokens(ctxField.stringValue) else {
            estLabel.stringValue = "Est. RAM: enter valid slots (1–64) and context (1–1M)"
            estLabel.textColor = .secondaryLabelColor
            return
        }
        let est = RamEstimator.estimate(geometry: geometry, config: config, slots: slots, ctxSize: ctx)
        estLabel.stringValue = RamEstimator.formatLine(est)
        estLabel.textColor = est.exceedsBudget ? .systemRed : .secondaryLabelColor
    }
}
