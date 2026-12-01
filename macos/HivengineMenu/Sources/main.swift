import AppKit
import Foundation

let options = CLIOptions.parse(arguments: CommandLine.arguments)

if !options.allowMultiple,
   let bundleId = Bundle.main.bundleIdentifier,
   !bundleId.isEmpty {
    let currentPID = ProcessInfo.processInfo.processIdentifier
    let others = NSRunningApplication.runningApplications(withBundleIdentifier: bundleId)
        .filter { $0.processIdentifier != currentPID }
    if !others.isEmpty {
        exit(0)
    }
}

let config = ServiceConfig.load(
    plistURL: options.plistURL,
    labelOverride: options.labelOverride
)
let serviceController = LaunchctlServiceController(
    label: config.label,
    plistPath: config.plistPath
)
let statsClient = HTTPStatsClient()

MainActor.assumeIsolated {
    let controller = MenuBarController(
        config: config,
        labelOverride: options.labelOverride,
        serviceController: serviceController,
        statsClient: statsClient
    )

    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    app.delegate = controller
    app.run()
}
