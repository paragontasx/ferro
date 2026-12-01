# HivengineMenu

Lightweight macOS menu bar companion (`LSUIElement`) for controlling the Hivengine `launchd` service (`com.hivengine.speed-v1` by default) and viewing live `/stats` telemetry.

## Features

- **Menu bar icon**: vector hexagon + `H` mark with a status dot (amber when ready, gray when loading/starting/pausing, red on stopping/error, dimmed without dot when paused).
- **Pause & Start**: `Pause Service (Free RAM)` runs `launchctl bootout` so the model unloads and frees unified memory; `Start Service` reloads it with `launchctl bootstrap`.
- **Restart Service**: cleanly stops and starts the `launchd` service (and highlights as `Restart to Apply (…)` when saved launch config differs from the live server).
- **Launch Config**: `Slots` (`--max-concurrent`, 1–64), `Context / Slot` (`--ctx-size`, 32K–1M presets), and `Configure Slots & Context…` write directly to the LaunchAgent plist (`ProgramArguments`) for the next start/restart, with approximate RAM estimation (`Est. RAM: ~…`) shown directly underneath and live in the dialog.
- **Quit behavior**:
  - `Quit Hivengine` stops the `launchd` service if loaded, then exits the menu bar app.
  - Hold `Option` (`⌥`) to switch it to `Quit Menu Bar Only (Keep Service Running)`.
- **Live telemetry**: shows model, RAM vs budget, active/waiting slots, decode speed (`tok/s`), cache hit %, and uptime from `GET /stats`.
- **Quick links**: `Open Dashboard`, `View Error Log`, `Open Logs Folder`, and `Start Menu Bar at Login` toggle (`~/Library/LaunchAgents/com.hivengine.menubar.plist`).

## Build, Test, Install

```bash
./test.sh      # unit tests + loopback HTTP /stats test (no live launchctl changes)
./build.sh     # builds build/HivengineMenu.app
./install.sh   # installs to ~/Applications/HivengineMenu.app + login LaunchAgent and launches
```

Pass `--plist <path>` or set `HIVENGINE_MENU_PLIST` to target a different LaunchAgent plist.
