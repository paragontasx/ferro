#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
LAUNCH=true
for arg in "$@"; do
    case "$arg" in
        --no-launch) LAUNCH=false ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

"$DIR/build.sh"

DEST_APPS="$HOME/Applications"
DEST_APP="$DEST_APPS/HivengineMenu.app"
DEST_BIN="$DEST_APP/Contents/MacOS/HivengineMenu"
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$LAUNCH_AGENTS_DIR/com.hivengine.menubar.plist"

mkdir -p "$DEST_APPS" "$LAUNCH_AGENTS_DIR"

# Stop only an existing menu bar helper process (never com.hivengine.speed-v1).
if pgrep -x HivengineMenu >/dev/null 2>&1; then
    pkill -x HivengineMenu >/dev/null 2>&1 || true
    for _ in $(seq 1 20); do
        if ! pgrep -x HivengineMenu >/dev/null 2>&1; then
            break
        fi
        sleep 0.1
    done
fi

rm -rf "$DEST_APP"
cp -R "$DIR/build/HivengineMenu.app" "$DEST_APP"
/usr/bin/codesign --force --sign - "$DEST_APP"

cat >"$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>KeepAlive</key>
	<false/>
	<key>Label</key>
	<string>com.hivengine.menubar</string>
	<key>LimitLoadToSessionType</key>
	<string>Aqua</string>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>ProgramArguments</key>
	<array>
		<string>$DEST_BIN</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
</dict>
</plist>
EOF

/usr/bin/plutil -lint "$PLIST_PATH"

if [ "$LAUNCH" = true ]; then
    open "$DEST_APP"
fi

echo "Installed $DEST_APP"
echo "Login LaunchAgent: $PLIST_PATH"
