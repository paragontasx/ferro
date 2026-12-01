#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$DIR/build"
APP_DIR="$BUILD_DIR/HivengineMenu.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
BIN_PATH="$MACOS_DIR/HivengineMenu"

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR"

/usr/bin/swiftc \
    -O \
    -target arm64-apple-macosx14.0 \
    -warnings-as-errors \
    -framework AppKit \
    -framework Foundation \
    "$DIR"/Sources/*.swift \
    -o "$BIN_PATH"

cp "$DIR/Resources/Info.plist" "$APP_DIR/Contents/Info.plist"
chmod 755 "$BIN_PATH"

/usr/bin/codesign --force --sign - "$APP_DIR"

echo "Built $APP_DIR"
