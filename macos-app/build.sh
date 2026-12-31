#!/usr/bin/env bash
# Build "Colab Relay.app" into ~/Applications (or into the folder given as $1) from main.swift and make-icon.py.
# Quit the app first with "Quit, Keep Running" before rebuilding.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
app="${1:-$HOME/Applications}/Colab Relay.app"

[ icon.icns -nt make-icon.py ] || { uv run --quiet --no-project --with pillow python make-icon.py . && iconutil -c icns icon.iconset -o icon.icns; }

new="$(mktemp -d)/Colab Relay.app"
mkdir -p "$new/Contents/MacOS" "$new/Contents/Resources"
swiftc -O -swift-version 5 -o "$new/Contents/MacOS/Colab Relay" main.swift
cp icon.icns "$new/Contents/Resources/icon.icns"
cat > "$new/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Colab Relay</string>
  <key>CFBundleExecutable</key><string>Colab Relay</string>
  <key>CFBundleIdentifier</key><string>local.colab-relay</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSDocumentsFolderUsageDescription</key><string>Colab Relay syncs linked project folders in Documents to headless Google Colab runtimes and writes inbox results back.</string>
</dict></plist>
PLIST
codesign --force --sign - "$new" 2>/dev/null
mkdir -p "$(dirname "$app")"
rm -rf "$app"
mv "$new" "$app"
echo "built $app"
