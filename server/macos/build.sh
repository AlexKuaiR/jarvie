#!/bin/bash
# Build the menu bar button and install it as ~/Applications/Jarvie.app.
# Run it from your own terminal: it saves this checkout's location and your PATH in the app, so run
# it again if either changes. macOS then asks for the microphone again.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
app="${1:-$HOME/Applications/Jarvie.app}"

mkdir -p "$app/Contents/MacOS"
xcrun swiftc -O -swift-version 5 "$here/JarvieMenu.swift" -o "$app/Contents/MacOS/Jarvie"

plist="$app/Contents/Info.plist"
printf '{}' | plutil -convert xml1 -o "$plist" -
set_key() { plutil -replace "$1" "$2" "$3" "$plist"; }
set_key CFBundleIdentifier -string local.jarvie.menu
set_key CFBundleName -string Jarvie
set_key CFBundleExecutable -string Jarvie
set_key CFBundlePackageType -string APPL
set_key CFBundleVersion -string 1
set_key LSMinimumSystemVersion -string 13.0
set_key LSUIElement -bool true
set_key NSMicrophoneUsageDescription -string "Jarvie listens for \"Jarvie, wake up\"."
set_key JarvieServer -string "$(dirname "$here")"
set_key JarviePath -string "$PATH"

codesign --force --sign - "$app"
echo "Installed $app. Start it with: open \"$app\""
