#!/usr/bin/env bash
# Installs the Spatial Wallpaper app and pushes the SHARP model bundle into it.
#
#   tools/app/install_models.sh [bundle=sharp-fp16-gpu]
#
# The bundle comes from tools/convert/bundles/<bundle> (`spconv bundle`, `spconv fp16`)
# plus compose.tflite (`spconv export --stage compose`). The weights are under the
# Apple Machine Learning Research Model License: research use only, never redistribute.
set -euo pipefail
export MSYS_NO_PATHCONV=1
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.wallpaper
BUNDLE="${1:-sharp-fp16-gpu}"
SRC="$ROOT/tools/convert/bundles/$BUNDLE"
DST="/sdcard/Android/data/$PKG/files/models/$BUNDLE"

[[ -f "$SRC/compose.tflite" ]] || cp "$ROOT/tools/convert/build/stages/compose.tflite" "$SRC/"
"$ADB" install -r -g "$(host_path "$ROOT/wallpaper/build/outputs/apk/release/wallpaper-release.apk")" >/dev/null
# The app must create its own Android/data folders (the shell user's are unusable).
"$ADB" shell am start -W -n "$PKG/.MainActivity" >/dev/null
for _ in $(seq 1 30); do
    "$ADB" shell test -d "$DST" && break
    sleep 1
done
for file in "$SRC"/*; do
    name="$(basename "$file")"
    remote_md5=$("$ADB" shell md5sum "$DST/$name" 2>/dev/null | cut -d' ' -f1 || true)
    if [[ "$remote_md5" != "$(md5sum "$file" | cut -d' ' -f1)" ]]; then
        echo "pushing $name"
        "$ADB" push "$(host_path "$file")" "$DST/$name" >/dev/null
    fi
done
echo "bundle $BUNDLE installed; reopen the app"
