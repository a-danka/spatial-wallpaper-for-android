#!/usr/bin/env bash
# Measures the splat renderer's GPU time per frame on the phone (Phase 0b).
#
#   [SCALE=0.33] tools/bench/render_bench.sh [scene=tools/convert/build/ref.spscene] [intensity=0.5] [frames=600]
#
# SCALE is the render scale (fraction of the screen resolution the splats are drawn at);
# DEBUG selects a cost probe (1 cull all, 2 tiny quads, 3 flat fragments).
#
# Needs the wallpaper APK built (./gradlew :wallpaper:assembleRelease) and the phone
# unlocked. Renders full screen along a circular eye path (RenderBenchActivity).
set -euo pipefail
export MSYS_NO_PATHCONV=1
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.wallpaper
SCENE="${1:-$ROOT/tools/convert/build/ref.spscene}"
INTENSITY="${2:-0.5}"
FRAMES="${3:-600}"
SCALE="${SCALE:-1}"
DEBUG="${DEBUG:-0}"  # cost probes, see SplatRenderer.setDebugMode
DEVICE_FILES="/sdcard/Android/data/$PKG/files"
NAME="$(basename "$SCENE")"
TAG="-$(basename "$NAME" .spscene)-i$INTENSITY-s$SCALE-d$DEBUG"
RESULT="$DEVICE_FILES/results/render$TAG.json"
OUT="$ROOT/tools/bench/results/$(date +%Y%m%d-%H%M%S)-render$TAG"
mkdir -p "$OUT"

# Never force-stop the package: it also hosts the live wallpaper, and Android drops a
# force-stopped live wallpaper. The bench activity runs in its own :bench process and
# exits by itself; wait for the previous one to go.
wait_bench() {
    for _ in $(seq 1 60); do
        [[ -z "$("$ADB" shell pidof "$PKG:bench" | tr -d '')" ]] && return
        sleep 1
    done
    echo "warning: $PKG:bench still running" >&2
}

"$ADB" install -r -g "$(host_path "$ROOT/wallpaper/build/outputs/apk/release/wallpaper-release.apk")" >/dev/null
# The app must create its own Android/data folders (see run_bench.sh).
wait_bench
"$ADB" shell am start -W -n "$PKG/.RenderBenchActivity" --es scene init >/dev/null
for _ in $(seq 1 30); do
    "$ADB" shell test -d "$DEVICE_FILES/scenes" && break
    sleep 1
done
remote_md5=$("$ADB" shell md5sum "$DEVICE_FILES/scenes/$NAME" 2>/dev/null | cut -d' ' -f1 || true)
if [[ "$remote_md5" != "$(md5sum "$SCENE" | cut -d' ' -f1)" ]]; then
    echo "pushing $NAME"
    "$ADB" push "$(host_path "$SCENE")" "$DEVICE_FILES/scenes/$NAME" >/dev/null
fi

wait_bench
"$ADB" shell rm -f "$RESULT"
"$ADB" shell input keyevent KEYCODE_WAKEUP
sleep 3
"$ADB" shell am start -n "$PKG/.RenderBenchActivity" --es scene "$NAME" --ef intensity "$INTENSITY" \
    --ei frames "$FRAMES" --ef scale "$SCALE" --ei debug "$DEBUG" --es tag "$TAG" >/dev/null
for _ in $(seq 1 120); do
    "$ADB" shell test -f "$RESULT" && break
    sleep 1
done
"$ADB" pull "$RESULT" "$(host_path "$OUT")/" >/dev/null && cat "$OUT/$(basename "$RESULT")" || {
    echo "no result; last log lines:"
    "$ADB" logcat -d -t 60 SpatialRenderBench:V SpatialRender:V AndroidRuntime:E libc:F DEBUG:F '*:S'
}
echo
echo "results in $OUT"
