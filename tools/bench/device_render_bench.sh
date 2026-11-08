#!/usr/bin/env bash
# Like render_bench.sh, for a scene already on the phone (e.g. an app scene in
# files/scenes): no push, no install. Prints the result JSON. EXTRA adds am extras
# (e.g. "--ez fit true --ef fit_threshold 8"), TAG_SUFFIX names the run.
#
#   [SCALE=1] [DEBUG=0] [FRAMES=300] tools/bench/device_render_bench.sh photo-123.spscene [intensity=0.3]
set -euo pipefail
export MSYS_NO_PATHCONV=1
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.wallpaper
NAME="$1"
INTENSITY="${2:-0.3}"
SCALE="${SCALE:-1}"
DEBUG="${DEBUG:-0}"
FRAMES="${FRAMES:-300}"
DEVICE_FILES="/sdcard/Android/data/$PKG/files"
TAG="-$(basename "$NAME" .spscene)-i$INTENSITY-s$SCALE-d$DEBUG${TAG_SUFFIX:-}"
RESULT="$DEVICE_FILES/results/render$TAG.json"
# Never force-stop the package (it hosts the live wallpaper): wait for :bench to exit.
for _ in $(seq 1 60); do [[ -z "$("$ADB" shell pidof "$PKG:bench" | tr -d '\r')" ]] && break; sleep 1; done
"$ADB" shell rm -f "$RESULT"
"$ADB" shell am start -n "$PKG/.RenderBenchActivity" --es scene "$NAME" --ef intensity "$INTENSITY" \
    --ei frames "$FRAMES" --ef scale "$SCALE" --ei debug "$DEBUG" --es tag "$TAG" ${EXTRA:-} >/dev/null
for _ in $(seq 1 120); do "$ADB" shell test -f "$RESULT" && break; sleep 1; done
"$ADB" shell cat "$RESULT"
