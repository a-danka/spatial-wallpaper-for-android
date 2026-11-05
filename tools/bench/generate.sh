#!/usr/bin/env bash
# Generates a scene on the phone end to end (photo -> .spscene) and pulls it back.
#
#   tools/bench/generate.sh [photo=../_ext/ml-sharp/data/teaser.jpg] [bundle=sharp-fp16-gpu]
#   PRECISION=fp32 DUMP=1 tools/bench/generate.sh ...   # GPU arithmetic; pull intermediate tensors
#
# Needs the benchmark APK (./gradlew :benchmark:assembleRelease) and the phone
# unlocked: generation must run in /top-app (or a foreground service), see PLAN.md §4.2.
# Pushes any changed stage files from tools/convert/bundles/<bundle>, compose.tflite included
# (`spconv export --stage compose`, then copy it into the bundle).
set -euo pipefail
export MSYS_NO_PATHCONV=1
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.benchmark
PHOTO="${1:-$ROOT/../_ext/ml-sharp/data/teaser.jpg}"
BUNDLE="${2:-sharp-fp16-gpu}"
PRECISION="${PRECISION:-fp16}"
DUMP="${DUMP:-0}"
NAME="$(basename "${PHOTO%.*}")-$PRECISION"
FILES="/sdcard/Android/data/$PKG/files"
RESULT="$FILES/results/generate-$NAME.json"
OUT="$ROOT/tools/bench/results/$(date +%Y%m%d-%H%M%S)-generate-$NAME"
mkdir -p "$OUT"

"$ADB" install -r -g "$(host_path "$ROOT/benchmark/build/outputs/apk/release/benchmark-release.apk")" >/dev/null
"$ADB" shell am force-stop "$PKG"
"$ADB" shell am start -W -n "$PKG/.GenerateActivity" --ez init true --es bundle "$BUNDLE" >/dev/null
for _ in $(seq 1 30); do
    "$ADB" shell test -d "$FILES/photos" && "$ADB" shell test -d "$FILES/models/$BUNDLE" && break
    sleep 1
done
push_if_changed() {  # local remote
    local remote_md5
    remote_md5=$("$ADB" shell md5sum "$2" 2>/dev/null | cut -d' ' -f1 || true)
    if [[ "$remote_md5" != "$(md5sum "$1" | cut -d' ' -f1)" ]]; then
        echo "pushing $(basename "$1")"
        "$ADB" push "$(host_path "$1")" "$2" >/dev/null
    fi
}
push_if_changed "$PHOTO" "$FILES/photos/$(basename "$PHOTO")"
for model in "$ROOT/tools/convert/bundles/$BUNDLE"/*.tflite; do  # includes compose.tflite
    push_if_changed "$model" "$FILES/models/$BUNDLE/$(basename "$model")"
done

"$ADB" shell am force-stop "$PKG"
"$ADB" shell rm -f "$RESULT"
"$ADB" shell input keyevent KEYCODE_WAKEUP
"$ADB" logcat -c
"$ADB" shell am start -n "$PKG/.GenerateActivity" --es photo "$(basename "$PHOTO")" --es bundle "$BUNDLE" \
    --es name "$NAME" --es precision "$PRECISION" --ez dump "$([[ $DUMP == 1 ]] && echo true || echo false)" >/dev/null
for _ in $(seq 1 600); do
    "$ADB" shell test -f "$RESULT" && break
    sleep 1
done
sleep 1
"$ADB" logcat -d -s SpatialGenerate:V AndroidRuntime:E > "$OUT/logcat.txt" || true
"$ADB" pull "$RESULT" "$(host_path "$OUT")/" >/dev/null && cat "$OUT/$(basename "$RESULT")" || {
    echo "no result; last log lines:"
    tail -30 "$OUT/logcat.txt"
    exit 1
}
"$ADB" pull "$FILES/scenes/$NAME.spscene" "$(host_path "$OUT")/" >/dev/null && echo "scene: $OUT/$NAME.spscene"
if [[ $DUMP == 1 ]]; then
    "$ADB" pull "$FILES/debug/$NAME" "$(host_path "$OUT")/" >/dev/null && echo "tensors: $OUT/$NAME"
fi
