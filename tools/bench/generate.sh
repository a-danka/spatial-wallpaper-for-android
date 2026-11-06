#!/usr/bin/env bash
# Generates a scene on the phone end to end (photo -> .spscene) and pulls it back.
#
#   tools/bench/generate.sh [photo=../_ext/ml-sharp/data/teaser.jpg] [bundle=sharp-fp16-gpu]
#   PRECISION=fp32 DUMP=1 tools/bench/generate.sh ...   # GPU arithmetic; pull intermediate tensors
#   MODE=service SCREEN=off ADPF=1 tools/bench/generate.sh ...   # as the app will: FGS, screen off
#   FOCAL=2832.7 tools/bench/generate.sh crop.jpg   # override the focal length (px)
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
MODE="${MODE:-activity}"  # activity (on screen) or service (mediaProcessing FGS)
SCREEN="${SCREEN:-on}"  # off: turn the screen off before starting (use with MODE=service)
ADPF="${ADPF:-0}"
FOCAL="${FOCAL:-}"  # focal length in px to use instead of the photo's EXIF (or the 30 mm guess)
FAST="${FAST:-0}"  # 1: experimental 21-patch no-overlap layout; copy build/stages_fast_fp16/depth_decoder.tflite into the bundle as depth_decoder_fast.tflite first (not shipped: PLAN.md §4.2)
NAME="$(basename "${PHOTO%.*}")-$PRECISION"
if [[ $MODE == service ]]; then NAME="$NAME-svc-screen$SCREEN"; fi
if [[ $ADPF == 1 ]]; then NAME="$NAME-adpf"; fi
if [[ $FAST == 1 ]]; then NAME="$NAME-fast"; fi
if [[ -n $FOCAL ]]; then NAME="$NAME-f$FOCAL"; fi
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
if [[ $SCREEN == off ]]; then
    "$ADB" shell input keyevent KEYCODE_SLEEP
    sleep 10  # let the screen state and cgroups settle
else
    "$ADB" shell input keyevent KEYCODE_WAKEUP
fi
"$ADB" logcat -c
extras=(--es photo "$(basename "$PHOTO")" --es bundle "$BUNDLE" --es name "$NAME" --es precision "$PRECISION"
        --ez dump "$([[ $DUMP == 1 ]] && echo true || echo false)" --ez adpf "$([[ $ADPF == 1 ]] && echo true || echo false)"
        --ez fast "$([[ $FAST == 1 ]] && echo true || echo false)")
if [[ -n $FOCAL ]]; then extras+=(--ef focal_px "$FOCAL"); fi
if [[ $MODE == service ]]; then
    "$ADB" shell am start-foreground-service -n "$PKG/.GenerateService" "${extras[@]}" >/dev/null
else
    "$ADB" shell am start -n "$PKG/.GenerateActivity" "${extras[@]}" >/dev/null
fi
for _ in $(seq 1 600); do
    "$ADB" shell test -f "$RESULT" && break
    sleep 1
done
sleep 1
if [[ $SCREEN == off ]]; then "$ADB" shell input keyevent KEYCODE_WAKEUP; fi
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
