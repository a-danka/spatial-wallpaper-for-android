#!/usr/bin/env bash
# Runs each SHARP stage on the phone in a fresh process and pulls the results.
#
#   tools/bench/run_bench.sh [accel=gpu] [precision=fp16] [stages...]
#
# Needs: the phone on adb, the benchmark APK built
# (./gradlew :benchmark:assembleRelease) and a bundle from `spconv bundle`.
set -euo pipefail
# Git Bash on Windows would rewrite device paths like /sdcard/... into C:/...
export MSYS_NO_PATHCONV=1
# ...so local paths handed to a Windows adb.exe are converted explicitly.
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.benchmark
ACCEL="${1:-gpu}"
PRECISION="${2:-fp16}"
shift $(( $# > 2 ? 2 : $# ))
STAGES=("${@:-patch_vit image_vit depth_decoder gaussian_decoder}")
STAGES=(${STAGES[@]})
BUNDLE=sharp-fp32-gpu
BUNDLE_DIR="$ROOT/tools/convert/bundles/$BUNDLE"
DEVICE_FILES="/sdcard/Android/data/$PKG/files"
OUT="$ROOT/tools/bench/results/$(date +%Y%m%d-%H%M%S)-$ACCEL-$PRECISION"

"$ADB" install -r -g "$(host_path "$ROOT/benchmark/build/outputs/apk/release/benchmark-release.apk")" >/dev/null
# The app creates its own model/result directories (ones adb's shell user creates
# under Android/data aren't traversable by the app).
"$ADB" shell am start -W -n "$PKG/.BenchActivity" --es stage init --es bundle "$BUNDLE" >/dev/null
for _ in $(seq 1 30); do
    "$ADB" shell test -d "$DEVICE_FILES/models/$BUNDLE" && break
    sleep 1
done

for stage in "${STAGES[@]}"; do
    local_file="$BUNDLE_DIR/$stage.tflite"
    remote_file="$DEVICE_FILES/models/$BUNDLE/$stage.tflite"
    # Re-exports can keep the exact byte size, so compare hashes, not sizes.
    remote_md5=$("$ADB" shell md5sum "$remote_file" 2>/dev/null | cut -d' ' -f1 || true)
    if [[ "$remote_md5" != "$(md5sum "$local_file" | cut -d' ' -f1)" ]]; then
        echo "pushing $stage.tflite"
        "$ADB" push "$(host_path "$local_file")" "$remote_file" >/dev/null
    fi
done

mkdir -p "$OUT"
for stage in "${STAGES[@]}"; do
    result="$DEVICE_FILES/results/$stage-$ACCEL-$PRECISION.json"
    "$ADB" shell rm -f "$result"
    "$ADB" shell am force-stop "$PKG"
    sleep 5  # let the GPU and memory settle between stages
    echo "== $stage ($ACCEL, $PRECISION)"
    "$ADB" shell am start -W -n "$PKG/.BenchActivity" \
        --es stage "$stage" --es accel "$ACCEL" --es precision "$PRECISION" --ei runs 3 >/dev/null
    for _ in $(seq 1 600); do
        "$ADB" shell test -f "$result" && break
        sleep 2
    done
    if "$ADB" pull "$result" "$(host_path "$OUT")/" >/dev/null 2>&1; then
        cat "$OUT/$(basename "$result")"
    else
        echo "no result for $stage; last log lines:"
        "$ADB" logcat -d -t 40 SpatialBench:V AndroidRuntime:E libc:F '*:S'
    fi
done
echo "results in $OUT"
