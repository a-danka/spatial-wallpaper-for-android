#!/usr/bin/env bash
# Times a cold and a warm load of one stage under several LiteRT GPU option variants.
# Each variant has its own GPU cache key, so the first load is cold and the second warm.
#
#   tools/bench/load_variants.sh [stage=patch_vit] [bundle=sharp-fp16-gpu]
set -euo pipefail
export MSYS_NO_PATHCONV=1
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.benchmark
STAGE="${1:-patch_vit}"
BUNDLE="${2:-sharp-fp16-gpu}"
RESULTS="/sdcard/Android/data/$PKG/files/results"
OUT="$ROOT/tools/bench/results/$(date +%Y%m%d-%H%M%S)-variants-$STAGE"
mkdir -p "$OUT"

# name|extra am-start arguments
VARIANTS=(
    "default|"
    "buffer|--es buffer_storage buffer --ez prefer_texture_weights false"
    "texture|--es buffer_storage texture_2d --ez prefer_texture_weights true"
    "opengl|--es gpu_backend opengl"
    "webgpu|--es gpu_backend webgpu"
)

"$ADB" install -r -g "$(host_path "$ROOT/benchmark/build/outputs/apk/release/benchmark-release.apk")" >/dev/null
for entry in "${VARIANTS[@]}"; do
    name="${entry%%|*}"
    extra="${entry#*|}"
    for pass in cold warm; do
        tag="-var-$name-$pass"
        result="$RESULTS/$STAGE-gpu-fp16$tag.json"
        "$ADB" shell am force-stop "$PKG"
        "$ADB" shell rm -f "$result"
        sleep 5
        "$ADB" shell input keyevent KEYCODE_WAKEUP  # screen off => little cores only
        # shellcheck disable=SC2086  # $extra is a list of arguments
        "$ADB" shell am start -n "$PKG/.BenchActivity" --es stage "$STAGE" --ei runs 2 --ez cache true \
            --es bundle "$BUNDLE" --es tag "$tag" $extra >/dev/null
        for _ in $(seq 1 300); do
            "$ADB" shell test -f "$result" && break
            sleep 2
        done
        "$ADB" pull "$result" "$(host_path "$OUT")/" >/dev/null 2>&1 || echo "{\"error\": \"no result\"}" > "$OUT/$(basename "$result")"
        printf '%-8s %-5s ' "$name" "$pass"
        grep -oE '"(load_ms|steady_ms|error|gpu_variant)": [^,}]*' "$OUT/$(basename "$result")" | tr '\n' ' '
        echo
    done
done
echo "results in $OUT"
