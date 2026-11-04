#!/usr/bin/env bash
# Measures warm stage loads/runs as the app will run them: a mediaProcessing
# foreground service with the screen off, with and without scheduling boosts.
# Needs a warm GPU cache for the stages (from an earlier CACHE=1 run_bench.sh run)
# and the phone unlocked when it starts; the script turns the screen off itself.
#
#   tools/bench/service_bench.sh [bundle=sharp-fp16-gpu] [stages...]
set -euo pipefail
export MSYS_NO_PATHCONV=1
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.benchmark
BUNDLE="${1:-sharp-fp16-gpu}"
shift $(( $# > 1 ? 1 : $# ))
STAGES=("${@:-patch_vit image_vit}")
STAGES=(${STAGES[@]})
RESULTS="/sdcard/Android/data/$PKG/files/results"
OUT="$ROOT/tools/bench/results/$(date +%Y%m%d-%H%M%S)-service-$BUNDLE"
mkdir -p "$OUT"

# name|how|screen|extra am arguments
SCENARIOS=(
    "activity-on|activity|on|"
    "service-off|service|off|"
    "service-off-prio|service|off|--ei thread_priority -4"
    "service-off-adpf|service|off|--ez adpf true"
    "service-off-both|service|off|--ei thread_priority -4 --ez adpf true"
)

"$ADB" install -r -g "$(host_path "$ROOT/benchmark/build/outputs/apk/release/benchmark-release.apk")" >/dev/null
for entry in "${SCENARIOS[@]}"; do
    IFS='|' read -r name how screen extra <<< "$entry"
    for stage in "${STAGES[@]}"; do
        tag="-svc-$name"
        result="$RESULTS/$stage-gpu-fp16$tag.json"
        "$ADB" shell am force-stop "$PKG"
        "$ADB" shell rm -f "$result"
        if [[ "$screen" == on ]]; then
            "$ADB" shell input keyevent KEYCODE_WAKEUP
        else
            "$ADB" shell input keyevent KEYCODE_SLEEP
        fi
        sleep 10  # let the screen state and cgroups settle
        args=(-n "$PKG/.$([[ "$how" == service ]] && echo BenchService || echo BenchActivity)"
              --es stage "$stage" --ei runs 2 --ez cache true --es bundle "$BUNDLE" --es tag "$tag")
        verb=$([[ "$how" == service ]] && echo start-foreground-service || echo start)
        # shellcheck disable=SC2086  # $extra is a list of arguments
        "$ADB" shell am "$verb" "${args[@]}" $extra >/dev/null
        for _ in $(seq 1 300); do
            "$ADB" shell test -f "$result" && break
            sleep 2
        done
        "$ADB" pull "$result" "$(host_path "$OUT")/" >/dev/null 2>&1 || echo "{\"error\": \"no result\"}" > "$OUT/$(basename "$result")"
        printf '%-18s %-10s ' "$name" "$stage"
        grep -oE '"(load_ms|steady_ms|error|cpuset_start|cpuset_after_load|screen_on|adpf)": [^,}]*' \
            "$OUT/$(basename "$result")" | tr '\n' ' '
        echo
    done
done
"$ADB" shell input keyevent KEYCODE_WAKEUP
echo "results in $OUT"
