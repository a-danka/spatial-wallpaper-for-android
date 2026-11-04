#!/usr/bin/env bash
# Records a simpleperf call-graph profile of one stage's load + run on the phone.
#
#   tools/bench/profile_load.sh [stage=patch_vit] [bundle=sharp-fp16-gpu] [seconds=75]
#
# Needs the profileable benchmark APK installed (run_bench.sh installs it) and, for a
# warm load, a GPU cache left by an earlier CACHE=1 run. Writes perf.data and a report
# to tools/bench/results/profile-<time>-<stage>/.
set -euo pipefail
export MSYS_NO_PATHCONV=1
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ADB="${ADB:-adb}"
PKG=dev.spatialwallpaper.benchmark
STAGE="${1:-patch_vit}"
BUNDLE="${2:-sharp-fp16-gpu}"
SECONDS_TO_RECORD="${3:-75}"
RESULT="/sdcard/Android/data/$PKG/files/results/$STAGE-gpu-fp16-prof.json"
PERF=/data/local/tmp/perf.data
OUT="$ROOT/tools/bench/results/profile-$(date +%Y%m%d-%H%M%S)-$STAGE"
mkdir -p "$OUT"

"$ADB" shell am force-stop "$PKG"
"$ADB" shell rm -f "$RESULT" "$PERF"
sleep 3
# --app waits for the process to appear, so start recording first, then launch.
"$ADB" shell simpleperf record --app "$PKG" -g --duration "$SECONDS_TO_RECORD" -f 1000 -o "$PERF" \
    > "$OUT/record.log" 2>&1 &
recorder=$!
sleep 3
"$ADB" shell am start -n "$PKG/.BenchActivity" --es stage "$STAGE" --ei runs 1 --ez cache true \
    --es bundle "$BUNDLE" --es tag -prof >/dev/null
wait "$recorder" || true

"$ADB" shell cat "$RESULT" > "$OUT/result.json" 2>/dev/null || echo "no result yet" > "$OUT/result.json"
"$ADB" pull "$PERF" "$(host_path "$OUT")/perf.data" >/dev/null
# Per-thread time, then the hottest functions with their callers.
"$ADB" shell simpleperf report -i "$PERF" --sort comm,tid -n > "$OUT/threads.txt" 2>&1
"$ADB" shell simpleperf report -i "$PERF" --sort dso,symbol -n --percent-limit 0.5 > "$OUT/symbols.txt" 2>&1
"$ADB" shell simpleperf report -i "$PERF" --sort dso,symbol -g caller --percent-limit 2 > "$OUT/callgraph.txt" 2>&1
echo "$OUT"
