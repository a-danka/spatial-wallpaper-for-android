#!/usr/bin/env bash
# Golden-scene regression test of on-device generation (PLAN.md §8): generates the
# reference photo on the phone twice (the second run is warm and timed), then checks
# the scene against the desktop reference with `spconv regress` (header, LPIPS at five
# eyes, wall time). Exits non-zero if any check fails. Run it after changing the
# models, the generation glue or the app's generation path.
#
#   tools/bench/regress.sh [photo=../_ext/ml-sharp/data/teaser.jpg] [bundle=sharp-fp16-gpu]
#
# Needs: the benchmark APK built (./gradlew :benchmark:assembleRelease), the phone
# unlocked (generation must run in /top-app), the WSL venv with `lpips`
# (uv pip install lpips), and the desktop reference scene for the photo:
#   spconv check-split -i <photo> --ply build/ref.ply && spconv scene --out build/ref.spscene
set -euo pipefail
export MSYS_NO_PATHCONV=1

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PHOTO="${1:-$ROOT/../_ext/ml-sharp/data/teaser.jpg}"
BUNDLE="${2:-sharp-fp16-gpu}"
REFERENCE="${REFERENCE:-$ROOT/tools/convert/build/ref.spscene}"
[[ -f "$REFERENCE" ]] || { echo "missing reference scene $REFERENCE (see the header)"; exit 2; }

for run in cold warm; do
    echo "== generation ($run)"
    bash "$ROOT/tools/bench/generate.sh" "$PHOTO" "$BUNDLE" | grep -E '"total"|"error"|no result' || true
done
NAME="$(basename "${PHOTO%.*}")-fp16$([[ "${FAST:-0}" == 1 ]] && echo -fast || true)"
OUT="$(ls -d "$ROOT"/tools/bench/results/*-generate-"$NAME" | tail -1)"
[[ -f "$OUT/$NAME.spscene" ]] || { echo "FAIL: no scene from the phone in $OUT"; exit 1; }

# Git Bash paths (/e/Git/...) are /mnt/e/Git/... inside WSL; elsewhere they pass through.
to_wsl() { if command -v cygpath >/dev/null; then echo "/mnt$(cygpath -u "$1")"; else echo "$1"; fi; }
echo "== regression check"
wsl -d Ubuntu-24.04 -- bash -c "cd '$(to_wsl "$ROOT/tools/convert")' && ~/venvs/spconv/bin/python -m spconv.cli regress \
    '$(to_wsl "$OUT/$NAME.spscene")' --reference '$(to_wsl "$REFERENCE")' --result '$(to_wsl "$OUT/generate-$NAME.json")' \
    2> >(grep -vE 'Warn|warn' >&2)"
