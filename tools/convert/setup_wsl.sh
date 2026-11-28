#!/usr/bin/env bash
# Creates the spconv environment in WSL (Ubuntu 24.04). LiteRT's converter has no
# Windows wheels, so conversion runs here, not in Windows Python.
#
# Prerequisite (once):  sudo apt install python3.12-venv
# Usage:                bash setup_wsl.sh [path/to/ml-sharp checkout]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# Default: an ml-sharp checkout next to this repository (../_ext/ml-sharp), as the bench scripts expect.
ML_SHARP="${1:-$(cd "$HERE/../../.." && pwd)/_ext/ml-sharp}"
VENV="${SPCONV_VENV:-$HOME/venvs/spconv}"

python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# sharp's own deps include gsplat (CUDA build), which we don't need.
"$VENV/bin/pip" install --no-deps -e "$ML_SHARP"
"$VENV/bin/pip" install -e "$HERE"

echo
echo "Done. Activate with:  source $VENV/bin/activate"
