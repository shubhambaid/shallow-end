#!/usr/bin/env bash
# Pull small result files (json/csv/txt) from the Mac into results/. Never pulls weights, data or depth maps.
set -euo pipefail
REMOTE="${SHALLOWEND_REMOTE:-goosemini@100.104.128.73}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
rsync -av --prune-empty-dirs --include '*/' --include '*.json' --include '*.csv' --include '*.txt' \
  --exclude '*' "$REMOTE:shallowend/repo/results/" "$HERE/results/"
