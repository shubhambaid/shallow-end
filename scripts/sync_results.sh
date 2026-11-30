#!/usr/bin/env bash
# Pull small result files (json/csv/txt) from the Mac into results/. Never pulls weights, data or depth maps.
set -euo pipefail
# user@host of the Mac: $SHALLOWEND_REMOTE, else the first line of the untracked .remote file at the repo root.
REMOTE="${SHALLOWEND_REMOTE:-$(head -n1 "$(cd "$(dirname "$0")/.." && pwd)/.remote" 2>/dev/null)}"
[ -n "$REMOTE" ] || { echo "set SHALLOWEND_REMOTE=user@host or write it to .remote" >&2; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
rsync -av --prune-empty-dirs --include '*/' --include '*.json' --include '*.csv' --include '*.txt' \
  --exclude '*' "$REMOTE:shallowend/repo/results/" "$HERE/results/"
python3 "$HERE/scripts/scrub_results.py" "$HERE/results" | tail -1  # published files carry no host paths
