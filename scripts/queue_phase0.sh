#!/usr/bin/env bash
# Phase 0 queue on the Mac (run through scripts/remote.sh, so from an immutable code snapshot), one job at a time.
#   KITTI splits -> floors S, B on iBims and KITTI -> CDN vs HF weight check, H+ reference -> floors L, H+.
# Each step is resumable. A failing step is logged and the queue continues, then exits non-zero so the supervisor
# retries it (finished work is skipped); a broken data loader stops the queue at the self-test.
# Estimated 5 to 6 h (approved for overnight, 2026-11-30).
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
# macOS /bin/bash is 3.2: some errors (e.g. unbound variables) end the script with status 0. Only reaching the
# last line counts as finished; anything else exits 3 so the supervisor retries.
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
until [ -f "$ROOT/data/kitti_val_selection/.extracted" ]; do sleep 30; done
python -m shallowend.datasets
python -m shallowend.datasets --check || { echo "DATA CHECK FAILED"; exit 2; }
for SIZE in S B L H; do
  for HW in 480x640 352x1216; do step python -m shallowend.coreml_export $SIZE $HW --window 1; done
  step python -m shallowend.floor $SIZE --dataset ibims
  step python -m shallowend.floor $SIZE --dataset kitti
  if [ "$SIZE" = B ]; then
    while tmux has-session -t dl_models 2>/dev/null; do sleep 30; done
    step python -m shallowend.reference_check weights
    step python -m shallowend.reference_check example H
  fi
done
echo "queue_phase0 finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED  # non-zero: the supervisor retries (finished steps are skipped)
