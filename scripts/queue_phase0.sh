#!/usr/bin/env bash
# Phase 0 queue on the Mac (run through scripts/remote.sh, so from an immutable code snapshot), one job at a time.
#   KITTI splits -> floors S, B on iBims and KITTI -> CDN vs HF weight check, H+ reference -> floors L, H+.
# Each step is resumable; a failing config is logged by shallowend.floor and the queue continues.
# Estimated 5 to 6 h (approved for overnight, 2026-11-30).
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
until [ -f "$ROOT/data/kitti_val_selection/.extracted" ]; do sleep 30; done
python -m shallowend.datasets
for SIZE in S B L H; do
  for HW in 480x640 352x1216; do python -m shallowend.coreml_export $SIZE $HW --window 1 || echo "EXPORT FAILED $SIZE $HW"; done
  python -m shallowend.floor $SIZE --dataset ibims
  python -m shallowend.floor $SIZE --dataset kitti
  if [ "$SIZE" = B ]; then
    while tmux has-session -t dl_models 2>/dev/null; do sleep 30; done
    python -m shallowend.reference_check weights
    python -m shallowend.reference_check example H
  fi
done
echo "queue_phase0 done"
