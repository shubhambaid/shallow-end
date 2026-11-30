#!/usr/bin/env bash
# Phase 0 queue on the Mac, one job at a time (no contention):
#   wait for the B/L reference run and for KITTI -> fixed splits -> Core ML export B at 352x1216 -> floor S -> floor B
#   -> once all weights are in: CDN vs HF weight check and the H+ reference example.
# Floors for L and H+ are left for a separate, announced run (each is longer).
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
while tmux has-session -t ref_BL 2>/dev/null; do sleep 20; done
until [ -f "$ROOT/data/kitti_val_selection/.extracted" ]; do sleep 30; done
python -m shallowend.datasets
python -m shallowend.coreml_export B 352x1216 --window 1
python -m shallowend.floor S
python -m shallowend.floor B
while tmux has-session -t dl_models 2>/dev/null; do sleep 30; done
python -m shallowend.reference_check weights
python -m shallowend.reference_check example H
echo "queue_phase0 done"
