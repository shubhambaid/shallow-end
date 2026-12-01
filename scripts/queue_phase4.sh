#!/usr/bin/env bash
# Phase 4 part A (supervised, resumable): temporal stability at full precision, every size, every video mode.
# Sources: Sintel scenes (GT depth and flow; all 23 for S and B, every second scene for L and H+, so cross-size
# comparisons use the shared 12-scene subset) and the three public clips (120 frames, 854x480).
# The reference (torch MPS FP32, buffered 16/4) runs first for each source. Compressed variants are part B, chosen
# from the Phase 3 results.
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
# macOS /bin/bash is 3.2: some errors (e.g. unbound variables) end the script with status 0. Only reaching the
# last line counts as finished; anything else exits 3 so the supervisor retries.
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
until [ -f "$ROOT/jobs/q_phase3b/done" ] || [ -f "$ROOT/jobs/q_phase3b/gave_up" ]; do sleep 60; done  # after compression round 2
python -m shallowend.datasets --check || { echo "DATA CHECK FAILED"; exit 2; }
SCENES=$(python -c "from shallowend.datasets import sintel_scenes; print(' '.join(sintel_scenes()))") || { echo "NO SINTEL"; exit 2; }
HALF=$(python -c "from shallowend.datasets import sintel_scenes; print(' '.join(sintel_scenes()[::2]))")

v() { step python -m shallowend.video "$@"; }
for SIZE in S B L H; do
  if [ $SIZE = S ] || [ $SIZE = B ]; then SC="$SCENES"; else SC="$HALF"; fi
  SOURCES="clip/fixed_crosswalk clip/walk clip/drive $(for s in $SC; do printf 'sintel/%s ' $s; done)"
  P=$(python -m shallowend.mlx_port base $SIZE)  # MLX base: fp16, or bf16 where fp16 overflows
  for SRC in $SOURCES; do
    v --source $SRC --size $SIZE --backend torch --device mps --precision fp32 --mode buffered --window 16 --overlap 4
    v --source $SRC --size $SIZE --backend torch --device mps --precision fp32 --mode frame
    v --source $SRC --size $SIZE --backend torch --device mps --precision fp32 --mode unbuffered --window 16
    v --source $SRC --size $SIZE --backend torch --device mps --precision fp32 --mode unbuffered --window 4
    v --source $SRC --size $SIZE --backend torch --device mps --precision bf16 --mode buffered --window 16 --overlap 4
    v --source $SRC --size $SIZE --backend coreml --device gpu --precision fp16 --mode w1
    v --source $SRC --size $SIZE --backend coreml --device gpu --precision fp16 --mode w4
    v --source $SRC --size $SIZE --backend coreml --device ane --precision fp16 --mode w4
    v --source $SRC --size $SIZE --backend mlx --device gpu --precision $P --mode buffered --window 16 --overlap 4
    v --source $SRC --size $SIZE --backend mlx --device gpu --precision $P --mode unbuffered --window 4
  done
done
echo "queue_phase4 finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED
