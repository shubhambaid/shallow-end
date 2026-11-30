#!/usr/bin/env bash
# Phase 2 queue (supervised, resumable): the mlx-vlm port, validated and measured like the other backends.
#   1. block-by-block and end-to-end validation against PyTorch CPU FP32, every size
#   2. MLX FP32 / bf16 / fp16 on the floor splits, compared with the same CPU FP32 reference as Phase 0
#   3. MLX latency and peak memory at the Phase 1 sizes
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
# macOS /bin/bash is 3.2: some errors (e.g. unbound variables) end the script with status 0. Only reaching the
# last line counts as finished; anything else exits 3 so the supervisor retries.
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
until [ -f "$ROOT/jobs/q_phase1/done" ] || [ -f "$ROOT/jobs/q_phase1/gave_up" ]; do sleep 60; done
python -m shallowend.datasets --check || { echo "DATA CHECK FAILED"; exit 2; }
for SIZE in S B L H; do step python -m shallowend.mlx_validate $SIZE --items 3; done
for SIZE in S B L H; do
  for DS in ibims kitti; do
    for P in fp32 bf16 fp16; do
      step python -m shallowend.run_eval --group phase2-mlx --split floor --size $SIZE --dataset $DS --backend mlx --device gpu --precision $P
      step python -m shallowend.compare "$DS-floor__torch-$SIZE-cpu-fp32" "$DS-floor__mlx-$SIZE-gpu-$P" --group phase2-mlx --label "$SIZE f_$P: torch CPU FP32 vs MLX $P"
    done
  done
done
for SIZE in S B L H; do
  for HW in 480x640 352x1216 436x1024 480x854; do
    for P in fp32 bf16 fp16; do
      # no latency for a precision whose output is not finite (MLX L at FP16 overflows)
      [ $P = fp16 ] && [ "$(python -m shallowend.mlx_port base $SIZE)" != fp16 ] && continue
      step python -m shallowend.bench --backend mlx --size $SIZE --hw $HW --device gpu --precision $P; done
  done
done
echo "queue_phase2 finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED
