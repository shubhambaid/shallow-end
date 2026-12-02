#!/usr/bin/env bash
# H+ MLX 8-bit (w8g64:enc) candidates to replace the released float16 checkpoint, which overflows on some inputs:
#   bf16 (all unquantized parameters), bf16d32 (bf16, float32 decoder), fp16r32 (fp16, residual divisor, float32 decoder).
# Second run, with the argument fp16l32: fp16, float32 for the last encoder block, its reassemble stage and the decoder.
# Per candidate: build and reload check, Sintel single-image check, fidelity on the full test sets, latency.
set -uo pipefail
export PATH=/opt/homebrew/bin:$PATH
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
R=w8g64:enc
PRECS=${1:-bf16 bf16d32 fp16r32}
for P in $PRECS; do
  DIR=$ROOT/release/candidate-h-mlx-w8g64-$P
  step python -m shallowend.release_mlx H $P $R $DIR
  step python -m shallowend.release_check $DIR H
  for DS in ibims kitti; do
    step python -m shallowend.run_eval --group phase5-h-repair --split eval --size H --dataset $DS --backend mlx --device gpu --precision $P --recipe $R
    step python -m shallowend.compare $DS-eval__torch-H-mps-fp32 $DS-eval__mlx-H-gpu-$P-w8g64-enc --group phase5-h-repair --label "H $R: torch MPS FP32 vs MLX $P+$R"
  done
done
for P in fp16 $PRECS; do  # fp16: the released checkpoint again, in the same session
  step python -m shallowend.bench --backend mlx --size H --hw 480x640 --device gpu --precision $P --recipe $R --group phase5-h-repair-bench
done
echo "queue_h_repair finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED
