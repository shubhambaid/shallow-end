#!/usr/bin/env bash
# Phase 3 round 2 (supervised, resumable), chosen from the round 1 screening (notebook, 2026-12-01 07:10 IST). Runs after round 1 and before the video queue (the HF release waits on it).
#   1. Confirmation on the full evaluation splits (100 iBims-1, 200 KITTI) against ground truth, for the recipes that
#      were lossless on the floor splits and for the matched-size question: is a compressed bigger model better than
#      an uncompressed smaller one of about the same package size (L 4 bit ~ B FP16, H+ 4 bit < L FP16, B 4 bit ~ S FP16)?
#   2. The Neural Engine on 8-bit palettization (round 1 found 8-bit linear broken there; 6-bit grouped was fine).
# No mixed recipes: the encoder blocks hold most of the weights (from package sizes) and are the sensitive part, so
# compressing the decoder harder saves little.
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
# macOS /bin/bash is 3.2: some errors (e.g. unbound variables) end the script with status 0. Only reaching the
# last line counts as finished; anything else exits 3 so the supervisor retries.
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
until [ -f "$ROOT/jobs/q_phase3/done" ] || [ -f "$ROOT/jobs/q_phase3/gave_up" ]; do sleep 60; done
python -m shallowend.datasets --check || { echo "DATA CHECK FAILED"; exit 2; }
hw_for() { case $1 in ibims) echo 480x640 ;; kitti) echo 352x1216 ;; esac; }

cml_recipes() { case $1 in
  S) echo "lin8:all pal8:all" ;;
  B) echo "lin8:all pal8:all lin4b32:all" ;;
  L) echo "lin8:all pal8:all pal6g16:all lin4b32:all" ;;
  H) echo "lin8:all pal6g16:all lin4b32:all" ;;
esac; }
mlx_recipes() { case $1 in
  S|B) echo "w8g32:enc w6g32:enc" ;;
  L|H) echo "w8g64:enc w6g64:enc w4g64:enc" ;;
esac; }

ev() { step python -m shallowend.run_eval --group phase3-confirm --split eval "$@"; }
pair() { step python -m shallowend.compare "$1" "$2" --group phase3-confirm --label "$3"; }
for SIZE in S B L H; do
  P=$(python -m shallowend.mlx_port base $SIZE)
  for DS in ibims kitti; do
    REF="$DS-eval__torch-$SIZE-mps-fp32"
    for R in $(cml_recipes $SIZE); do
      rs=${R//:/-}
      step python -m shallowend.coreml_quant $SIZE $(hw_for $DS) $R   # skipped when the package exists
      ev --size $SIZE --dataset $DS --backend coreml --device coreml --precision fp16 --compute-units gpu --recipe $R
      pair "$REF" "$DS-eval__coreml-$SIZE-coreml-fp16-gpu-$rs" "$SIZE $R/gpu: torch MPS FP32 vs Core ML $R (gpu)"
    done
    ev --size $SIZE --dataset $DS --backend mlx --device gpu --precision $P
    for R in $(mlx_recipes $SIZE); do
      rs=${R//:/-}
      ev --size $SIZE --dataset $DS --backend mlx --device gpu --precision $P --recipe $R
      pair "$REF" "$DS-eval__mlx-$SIZE-gpu-$P-$rs" "$SIZE $R: torch MPS FP32 vs MLX $P+$R"
      pair "$DS-eval__mlx-$SIZE-gpu-$P" "$DS-eval__mlx-$SIZE-gpu-$P-$rs" "$SIZE $R-vs-$P: MLX $P vs MLX $P+$R"
    done
  done
done

# Latency of the MLX base where it is fp16s (L since 2026-12-01: fp16 with the residual divisor), plain and quantized.
for SIZE in S B L H; do
  P=$(python -m shallowend.mlx_port base $SIZE)
  [ $P = fp16s ] || continue
  step python -m shallowend.bench --backend mlx --size $SIZE --hw 480x640 --device gpu --precision $P --group phase3-bench
  for R in $(mlx_recipes $SIZE); do
    step python -m shallowend.bench --backend mlx --size $SIZE --hw 480x640 --device gpu --precision $P --recipe $R --group phase3-bench
  done
done

# Neural Engine, floor splits, against the CPU FP32 reference like round 1.
for SIZE in S B L; do
  for DS in ibims kitti; do
    for R in pal8:all; do
      rs=${R//:/-}
      step python -m shallowend.coreml_quant $SIZE $(hw_for $DS) $R
      step python -m shallowend.run_eval --group phase3-coreml --split floor --size $SIZE --dataset $DS --backend coreml \
        --device coreml --precision fp16 --compute-units ane --recipe $R
      step python -m shallowend.compare "$DS-floor__torch-$SIZE-cpu-fp32" "$DS-floor__coreml-$SIZE-coreml-fp16-ane-$rs" \
        --group phase3-coreml --label "$SIZE $R/ane: torch CPU FP32 vs Core ML $R (ane)"
    done
  done
done
echo "queue_phase3b finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED
