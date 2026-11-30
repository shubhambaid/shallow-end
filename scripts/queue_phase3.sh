#!/usr/bin/env bash
# Phase 3 round 1 (supervised, resumable): compression screening on the floor splits (50 iBims + 50 KITTI).
#   Core ML: recipes on our FP16 packages, evaluated on CPU_AND_GPU (main recipes also on CPU_AND_NE), compared with
#            the torch CPU FP32 reference and with the FP16 package on the same compute unit.
#   MLX:     recipes on a reduced-precision base (fp16, or bf16 where fp16 overflows: see mlx_port.base_precision),
#            compared with the same reference and with the unquantized base.
#   Sensitivity: the most aggressive standard setting on one component at a time.
#   Latency: every variant at 480x640, last.
# Round 2 (mixed recipes, confirmation on the full splits) is chosen from these results.
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
# macOS /bin/bash is 3.2: some errors (e.g. unbound variables) end the script with status 0. Only reaching the
# last line counts as finished; anything else exits 3 so the supervisor retries.
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
until [ -f "$ROOT/jobs/q_phase2/done" ] || [ -f "$ROOT/jobs/q_phase2/gave_up" ]; do sleep 60; done
python -m shallowend.datasets --check || { echo "DATA CHECK FAILED"; exit 2; }
python -c "import sklearn" || { echo "scikit-learn missing (k-means palettization)"; exit 2; }

CML_MAIN="lin8:all lin4b32:all pal8:all pal6:all pal4:all pal6g16:all pal4g16:all lin4b32:enc pal4g16:enc"
CML_SENS="pal4:within pal4:cross pal4:patch pal4:reassemble pal4:decoder pal4:head"
CML_H="lin8:all lin4b32:all pal6g16:all pal4g16:all pal4g16:within pal4g16:cross pal4g16:dec"
MLX_MAIN="w8g64:enc w8g32:enc w6g64:enc w6g32:enc w5g32:enc w4g64:enc w4g32:enc w4g32mx:enc w8g64:all w4g32:all"
MLX_SENS="w4g32:within w4g32:cross w4g32:fov"
hw_for() { case $1 in ibims) echo 480x640 ;; kitti) echo 352x1216 ;; esac; }  # no associative arrays in bash 3.2

cml() {  # size recipe dataset units
  local s=$1 r=$2 ds=$3 u=$4 rs; rs=${2//:/-}; rs=${rs//+/_}
  local ref="$3-floor__torch-$1-cpu-fp32" var="$3-floor__coreml-$1-coreml-fp16-$4-$rs"
  step python -m shallowend.run_eval --group phase3-coreml --split floor --size $s --dataset $ds --backend coreml \
    --device coreml --precision fp16 --compute-units $u --recipe $r
  step python -m shallowend.compare "$ref" "$var" --group phase3-coreml --label "$s $r/$u: torch CPU FP32 vs Core ML $r ($u)"
  step python -m shallowend.compare "$ds-floor__coreml-$s-coreml-fp16-$u" "$var" --group phase3-coreml \
    --label "$s $r/$u-vs-fp16: Core ML FP16 vs Core ML $r ($u)"
}
mlx() {  # size recipe dataset
  local s=$1 r=$2 ds=$3 rs; rs=${2//:/-}; rs=${rs//+/_}
  local P; P=$(python -m shallowend.mlx_port base $s)
  local var="$3-floor__mlx-$1-gpu-$P-$rs"
  step python -m shallowend.run_eval --group phase3-mlx --split floor --size $s --dataset $ds --backend mlx \
    --device gpu --precision $P --recipe $r
  step python -m shallowend.compare "$ds-floor__torch-$s-cpu-fp32" "$var" --group phase3-mlx --label "$s $r: torch CPU FP32 vs MLX $P+$r"
  step python -m shallowend.compare "$ds-floor__mlx-$s-gpu-$P" "$var" --group phase3-mlx --label "$s $r-vs-$P: MLX $P vs MLX $P+$r"
}

for SIZE in S B L H; do
  if [ $SIZE = H ]; then RECIPES="$CML_H"; else RECIPES="$CML_MAIN $CML_SENS"; fi
  [ $SIZE = S ] || [ $SIZE = B ] && RECIPES="$RECIPES w8a8:all"
  for DS in ibims kitti; do
    for R in $RECIPES; do
      step python -m shallowend.coreml_quant $SIZE $(hw_for $DS) $R
      cml $SIZE $R $DS gpu
    done
    for R in lin8:all pal6g16:all pal4g16:all lin4b32:all; do cml $SIZE $R $DS ane; done
    for R in $MLX_MAIN $MLX_SENS; do mlx $SIZE $R $DS; done
  done
done

for SIZE in S B L H; do
  if [ $SIZE = H ]; then RECIPES="$CML_H"; else RECIPES="$CML_MAIN $CML_SENS"; fi
  for R in $RECIPES; do
    for U in gpu ane; do step python -m shallowend.bench --backend coreml --size $SIZE --hw 480x640 --compute-units $U \
      --recipe $R --group phase3-bench; done
  done
  P=$(python -m shallowend.mlx_port base $SIZE)
  for R in $MLX_MAIN; do step python -m shallowend.bench --backend mlx --size $SIZE --hw 480x640 --device gpu \
    --precision $P --recipe $R --group phase3-bench; done
done
echo "queue_phase3 finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED
