#!/usr/bin/env bash
# Phase 1 queue (supervised, resumable): baselines for all sizes at reference precision.
#   0. wait for the Phase 0 queue to finish (one compute job at a time) and for Sintel (up to 3 h, else skip it)
#   1. our export vs Apple's released package at 854x480 w4, all sizes
#   2. Core ML single-image exports at every dataset size
#   3. GT accuracy on the full eval splits: torch MPS FP32 (reference; floor pair a shows MPS FP32 = CPU FP32 to
#      ~1e-6), torch MPS bf16 (Apple's default), Core ML FP16 on GPU and ANE; Core ML CPU_ONLY for S and B only
#   4. Core ML compute plans (where each op runs)
#   5. latency and peak memory, last, on a quiet machine
set -uo pipefail
ROOT=${SHALLOWEND_ROOT:-$HOME/shallowend}
export PATH=/opt/homebrew/bin:$PATH
until [ -f "$ROOT/jobs/q_phase0/done" ]; do sleep 60; done
for i in $(seq 1 180); do
  [ -f "$ROOT/data/sintel_depth/.extracted" ] && [ -f "$ROOT/data/sintel_complete/.extracted" ] && break
  sleep 60
done
python -m shallowend.datasets
DATASETS="ibims kitti"
[ -f "$SHALLOWEND_SHARED/configs/splits/sintel_eval.txt" ] && DATASETS="ibims kitti sintel"
echo "datasets: $DATASETS"

for SIZE in S B L H; do python -m shallowend.apple_package_check $SIZE || echo "APPLE CHECK FAILED $SIZE"; done

HWS="480x640 352x1216 436x1024 480x854"
for SIZE in S B L H; do
  for HW in $HWS; do python -m shallowend.coreml_export $SIZE $HW --window 1 || echo "EXPORT FAILED $SIZE $HW"; done
done

ev() { python -m shallowend.run_eval --group phase1-eval --split eval "$@" || echo "EVAL FAILED $*"; }
for SIZE in S B L H; do
  for DS in $DATASETS; do
    ev --size $SIZE --dataset $DS --backend torch --device mps --precision fp32
    ev --size $SIZE --dataset $DS --backend torch --device mps --precision bf16
    ev --size $SIZE --dataset $DS --backend coreml --device coreml --precision fp16 --compute-units gpu
    ev --size $SIZE --dataset $DS --backend coreml --device coreml --precision fp16 --compute-units ane
    if [ $SIZE = S ] || [ $SIZE = B ]; then
      ev --size $SIZE --dataset $DS --backend coreml --device coreml --precision fp16 --compute-units cpu
    fi
  done
done

for SIZE in S B L H; do
  for HW in $HWS; do
    PKG="$ROOT/models/coreml/$SIZE/depthpro2-$(echo $SIZE | tr SBLH sblh)_${HW}_w1.mlpackage"
    [ -d "$PKG" ] || continue
    for U in ane all; do python -m shallowend.compute_plan "$PKG" --units $U || echo "PLAN FAILED $PKG $U"; done
  done
done

b() { python -m shallowend.bench "$@" || echo "BENCH FAILED $*"; }
for SIZE in S B L H; do
  for HW in $HWS; do
    b --backend torch --size $SIZE --hw $HW --device mps --precision fp32
    b --backend torch --size $SIZE --hw $HW --device mps --precision bf16
    for U in gpu ane all; do b --backend coreml --size $SIZE --hw $HW --compute-units $U; done
    if [ $SIZE = S ] || [ $SIZE = B ]; then
      b --backend torch --size $SIZE --hw $HW --device cpu --precision fp32 --runs 15
      b --backend coreml --size $SIZE --hw $HW --compute-units cpu --runs 15
    fi
  done
done
echo "queue_phase1 done"
