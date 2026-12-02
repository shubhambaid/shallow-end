#!/usr/bin/env bash
# Before replacing the released H+ MLX checkpoint: time the released variant (fp16) and its replacement (fp16l32) back to
# back in one session, then check every frame of the 12 Sintel scenes on the replacement.
set -uo pipefail
export PATH=/opt/homebrew/bin:$PATH
FAILED=0
step() { "$@" || { echo "STEP FAILED: $*"; FAILED=1; }; }
COMPLETED=0; trap '[ $COMPLETED = 1 ] || exit 3' EXIT
for P in fp16 fp16l32; do
  step python -m shallowend.bench --backend mlx --size H --hw 480x640 --device gpu --precision $P --recipe w8g64:enc --group phase5-h-final-bench
done
echo BENCH_DONE
step env PYTHONPATH=. python scripts/check_h_every_frame.py
echo "queue_h_final finished, failed steps: $FAILED"
COMPLETED=1
exit $FAILED
