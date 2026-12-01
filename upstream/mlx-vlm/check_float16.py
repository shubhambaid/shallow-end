"""End-to-end check of the mlx-vlm float16 patch on Apple's weights (run with the patched mlx-vlm first on PYTHONPATH).

    PYTHONPATH=path/to/patched/mlx-vlm python check_float16.py L [N]

For the first N iBims-1 floor images: inverse depth of plain float16 (set_dtype) and of model.to_float16(), each
against float32, as mean relative difference; reports non-finite outputs.
"""

import sys

import mlx.core as mx
import numpy as np

sys.path.insert(1, ".")
from shallowend import datasets  # noqa: E402
from shallowend.mlx_port import _load, normalize  # noqa: E402  (builds the mlx-vlm Model from the pinned weights)

size, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
import mlx_vlm  # noqa: E402

print("mlx_vlm from", mlx_vlm.__file__)
items = list(datasets.iterate("ibims", "floor", n))
ref_model = _load(size, "fp32")
plain = _load(size, "fp32")
plain.encoder.set_dtype(mx.float16)
plain.decoder.set_dtype(mx.float16)
safe = _load(size, "fp32").to_float16()
print("residual divisor", safe._residual_divisor)
rel = lambda a, b: float(np.mean(np.abs(a - b) / np.maximum(np.abs(b), 1e-6)))
for it in items:
    x = normalize(it.rgb)[None]
    outs = [np.asarray(m(x)[0].astype(mx.float32)) for m in (ref_model, plain, safe)]
    fin = lambda o: "NaN/inf" if not np.isfinite(o).all() else f"{rel(o, outs[0]):.5f}"
    print(f"{it.id:<16} plain float16 {fin(outs[1]):>10}   to_float16 {fin(outs[2]):>10}")
