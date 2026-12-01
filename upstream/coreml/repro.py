"""Minimal reproduction: a weight-compressed Core ML model gives different results on CPU, GPU and Neural Engine.

    python repro.py PATH/TO/depthpro2-b_480x640_w1.mlpackage lin8      # 8-bit linear: wrong on CPU_AND_NE
    python repro.py PATH/TO/depthpro2-b_480x640_w1.mlpackage pal4g16   # 4-bit LUT, groups of 16: much worse on CPU_AND_GPU
    python repro.py PATH/TO/depthpro2-b_480x640_w1.mlpackage metadata  # get_weights_metadata raises on this model
    python repro.py PATH/TO/depthpro2-b_480x640_w1.mlpackage pal4g16 conv_transpose  # only weights that feed this op type
    python repro.py PATH/TO/depthpro2-b_480x640_w1.mlpackage pal4g16 conv:3           # ... with this kernel size

Needs only coremltools and numpy. The input is a deterministic synthetic image, so no dataset is involved. The FP16
package is Apple's Depth Pro 2 B exported with Apple's own exporter (see README.md). For each compute unit the script
prints the mean relative difference of the output (inverse depth) of the uncompressed and the compressed package from
the uncompressed package on CPU_ONLY, and of the compressed from the uncompressed package on the same unit. The CPU
result is the arbiter: the compressed file's own error is what CPU_ONLY shows; anything far beyond it is the kernel.
"""

from __future__ import annotations

import shutil
import sys
import tempfile

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
from coremltools.converters.mil.frontend.milproto import load as milproto_load
from coremltools.models import utils as model_utils

UNITS = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE"]


def weight_names(model, op_type: str | None = None) -> list[str]:
    """Model weights (const ndarrays of >= 2048 elements named p_model_*), optionally only those whose consumers are
    all ops of ``op_type`` (``"conv:3"``: and the weight's kernel is 3x3). Walks the MIL program directly, because cto.get_weights_metadata raises on this model
    (see the 'metadata' mode)."""
    prog = model_utils._convert_model_spec_to_pymil_prog(model, model.get_spec().specificationVersion, milproto_load.load)
    names = []
    op_type, _, kernel = (op_type or "").partition(":")

    def walk(block):
        for op in block.operations:
            for b in op.blocks:
                walk(b)
            if op.op_type == "const" and isinstance(op.val.val, np.ndarray) and op.val.val.size >= 2048 \
                    and op.name.startswith("p_model_") \
                    and (not op_type or all(c.op_type == op_type for c in op.outputs[0].child_ops)) \
                    and (not kernel or (op.val.val.ndim == 4 and op.val.val.shape[-1] == int(kernel))):
                names.append(op.name)

    for f in prog.functions.values():
        walk(f)
    return names


def synthetic_image(h: int, w: int) -> np.ndarray:
    """A smooth deterministic RGB image in [0, 1]: gradients, a few discs and mild noise, (1, 3, H, W) float16."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = np.stack([0.2 + 0.6 * x, 0.3 + 0.5 * y, 0.5 + 0.3 * np.sin(6 * x + 3 * y)])
    for cy, cx, r in [(0.3, 0.3, 0.12), (0.6, 0.7, 0.2), (0.75, 0.25, 0.08)]:
        img = np.where(((y - cy) ** 2 + (x - cx) ** 2) < r * r, img * 0.4 + 0.5, img)
    img = img + 0.02 * rng.standard_normal(img.shape)
    return np.clip(img, 0, 1)[None].astype(np.float16)


def run(path: str, unit: str, inp: str, x: np.ndarray) -> np.ndarray:
    m = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, unit))
    out = m.predict({inp: x})
    return np.asarray(next(iter(v for k, v in out.items() if "depth" in k)), np.float32)


def main() -> None:
    src, mode = sys.argv[1], sys.argv[2]
    model = ct.models.MLModel(src, skip_model_load=True)
    if mode == "metadata":
        cto.get_weights_metadata(model, weight_threshold=2048)  # raises AttributeError: 'list' object has no attribute 'val'
        print("get_weights_metadata returned without error")
        return
    names = weight_names(model, sys.argv[3] if len(sys.argv) > 3 else None)
    if mode == "lin8":
        cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2048)
        compressed = cto.linear_quantize_weights(model, cto.OptimizationConfig(op_name_configs={n: cfg for n in names}))
    elif mode == "pal4g16":
        cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=2048)
        compressed = cto.palettize_weights(model, cto.OptimizationConfig(op_name_configs={n: cfg for n in names}))
    else:
        raise SystemExit(f"unknown mode {mode}")
    tmp = tempfile.mkdtemp()
    dst = f"{tmp}/compressed.mlpackage"
    compressed.save(dst)
    spec = model.get_spec()
    inp = spec.description.input[0].name
    shape = [d for d in spec.description.input[0].type.multiArrayType.shape]
    x = synthetic_image(shape[-2], shape[-1])
    print(f"{len(names)} weights compressed with {mode}{f' (only those feeding {sys.argv[3]})' if len(sys.argv) > 3 else ''}; input {inp} {shape}")
    ref = run(src, "CPU_ONLY", inp, x)
    rel = lambda a, b: float(np.mean(np.abs(a - b) / np.maximum(np.abs(b), 1e-6)))
    print("mean relative difference of the output (inverse depth)")
    print(f"{'compute units':<14} {'FP16 vs FP16 on CPU':>20} {'compressed vs FP16 on CPU':>26} {'compressed vs FP16 on same unit':>32}")
    for u in UNITS:
        a, b = run(src, u, inp, x), run(dst, u, inp, x)
        fin = "" if np.isfinite(b).all() else f"   non-finite: {float((~np.isfinite(b)).mean()):.3f} of outputs"
        print(f"{u:<14} {rel(a, ref):>20.4f} {rel(b, ref):>26.4f} {rel(b, a):>32.4f}{fin}")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
