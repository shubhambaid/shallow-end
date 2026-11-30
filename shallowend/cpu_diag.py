"""Diagnostic: why does Core ML FP16 on CPU_ONLY drift from the reference while CPU_AND_GPU does not?

Builds the same single-image step as Apple's exporter (CausalStep, window 1) with compute precision FLOAT32 instead
of FLOAT16 (no other change), then runs FP16 and FP32 packages on CPU_ONLY and CPU_AND_GPU on floor items and
compares each with the stored torch CPU FP32 reference predictions of Phase 0.

    python -m shallowend.cpu_diag S --dataset ibims --items 10
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from . import datasets, metrics
from .coreml_export import COREML_DIR, package_path
from .models import OFFICIAL_REPO, ROOT, SIZES
from .provenance import RESULTS, stamp, write_result


def fp32_package(size: str, h: int, w: int):
    import coremltools as ct
    import torch

    dest = COREML_DIR / size / f"{SIZES[size]}_{h}x{w}_w1_fp32compute.mlpackage"
    if dest.exists():
        return dest
    sys.path.insert(0, str(OFFICIAL_REPO))
    from demo.export.__main__ import exported_program, load_model, panning_frames  # Apple's code, unmodified
    from demo.export.stream import CausalStep

    step = CausalStep(load_model(SIZES[size]), 1, h, w)
    frame = panning_frames(1, h, w)[:1]
    pkg = ct.convert(exported_program(step, frame),
                     inputs=[ct.TensorType(name="frame", shape=frame.shape, dtype=np.float32)],
                     outputs=[ct.TensorType(name="inverse_depth", dtype=np.float32)],
                     minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT32)
    tmp = dest.with_name(".tmp-" + dest.name)  # Core ML only saves to a path ending in .mlpackage
    pkg.save(str(tmp))
    tmp.rename(dest)
    del torch
    return dest


def main() -> None:
    import coremltools as ct

    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("--dataset", default="ibims")
    p.add_argument("--items", type=int, default=10)
    a = p.parse_args()
    out = RESULTS / "phase1-diagnostics" / f"cpu_only_{a.size}_{a.dataset}.json"
    if out.exists():
        print("skip", out.name)
        return
    items = list(datasets.iterate(a.dataset, "floor", a.items))
    h, w = items[0].rgb.shape[:2]
    pk16, pk32 = package_path(a.size, h, w, 1), fp32_package(a.size, h, w)
    ref_dir = ROOT / "work/preds" / f"{a.dataset}-floor__torch-{a.size}-cpu-fp32"
    rows = {}
    for label, path, dtype in [("fp16_pkg", pk16, np.float16), ("fp32_pkg", pk32, np.float32)]:
        for units in ("CPU_ONLY", "CPU_AND_GPU"):
            m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
            fids = []
            for it in items:
                x = (it.rgb.astype(np.float32) / 255.0).astype(dtype).transpose(2, 0, 1)[None]
                inv = np.asarray(m.predict({"frame": x})["inverse_depth"], np.float32)[0]
                ref = np.load(ref_dir / f"{it.id}.npz")["inverse_depth"]
                fids.append(metrics.fidelity(inv, ref))
            rows[f"{label}/{units}"] = {k: float(np.mean([f[k] for f in fids])) for k in
                                        ("absrel_inv", "rel_inv_p95", "delta_1.01", "edge_f1_vs_ref")}
            print(label, units, rows[f"{label}/{units}"], flush=True)
    write_result(out, {**stamp(experiment="cpu-only-diagnostic", size=a.size, dataset=a.dataset, n_items=len(items)),
                       "reference": "torch CPU FP32 (Phase 0 floor predictions)",
                       "fp32_package": pk32.name, "fp32_package_note": "Apple's CausalStep and exporter helpers, "
                       "compute_precision FLOAT32 instead of FLOAT16, float32 input and output; nothing else changed",
                       "results": rows})


if __name__ == "__main__":
    main()
