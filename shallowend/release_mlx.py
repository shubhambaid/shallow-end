"""Build an MLX release checkpoint of a quantized variant, exactly as evaluated, and prove it reloads unchanged.

    python -m shallowend.release_mlx H fp16 w8g64:enc OUT_DIR

Writes OUT_DIR/{model.safetensors, config.json, LICENSE} in the layout of the converted mlx-vlm checkpoints
(Apple's config plus ``model_type`` and ``fov``, the focal estimator bundled, ``quantization`` for mlx-vlm's loader,
which quantizes exactly the layers whose scales are in the file). Then it reloads the folder with stock
``mlx_vlm.load`` and checks that every parameter and the inverse depth of a few iBims-1 floor images are bitwise
identical to the in-memory model the study evaluated (MLXPredictor). Writes results/release/<name>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten

from .mlx_port import CFG, MLXPredictor
from .models import ROOT
from .provenance import RESULTS, stamp

LICENSE_MODEL = ROOT / "ml-depth-pro-2" / "LICENSE_MODEL"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("precision")
    p.add_argument("recipe")
    p.add_argument("out")
    p.add_argument("--check-images", type=int, default=3)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = MLXPredictor(a.size, a.precision, a.recipe).model
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights, metadata={"format": "mlx"})

    spec = CFG["hf"][a.size]
    config = json.loads(Path(hf_hub_download(spec["repo"], "config.json", revision=spec["revision"])).read_text())
    m = __import__("re").match(r"w(\d+)g(\d+)", a.recipe)
    config.update({"model_type": "depth_pro_2", "fov": True,
                   "quantization": {"group_size": int(m[2]), "bits": int(m[1]), "mode": "affine"}})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(LICENSE_MODEL, out / "LICENSE")

    # Reload with stock mlx-vlm and compare.
    from mlx_vlm import load
    from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor

    from . import datasets

    reloaded, _ = load(str(out))
    w2 = dict(tree_flatten(reloaded.parameters()))
    mismatched = sorted(k for k in set(weights) | set(w2)
                        if k not in weights or k not in w2 or weights[k].dtype != w2[k].dtype
                        or weights[k].shape != w2[k].shape or not bool(mx.array_equal(weights[k], w2[k])))
    ids = datasets.split_ids("ibims", "floor")[: a.check_images]
    outputs_equal = []
    for item_id in ids:
        it = datasets.ibims_item(item_id)
        x = DepthPro2Predictor(model, focal_checkpoint=None).infer(it.rgb, f_px=it.f_px)["inverse_depth"]
        y = DepthPro2Predictor(reloaded, focal_checkpoint=None).infer(it.rgb, f_px=it.f_px)["inverse_depth"]
        outputs_equal.append(bool(np.array_equal(np.asarray(x.astype(mx.float32)), np.asarray(y.astype(mx.float32)))))
    dtypes = {}
    for k, v in weights.items():
        dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + v.size
    report = {**stamp(), "experiment": "release-mlx", "size": a.size, "precision": a.precision, "recipe": a.recipe,
              "name": out.name, "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in sorted(out.iterdir())},
              "config": config, "parameter_elements_by_dtype": dtypes,
              "quantized_layers": sum(1 for k in weights if k.endswith(".scales")),
              "reload_parameters_mismatched": mismatched, "reload_outputs_bitwise_equal": outputs_equal,
              "check_items": ids}
    dst = RESULTS / "release" / f"{out.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, indent=1) + "\n")
    ok = not mismatched and all(outputs_equal)
    print(f"{out.name}: {len(weights)} tensors, {report['quantized_layers']} quantized layers, "
          f"reload mismatches {len(mismatched)}, outputs bitwise equal {outputs_equal} -> {'OK' if ok else 'FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
