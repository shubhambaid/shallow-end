"""Single-image check of a released MLX checkpoint on the Sintel scenes: fraction of non-finite inverse depth.

    python -m shallowend.release_check RELEASE_DIR SIZE

Loads the released folder with stock mlx_vlm.load, runs every fifth frame of each Sintel scene used for that size
in Phase 4 as a single image (ground-truth focal), as released and with the decoder cast to float32, and writes
results/release/<name>-sintel-single.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import mlx_port  # noqa: F401  (float32 prefix pooling; irrelevant for single images, kept for parity)
from .datasets import sintel_scenes
from .provenance import RESULTS, stamp
from .video import load_source


def main() -> None:
    folder, size = Path(sys.argv[1]), sys.argv[2]
    from mlx_vlm import load
    from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor

    scenes = sintel_scenes() if size in ("S", "B") else sintel_scenes()[::2]  # as in scripts/queue_phase4.sh
    out = {"scenes": {}}
    for label, fp32_decoder in (("as_released", False), ("decoder_fp32", True)):
        model = load(str(folder))[0]
        if fp32_decoder:
            model.decoder.set_dtype(mx.float32)
        pred = DepthPro2Predictor(model, focal_checkpoint=None)
        for scene in scenes:
            src = load_source(f"sintel/{scene}")
            idx = list(range(0, len(src["frames"]), 5))
            bad = [float((~np.isfinite(np.asarray(pred.infer(src["frames"][i], f_px=src["f_gt"])["inverse_depth"]
                                                   .astype(mx.float32)))).mean()) for i in idx]
            out["scenes"].setdefault(scene, {"frames": idx})[label] = bad
            print(label, scene, f"frames with non-finite pixels: {sum(b > 0 for b in bad)}/{len(bad)}, max {max(bad):.3f}", flush=True)
        del model, pred
    summary = {label: {"scenes_affected": sum(any(v[label]) for v in out["scenes"].values()),
                       "frames_affected": sum(sum(b > 0 for b in v[label]) for v in out["scenes"].values()),
                       "frames": sum(len(v["frames"]) for v in out["scenes"].values()),
                       "max_fraction": max(max(v[label]) for v in out["scenes"].values())}
               for label in ("as_released", "decoder_fp32")}
    rep = {**stamp(), "experiment": "release-check", "release": folder.name, "size": size,
           "n_scenes": len(scenes), "summary": summary, **out}
    dst = RESULTS / "release" / f"{folder.name}-sintel-single.json"
    dst.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
