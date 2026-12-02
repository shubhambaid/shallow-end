"""Every frame of the 12 Sintel scenes H+ ran in Phase 4, on the repaired H+ 8-bit checkpoint loaded with stock mlx_vlm.load:
frames with any non-finite pixel, as single images and in both video modes. Run from the repo root on the Mac."""
import os, json, numpy as np, mlx.core as mx
import shallowend.mlx_port  # float32 prefix pooling, as in mlx-vlm PR 2864 (video only)
from mlx_vlm import load
from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor
from shallowend.datasets import sintel_scenes
from shallowend.provenance import RESULTS, stamp
from shallowend.video import load_source
name = "candidate-h-mlx-w8g64-fp16l32"
p = DepthPro2Predictor(load(os.path.expanduser("~/shallowend/release/" + name))[0], focal_checkpoint=None)
bad = lambda o: not np.isfinite(np.asarray(o["inverse_depth"].astype(mx.float32))).all()
out = {}
for sc in sintel_scenes()[::2]:
    s = load_source("sintel/" + sc); fr, f = s["frames"], s["f_gt"]; r = {"frames": len(fr)}
    r["single"] = sum(bad(p.infer(x, f_px=f)) for x in fr)
    for k, w, m in (("rolling4", 4, "unbuffered"), ("buffered16", 16, "buffered")):
        r[k] = sum(bad(o) for o in p.infer_video(iter(fr), window=w, overlap=4 if m == "buffered" else 0, f_px=f, mode=m))
    out[sc] = r; print("T", sc, r, flush=True)
(RESULTS / "release" / (name + "-sintel-every-frame.json")).write_text(json.dumps({**stamp(), "experiment": "release-check-every-frame", "release": name,
    "note": "frames with any non-finite pixel; video with the prefix averaged in float32", "n_scenes": len(out),
    "totals": {k: sum(r[k] for r in out.values()) for k in ("frames", "single", "rolling4", "buffered16")}, "scenes": out}, indent=1) + "\n")
