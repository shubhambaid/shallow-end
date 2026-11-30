"""Does our export (Apple's exporter at the public commit) reproduce Apple's released Core ML package?

Apple's `depthpro2-<s>_w4.mlpackage` function `res_854x480` vs our `-w 4` export at 480x854: the same N frames of
the fixed-camera clip, each model with a fresh state, on CPU_AND_GPU. Reports per-frame max |diff| and AbsRel of
inverse depth, and whether outputs are bitwise equal. Also compares the packages' metadata (fp16 divisors).

    python -m shallowend.apple_package_check S [--frames 8]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .coreml_export import export, package_path
from .models import ROOT, SIZES
from .provenance import RESULTS, stamp, write_result

REPO = Path(__file__).resolve().parents[1]
CFG = json.loads((REPO / "configs/models.json").read_text())


def apple_package(size: str) -> Path:
    from huggingface_hub import snapshot_download

    spec = CFG["hf"]["coreml"]
    local = Path(snapshot_download(spec["repo"], revision=spec["revision"])) / f"{SIZES[size]}_w4.mlpackage"
    # The HF cache stores files as symlinks, which Core ML's compiler rejects ("weight.bin doesn't exist"), so load
    # a real copy.
    dest = ROOT / "models/coreml/apple" / spec["revision"][:12] / local.name
    if not dest.exists():
        import shutil

        tmp = dest.with_name(dest.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(local, tmp, symlinks=False)
        tmp.rename(dest)
    return dest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--clip", default="fixed_crosswalk")
    a = p.parse_args()
    out = RESULTS / "phase0-apple-package" / f"{SIZES[a.size]}_854x480_w4.json"
    if out.exists():
        print("skip", out.name)
        return
    import coremltools as ct

    ours_path = export(a.size, 480, 854, 4)
    theirs_path = apple_package(a.size)
    units = ct.ComputeUnit.CPU_AND_GPU
    ours = ct.models.MLModel(str(ours_path), compute_units=units)
    theirs = ct.models.MLModel(str(theirs_path), compute_units=units, function_name="res_854x480")
    meta_ours = dict(ct.models.MLModel(str(ours_path), skip_model_load=True).user_defined_metadata)
    meta_theirs = dict(ct.models.MLModel(str(theirs_path), skip_model_load=True).user_defined_metadata)
    frames_dir = ROOT / "data/clips" / a.clip / "frames"
    files = sorted(frames_dir.glob("*.png"))[: a.frames]
    s_ours, s_theirs = ours.make_state(), theirs.make_state()
    rows = []
    for f in files:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        x = (rgb.astype(np.float32) / 255.0).astype(np.float16).transpose(2, 0, 1)[None]
        y1 = np.asarray(ours.predict({"frame": x}, state=s_ours)["inverse_depth"], np.float32)[0]
        y2 = np.asarray(theirs.predict({"frame": x}, state=s_theirs)["inverse_depth"], np.float32)[0]
        m = y2 > 1e-6
        rows.append({"frame": f.name, "bitwise_equal": bool(np.array_equal(y1, y2)),
                     "max_abs_diff": float(np.abs(y1 - y2).max()),
                     "absrel_inv": float(np.abs(y1[m] - y2[m]).sum() / y2[m].sum())})
        print(rows[-1], flush=True)
    keys = sorted(k for k in set(meta_ours) | set(meta_theirs) if k.startswith("depthpro2.fp16") or k.endswith("854x480"))
    write_result(out, {
        **stamp(experiment="apple-package-check", size=a.size),
        "ours": ours_path.name, "theirs": f"apple/DepthPro2-coreml@{CFG['hf']['coreml']['revision'][:12]}/"
                                          f"{theirs_path.name}:res_854x480",
        "compute_units": "CPU_AND_GPU", "clip": a.clip, "frames": rows,
        "all_bitwise_equal": all(r["bitwise_equal"] for r in rows),
        "max_absrel_inv": max(r["absrel_inv"] for r in rows),
        "metadata": {"ours": {k: meta_ours.get(k) for k in keys if k in meta_ours},
                     "theirs": {k: meta_theirs.get(k) for k in keys if k in meta_theirs}},
    })


if __name__ == "__main__":
    main()
