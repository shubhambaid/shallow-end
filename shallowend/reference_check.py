"""Phase 0 reference checks.

1. weights: Apple CDN .pt (what depth_pro_2.PRESETS loads) == HF safetensors, tensor by tensor, every size + focal.
2. example: official model, CPU FP32, on the repo's assets/example.jpg; focal, depth range; run twice to test
   bitwise determinism; compare with the official CLI's --save-npz output (same call path).

    python -m shallowend.reference_check weights
    python -m shallowend.reference_check example S [B L H]
Writes results/phase0-reference/*.json; depth maps go to $SHALLOWEND_ROOT/work/reference (not committed).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from depth_pro_2 import load_rgb
from depth_pro_2.model import load_checkpoint
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .models import OFFICIAL_REPO, ROOT, SIZES, load_torch
from .provenance import RESULTS, stamp, write_result

REPO = Path(__file__).resolve().parents[1]
OUT = RESULTS / "phase0-reference"
WORK = ROOT / "work/reference"
CFG = json.loads((REPO / "configs/models.json").read_text())


def check_weights() -> None:
    rows = {}
    for key in ["S", "B", "L", "H", "focal"]:
        cdn = load_checkpoint(CFG["cdn"][key])
        spec = CFG["hf"][key]
        hf = load_file(hf_hub_download(spec["repo"], "model.safetensors", revision=spec["revision"]))
        only_cdn, only_hf = sorted(set(cdn) - set(hf)), sorted(set(hf) - set(cdn))
        common = sorted(set(cdn) & set(hf))
        unequal = [k for k in common if cdn[k].dtype != hf[k].dtype or not torch.equal(cdn[k], hf[k])]
        dtypes = sorted({str(t.dtype) for t in hf.values()})
        rows[key] = {
            "tensors_cdn": len(cdn), "tensors_hf": len(hf), "only_in_cdn": only_cdn[:20],
            "only_in_hf": only_hf[:20], "n_unequal": len(unequal), "unequal": unequal[:20],
            "hf_dtypes": dtypes, "params": int(sum(t.numel() for t in hf.values())),
            "identical": not only_cdn and not only_hf and not unequal,
        }
        print(key, rows[key]["identical"], rows[key]["params"], dtypes, flush=True)
    write_result(OUT / "weights_cdn_vs_hf.json", {**stamp(experiment="phase0-weights"), "results": rows})


def stats(depth: np.ndarray) -> dict:
    finite = depth[np.isfinite(depth)]
    return {
        "shape": list(depth.shape), "finite_fraction": float(finite.size / depth.size),
        "min": float(finite.min()), "p05": float(np.percentile(finite, 5)),
        "median": float(np.median(finite)), "p95": float(np.percentile(finite, 95)), "max": float(finite.max()),
    }


def check_example(sizes: list[str]) -> None:
    image_path = OFFICIAL_REPO / "assets/example.jpg"
    image, f_exif = load_rgb(image_path)
    WORK.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        out_file = OUT / f"example_{size}_cpu_fp32.json"
        if out_file.exists():
            print("skip", out_file.name)
            continue
        torch.manual_seed(0)
        model, transform = load_torch(size, "cpu", "fp32")
        runs, times = [], []
        for _ in range(2):
            t0 = time.perf_counter()
            with torch.no_grad():
                pred = model.infer(transform(image), f_px=f_exif)
            times.append(time.perf_counter() - t0)
            runs.append({k: (v.cpu().numpy() if v is not None else None) for k, v in pred.items()})
        a, b = runs
        bitwise = bool(np.array_equal(a["inverse_depth"], b["inverse_depth"]))
        np.savez_compressed(WORK / f"example_{size}_cpu_fp32.npz", inverse_depth=a["inverse_depth"],
                            depth=a["depth"], focallength_px=a["focallength_px"])

        # The official CLI on the same image at fp32. It has no device option and picks MPS on a Mac, so this
        # compares CLI-on-MPS with our API-on-CPU: an end-to-end smoke test of the published entry point,
        # and a first look at the CPU-vs-MPS floor (measured properly in shallowend.floor).
        with tempfile.TemporaryDirectory() as tmp:
            cmd = ["depth-pro-2", "predict", "-i", str(image_path), "-o", tmp, "-m", SIZES[size],
                   "--precision", "fp32", "--save-npz"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            cli = {"device": "mps (CLI default)", "returncode": proc.returncode,
                   "stdout": proc.stdout.strip()[-800:], "stderr": proc.stderr.strip()[-400:]}
            npz = next(Path(tmp).glob("*-depth.npz"), None)
            if npz is not None:
                c = np.load(npz)
                cli["focallength_px"] = float(c["focallength_px"])
                diff = np.abs(c["depth"] - a["depth"])
                fin = np.isfinite(diff)
                cli["max_abs_depth_diff_vs_api_cpu"] = float(diff[fin].max())
                cli["rel_depth_diff_median_vs_api_cpu"] = float(np.median(diff[fin] / a["depth"][fin]))

        result = {
            **stamp(experiment="phase0-example", model=SIZES[size], backend="torch", device="cpu",
                    precision="fp32 (no autocast)", input=str(image_path.relative_to(OFFICIAL_REPO)),
                    input_resolution=list(image.shape[:2])),
            "exif_focal_px": f_exif,
            "focallength_px": float(a["focallength_px"]) if a["focallength_px"] is not None else None,
            "depth_stats_m": stats(a["depth"]),
            "bitwise_identical_repeat": bitwise,
            "max_abs_inverse_depth_diff_repeat": float(np.abs(a["inverse_depth"] - b["inverse_depth"]).max()),
            "seconds_per_run": times,
            "cli": cli,
        }
        write_result(out_file, result)
        print(size, "f_px", result["focallength_px"], "depth", result["depth_stats_m"], "bitwise", bitwise,
              "secs", [round(t, 1) for t in times], "cli", cli.get("rel_depth_diff_median_vs_api_cpu"), flush=True)
        del model


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "weights":
        check_weights()
    elif what == "example":
        check_example(sys.argv[2:] or ["S"])
