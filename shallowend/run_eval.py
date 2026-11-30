"""Evaluate one model variant on one dataset split. Resumable: an existing result file means the run is skipped.

    python -m shallowend.run_eval --backend torch --size S --device cpu --precision fp32 --dataset kitti --split floor
    python -m shallowend.run_eval ... --tag repeat2          # a repeat of the same config (floor pair c)

Per item it stores the network's focal-normalized inverse depth (float32) and the FOV estimate under
$SHALLOWEND_ROOT/work/preds/<run_id>/ (not committed), and writes results/<group>/<run_id>.json with provenance,
per-item GT metrics (GT focal and predicted focal), aligned metrics, focal error and timing.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np

from . import datasets, metrics
from .models import ROOT
from .provenance import RESULTS, stamp, write_result
from .stats import bootstrap_mean

REPO = Path(__file__).resolve().parents[1]
PREDS = ROOT / "work/preds"


def safe_recipe(recipe: str) -> str:
    """Recipes appear in result file names, which must be portable: ':' -> '-', '+' -> '_'."""
    return recipe.replace(":", "-").replace("+", "_")


def run_id(a: argparse.Namespace) -> str:
    parts = [a.backend, a.size, a.device, a.precision]  # coreml: device "coreml", precision "fp16"
    if a.compute_units:
        parts.append(a.compute_units)
    if a.recipe:
        parts.append(safe_recipe(a.recipe))
    if a.tag:
        parts.append(a.tag)
    return f"{a.dataset}-{a.split}__" + "-".join(parts)


class TorchPredictor:
    def __init__(self, size: str, device: str, precision: str):
        import torch

        from .models import load_torch, sync

        self.torch, self.sync, self.device = torch, sync, device
        self.model, self.transform = load_torch(size, device, precision)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        with self.torch.no_grad():
            pred = self.model.infer(self.transform(rgb), f_px=None)  # FOV runs at the same precision
        self.sync(self.device)
        return pred["inverse_depth"].float().cpu().numpy(), float(pred["focallength_px"])


class CoreMLPredictor:
    """A single-image (-w 1) package at the item's exact size. Input: float16 (1, 3, H, W) RGB in [0, 1]
    (normalization is inside the package), as Apple's Swift demo feeds it. The focal comes from the PyTorch FOV
    estimator in FP32 on CPU, so Core ML depth comparisons isolate the depth network; the Core ML FOV package
    (896x512 only) is evaluated separately."""

    UNITS = {"cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU", "ane": "CPU_AND_NE", "all": "ALL"}

    def __init__(self, size: str, compute_units: str, package: str | None, recipe: str | None = None):
        import coremltools as ct
        import torch
        from depth_pro_2.model import PRESETS, load_checkpoint, to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator

        self.ct, self.torch, self.size, self.package, self.recipe = ct, torch, size, package, recipe
        self.units = getattr(ct.ComputeUnit, self.UNITS[compute_units])
        self.models: dict[tuple[int, int], object] = {}
        self.fov = FOVEstimator()
        self.fov.load_state_dict(load_checkpoint(PRESETS["depthpro2-s"].fov_checkpoint_uri))
        self.fov.eval()
        self.normalize = lambda rgb: to_normalized_tensor(rgb, torch.device("cpu"))
        self.load_seconds: dict[str, float] = {}

    def _model(self, h: int, w: int):
        if (h, w) not in self.models:
            from .coreml_export import package_path
            from .coreml_quant import quantized_path

            if self.package:
                path = Path(self.package)
            elif self.recipe:
                path = quantized_path(self.size, h, w, self.recipe)
            else:
                path = package_path(self.size, h, w, 1)
            t0 = time.perf_counter()
            self.models[(h, w)] = self.ct.models.MLModel(str(path), compute_units=self.units)
            self.load_seconds[f"{h}x{w}"] = time.perf_counter() - t0
        return self.models[(h, w)]

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = rgb.shape[:2]
        frame = (rgb.astype(np.float32) / 255.0).astype(np.float16).transpose(2, 0, 1)[None]
        out = self._model(h, w).predict({"frame": frame})
        inv = np.asarray(out["inverse_depth"], dtype=np.float32)[0]
        with self.torch.no_grad():
            f = float(self.fov.focal_length_px(self.normalize(rgb)[None]))
        return inv, f


def make_predictor(a: argparse.Namespace):
    if a.backend == "torch":
        return TorchPredictor(a.size, a.device, a.precision)
    if a.backend == "coreml":
        return CoreMLPredictor(a.size, a.compute_units, a.package, a.recipe)
    if a.backend == "mlx":
        from .mlx_port import MLXPredictor

        return MLXPredictor(a.size, a.precision, a.recipe)
    raise NotImplementedError(a.backend)


def evaluate(a: argparse.Namespace) -> Path | None:
    rid = run_id(a)
    out = RESULTS / a.group / f"{rid}.json"
    if out.exists() and not a.force:
        print("skip", out.relative_to(RESULTS.parent))
        return None
    pred_dir = PREDS / rid
    pred_dir.mkdir(parents=True, exist_ok=True)
    predictor = make_predictor(a)
    items, seconds = [], []
    status, non_finite = "ok", None
    for item in datasets.iterate(a.dataset, a.split, a.limit):
        t0 = time.perf_counter()
        inv, f_fov = predictor(item.rgb)
        dt = time.perf_counter() - t0
        seconds.append(dt)
        if not np.isfinite(inv).all():
            # e.g. MLX L at plain FP16: activations pass 65504 in the first encoder block. This is a result (the
            # configuration does not work), recorded as such; metrics on NaN would be meaningless.
            status = "non_finite_output"
            non_finite = {"item": item.id, "fraction": float((~np.isfinite(inv)).mean()), "after_items": len(items)}
            print(f"NON-FINITE OUTPUT on {item.id}: {non_finite['fraction']:.3f} of pixels; stopping, recording", flush=True)
            break
        pred_file = pred_dir / f"{item.id}.npz"  # Sintel ids are "<scene>/<frame>": one folder per scene
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_file, inverse_depth=inv.astype(np.float32), f_fov=f_fov)
        row = {"id": item.id, "seconds": dt, "f_gt": item.f_px, "f_fov": f_fov}
        if item.depth is not None:
            row["focal_rel_err"] = metrics.focal_error(f_fov, item.f_px)
            cap = item.max_depth
            row["gt_focal"] = metrics.gt_metrics(metrics.depth_from_inverse(inv, item.f_px), item.depth, item.valid, cap)
            row["pred_focal"] = metrics.gt_metrics(metrics.depth_from_inverse(inv, f_fov), item.depth, item.valid, cap)
            row["aligned"] = metrics.aligned_metrics(inv, item.depth, item.valid, cap)
        items.append(row)
        print(f"{len(items):4d} {item.id} {dt:6.2f}s f_fov={f_fov:8.2f} f_gt={item.f_px}"
              + (f" d1={row['gt_focal']['delta1']:.4f}" if "gt_focal" in row else ""), flush=True)
    summary = {}
    if status != "ok":
        items = []
    if items and "gt_focal" in items[0]:
        for cond in ("gt_focal", "pred_focal"):
            for k in ("abs_rel", "rmse", "delta1"):
                summary[f"{cond}.{k}"] = bootstrap_mean(np.array([r[cond][k] for r in items]))
        summary["aligned.affine_delta1"] = bootstrap_mean(np.array([r["aligned"]["affine_delta1"] for r in items]))
        summary["focal_rel_err"] = bootstrap_mean(np.array([r["focal_rel_err"] for r in items]))
    payload = {
        **stamp(experiment=a.group, run_id=rid),
        "config": {"backend": a.backend, "size": a.size, "device": a.device, "precision": a.precision,
                   "compute_units": a.compute_units, "recipe": a.recipe, "tag": a.tag,
                   "dataset": a.dataset, "split": a.split, "n_items": len(items),
                   "input_resolution": list(items and np.load(pred_dir / f"{items[0]['id']}.npz")["inverse_depth"].shape)},
        "dataset_manifest": "results/env/datasets_manifest.json",
        "model_manifest": "results/env/models_manifest.json",
        "status": status,
        "non_finite": non_finite,
        "timing_note": "wall time per item including the FOV estimator and host transfers; not a latency benchmark",
        "summary": summary,
        "items": items,
    }
    write_result(out, payload)
    print("wrote", out.relative_to(RESULTS.parent), {k: round(v["mean"], 4) for k, v in summary.items()})
    del predictor
    gc.collect()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="torch", choices=["torch", "coreml", "mlx"])
    p.add_argument("--size", required=True, choices=["S", "B", "L", "H"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--compute-units", default=None)
    p.add_argument("--recipe", default=None)
    p.add_argument("--package", default=None, help="explicit .mlpackage (Core ML)")
    p.add_argument("--tag", default=None)
    p.add_argument("--dataset", default="kitti")
    p.add_argument("--split", default="floor")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--group", default="phase0-floor")
    p.add_argument("--force", action="store_true")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
