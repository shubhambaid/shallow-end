"""Phase 4: temporal stability of one variant on one video source.

Sources
  sintel/<scene>   synthetic, GT depth, intrinsics, GT flow and occlusions (metrics only; license forbids publishing)
  clip/<key>       real public clips (configs/clips.json), first N frames at 854x480; RAFT flow cached per clip
Modes
  torch:  frame (independent), buffered (window/overlap), unbuffered (window)
  coreml: w1 (independent, single-image package), w4 (stateful streaming package, Apple's released format)
  mlx:    frame, buffered, unbuffered (mlx-vlm DepthPro2Predictor)
Metrics
  GT (Sintel): per-frame metric delta1/AbsRel with GT focal; jitter (paper Eq. F.1, frame-pair form along GT flow,
               unoccluded pixels, one inverse-depth affine fit per video).
  No GT: flow-warped log-depth change (RAFT flow, forward-backward occlusion check); static-region flicker on the
         fixed-camera clip; fidelity of every frame to the reference video (torch MPS FP32, buffered 16/4).
The focal length is fixed per video (GT for Sintel, the reference run's FOV median for clips) for every variant, so
variants differ only in the depth network.

    python -m shallowend.video --source clip/walk --backend coreml --size S --mode w4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import datasets, metrics
from .models import ROOT
from .provenance import RESULTS, stamp, write_result
from .run_eval import safe_recipe

WORK = ROOT / "work/video"
CLIP_FRAMES = 120
REF = dict(backend="torch", device="mps", precision="fp32", mode="buffered", window=16, overlap=4, recipe=None)


# ---------------------------------------------------------------- sources


def load_source(source: str, n_frames: int | None = None) -> dict:
    kind, key = source.split("/", 1)
    if kind == "sintel":
        ids = [i for i in datasets.sintel_ids() if i.startswith(key + "/")]
        items = [datasets.sintel_item(i) for i in ids]
        flows = [datasets.sintel_flow(i) for i in ids[:-1]]
        return {"frames": [it.rgb for it in items], "depth": [it.depth for it in items], "valid": [it.valid for it in items],
                "f_gt": items[0].f_px, "max_depth": items[0].max_depth,
                "flow": [f for f, _ in flows], "occ": [o for _, o in flows]}
    files = sorted((ROOT / "data/clips" / key / "frames").glob("*.png"))[: n_frames or CLIP_FRAMES]
    frames = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    flow, occ = raft_flow(key, frames)
    return {"frames": frames, "flow": flow, "occ": occ, "f_gt": None}


def raft_flow(key: str, frames: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Forward flow i -> i+1 with torchvision RAFT-large, and occlusion from a forward-backward check. Cached."""
    cache = ROOT / "data/clips" / key / f"raft_{len(frames)}.npz"
    if cache.exists():
        z = np.load(cache)
        return list(z["flow"]), list(z["occ"])
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights).to(dev).eval()
    tf = weights.transforms()

    def flow(a, b):
        h, w = a.shape[:2]
        pad = (0, -w % 8, 0, -h % 8)  # RAFT needs sides divisible by 8: replicate-pad, then crop the flow back

        def prep(x):
            t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float() / 255
            return torch.nn.functional.pad(t, pad, mode="replicate")

        ta, tb = tf(prep(a), prep(b))
        with torch.no_grad():
            return model(ta.to(dev), tb.to(dev))[-1][0].permute(1, 2, 0).float().cpu().numpy()[:h, :w]

    fwd, occ = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        f, bk = flow(a, b), flow(b, a)
        bu, inb = metrics.warp_backward(bk[..., 0], f)  # backward flow sampled where each pixel lands
        bv, _ = metrics.warp_backward(bk[..., 1], f)
        err = np.hypot(f[..., 0] + bu, f[..., 1] + bv)
        mag = np.hypot(f[..., 0], f[..., 1]) + np.hypot(bu, bv)
        occ.append(~inb | (err > 0.01 * mag + 0.5))  # Sundaram et al. 2010 style consistency check
        fwd.append(f.astype(np.float32))
    np.savez_compressed(cache, flow=np.stack(fwd), occ=np.stack(occ), weights=str(weights))
    return fwd, occ


# ---------------------------------------------------------------- runners


def run_variant(a, frames: list[np.ndarray], f_px: float) -> list[np.ndarray]:
    h, w = frames[0].shape[:2]
    if a.backend == "torch":
        import torch

        from .models import load_torch, sync

        model, transform = load_torch(a.size, a.device, a.precision)
        ft = [transform(f) for f in frames]
        with torch.no_grad():
            if a.mode == "frame":
                out = [model.infer(f, f_px=f_px)["inverse_depth"] for f in ft]
            else:
                out = [p["inverse_depth"] for p in model.infer_video(
                    iter(ft), window=a.window, overlap=a.overlap if a.mode == "buffered" else 0, f_px=f_px, mode=a.mode)]
            sync(a.device)
        return [o.float().cpu().numpy() for o in out]
    if a.backend == "coreml":
        import coremltools as ct

        from .coreml_export import export, package_path
        from .coreml_quant import compress, quantized_path

        win = {"w1": 1, "w4": 4}[a.mode]
        if a.recipe:
            path = quantized_path(a.size, h, w, a.recipe, window=win)
            if not path.exists():
                compress(a.size, h, w, a.recipe, window=win)
        else:
            path = package_path(a.size, h, w, win)
            if not path.exists():
                export(a.size, h, w, win)
        units = getattr(ct.ComputeUnit, {"gpu": "CPU_AND_GPU", "ane": "CPU_AND_NE", "cpu": "CPU_ONLY", "all": "ALL"}[a.device])
        model = ct.models.MLModel(str(path), compute_units=units)
        state = model.make_state() if win > 1 else None
        out = []
        for f in frames:
            x = (f.astype(np.float32) / 255.0).astype(np.float16).transpose(2, 0, 1)[None]
            y = model.predict({"frame": x}, state=state) if state is not None else model.predict({"frame": x})
            out.append(np.asarray(y["inverse_depth"], np.float32)[0])
        return out
    if a.backend == "mlx":
        import mlx.core as mx
        from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor

        from .mlx_port import MLXPredictor

        pred = DepthPro2Predictor(MLXPredictor(a.size, a.precision, a.recipe).model)
        if a.mode == "frame":
            out = [pred.infer(f, f_px=f_px)["inverse_depth"] for f in frames]
        else:
            out = [p["inverse_depth"] for p in pred.infer_video(
                iter(frames), window=a.window, overlap=a.overlap if a.mode == "buffered" else 0, f_px=f_px, mode=a.mode)]
        return [np.asarray(o.astype(mx.float32)) for o in out]
    raise NotImplementedError(a.backend)


def variant_id(a) -> str:
    parts = [a.backend, a.size, a.device, a.precision, a.mode]
    if a.mode in ("buffered", "unbuffered"):
        parts.append(f"w{a.window}" + (f"k{a.overlap}" if a.mode == "buffered" else ""))
    if a.recipe:
        parts.append(safe_recipe(a.recipe))
    return "-".join(parts)


# ---------------------------------------------------------------- metrics


def temporal_metrics(src: dict, invs: list[np.ndarray], f_px: float) -> dict:
    out = {}
    depths = [metrics.depth_from_inverse(i, f_px) for i in invs]
    if src.get("depth") is not None:
        per_frame = [metrics.gt_metrics(d, g, v, src["max_depth"]) for d, g, v in zip(depths, src["depth"], src["valid"])]
        out["delta1_mean"] = float(np.mean([m["delta1"] for m in per_frame]))
        out["abs_rel_mean"] = float(np.mean([m["abs_rel"] for m in per_frame]))
        # one affine fit in inverse depth per video (paper F.3), then log residuals
        xs = np.concatenate([i[v] for i, v in zip(invs, src["valid"])])
        ys = np.concatenate([1.0 / g[v] for g, v in zip(src["depth"], src["valid"])])
        sel = np.random.default_rng(0).choice(len(xs), size=min(len(xs), 2_000_000), replace=False)
        s, t = metrics.fit_affine_inverse(xs[sel], ys[sel])
        res = []
        for i, g, v in zip(invs, src["depth"], src["valid"]):
            al = np.maximum(s * i.astype(np.float64) + t, 1e-8)
            r = np.full(i.shape, np.nan)
            r[v] = -np.log(al[v]) - np.log(g[v])
            res.append(r)
        masks = [src["valid"][k] & ~src["occ"][k] for k in range(len(src["occ"]))]
        out["jitter"], out["jitter_pixels"] = metrics.jitter_pairs(res, src["flow"], masks)
        out["affine_scale_shift"] = [s, t]
    masks = [~o for o in src["occ"]]
    out["flow_warped_log_change"] = metrics.flow_warped_error(depths, src["flow"], masks)
    return out


def static_mask(frames: list[np.ndarray], flows: list[np.ndarray], thresh_px: float = 0.25) -> np.ndarray:
    """Pixels that never move: RAFT flow magnitude under thresh_px in every frame pair."""
    mag = np.max([np.hypot(f[..., 0], f[..., 1]) for f in flows], axis=0)
    return mag < thresh_px


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--backend", default="torch")
    p.add_argument("--size", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--mode", default="buffered")
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--overlap", type=int, default=4)
    p.add_argument("--recipe", default=None)
    p.add_argument("--frames", type=int, default=CLIP_FRAMES)
    p.add_argument("--baseline", default=None,
                   help="variant id of the same mode at full precision, for mode-matched fidelity of compressed variants")
    p.add_argument("--group", default="phase4-video")
    a = p.parse_args()
    vid = variant_id(a)
    src_id = a.source.replace("/", "-") + (f"-{a.frames}f" if a.source.startswith("clip/") else "")
    out = RESULTS / a.group / f"{src_id}__{vid}.json"
    if out.exists():
        print("skip", out.name)
        return
    src = load_source(a.source, a.frames)
    ref_a = argparse.Namespace(**{**vars(a), **REF})
    ref_file = WORK / f"{src_id}__{a.size}__{variant_id(ref_a)}.npz"
    is_ref = vid == variant_id(ref_a)
    if src["f_gt"] is not None:
        f_px = src["f_gt"]
    elif ref_file.exists():
        f_px = float(np.load(ref_file)["f_px"])
    else:  # the reference run fixes the clip's focal: FOV median over the first 16 frames (torch FP32)
        import torch

        from .models import load_torch

        m, tf = load_torch(a.size, "mps", "fp32")
        with torch.no_grad():
            f_px = float(m.fov.focal_length_px(torch.stack([tf(f) for f in src["frames"][:16]])))
        del m
    t0 = time.perf_counter()
    invs = run_variant(a, src["frames"], f_px)
    secs = time.perf_counter() - t0
    bad = [float((~np.isfinite(i)).mean()) for i in invs]
    if any(bad):
        # A result, not a crash: the variant produced NaN or inf (e.g. an FP16 overflow). Record where and how much;
        # the metrics need finite depth, so they are not computed.
        res = {"n_frames": len(invs), "seconds": secs, "f_px": f_px, "nonfinite_fraction": float(np.mean(bad)),
               "nonfinite_frames": [k for k, b in enumerate(bad) if b], "nonfinite_per_frame": bad}
        write_result(out, {**stamp(experiment=a.group, source=a.source, variant=vid), "status": "nonfinite_output",
                           "config": {k: v for k, v in vars(a).items()}, "reference_variant": variant_id(ref_a),
                           "is_reference": is_ref, "results": res})
        print(src_id, vid, f"NONFINITE output: {np.mean(bad):.4f} of pixels, frames {res['nonfinite_frames']}", flush=True)
        return
    res = {"n_frames": len(invs), "seconds": secs, "f_px": f_px, **temporal_metrics(src, invs, f_px)}
    if a.source == "clip/fixed_crosswalk":
        depth_stack = np.stack([metrics.depth_from_inverse(i, f_px) for i in invs])
        sm = static_mask(src["frames"], src["flow"]) & np.isfinite(depth_stack).all(axis=0)  # sky is infinite
        res["static_fraction"] = float(sm.mean())
        res.update(metrics.static_flicker(depth_stack, sm))
    WORK.mkdir(parents=True, exist_ok=True)
    if is_ref:
        np.savez_compressed(ref_file, inv=np.stack(invs).astype(np.float32), f_px=f_px)
    else:
        np.savez_compressed(WORK / f"{src_id}__{a.size}__{vid}.npz", inv=np.stack(invs).astype(np.float16), f_px=f_px)
        if ref_file.exists():
            ref = np.load(ref_file)["inv"]
            fids = [metrics.fidelity(i, r) for i, r in zip(invs, ref)]
            res["fidelity_to_ref"] = {k: float(np.mean([f[k] for f in fids])) for k in
                                      ("absrel_inv", "rel_inv_p95", "delta_1.01", "edge_f1_vs_ref")}
        base_file = WORK / f"{src_id}__{a.size}__{a.baseline}.npz" if a.baseline else None
        if base_file is not None and base_file.exists():
            # Stored variants are float16 (disk); this sets a storage floor near 3e-4 in AbsRel_inv.
            base = np.load(base_file)["inv"].astype(np.float32)
            fids = [metrics.fidelity(i.astype(np.float16).astype(np.float32), b) for i, b in zip(invs, base)]
            res["fidelity_to_baseline"] = {"baseline": a.baseline, **{k: float(np.mean([f[k] for f in fids])) for k in
                                           ("absrel_inv", "rel_inv_p95", "delta_1.01", "edge_f1_vs_ref")}}
    write_result(out, {**stamp(experiment=a.group, source=a.source, variant=vid),
                       "config": {k: v for k, v in vars(a).items()}, "reference_variant": variant_id(ref_a),
                       "is_reference": is_ref, "results": res})
    print(src_id, vid, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()
                                   if not isinstance(v, (list, dict))}), flush=True)


if __name__ == "__main__":
    main()
