"""Phase 2: validate the mlx-vlm port against the official PyTorch model, block by block and end to end.

For each size, on a few real images (iBims and KITTI floor items): the token state after every encoder block
(PyTorch CPU FP32 vs MLX FP32), the final inverse depth (fidelity metrics) and the FOV focal length.

    python -m shallowend.mlx_validate S [--items 3]
Writes results/phase2-mlx/validate_<size>.json.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from . import datasets, metrics
from .models import load_torch
from .provenance import RESULTS, stamp, write_result


def torch_block_states(model, transform, rgb: np.ndarray) -> list[np.ndarray]:
    """Token state after every block, mirroring MultiViewEncoder.encode for one frame."""
    from torch.nn import functional as F

    enc = model.encoder
    x = transform(rgb)[None]
    h, w = x.shape[-2:]
    x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="replicate")
    grid = (x.shape[-2] // enc.patch_size, x.shape[-1] // enc.patch_size)
    rope = enc.rope.get_embed(shape=grid)
    tokens = enc.embed(x)
    states = []
    with torch.no_grad():
        for idx, block in enumerate(enc.blocks):
            tokens = enc.cross_frame_attention(block, tokens, rope) if idx in enc.cross_frame_blocks else block(tokens, rope=rope)
            states.append(tokens.float().numpy().copy())
    return states


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("--items", type=int, default=3)
    a = p.parse_args()
    out = RESULTS / "phase2-mlx" / f"validate_{a.size}.json"
    if out.exists():
        print("skip", out.name)
        return
    from .mlx_port import MLXPredictor, mlx_block_states

    tmodel, transform = load_torch(a.size, "cpu", "fp32")
    mpred = MLXPredictor(a.size, "fp32")
    items = [*datasets.iterate("ibims", "floor", a.items), *datasets.iterate("kitti", "floor", a.items)]
    rows = []
    for it in items:
        ts = torch_block_states(tmodel, transform, it.rgb)
        ms = mlx_block_states(mpred.model, it.rgb)
        per_block = []
        for i, (t, m) in enumerate(zip(ts, ms)):
            d = np.abs(t - m)
            per_block.append({"block": i, "max_abs": float(d.max()), "ref_max_abs": float(np.abs(t).max()),
                              "rel_max": float(d.max() / max(np.abs(t).max(), 1e-12)),
                              "rel_rms": float(np.sqrt((d ** 2).mean()) / max(np.sqrt((t ** 2).mean()), 1e-12))})
        with torch.no_grad():
            pt = tmodel.infer(transform(it.rgb))
        inv_t, f_t = pt["inverse_depth"].numpy(), float(pt["focallength_px"])
        inv_m, f_m = mpred(it.rgb)
        rows.append({"id": it.id, "blocks": per_block,
                     "final": metrics.fidelity(inv_m, inv_t, f_m, f_t), "focal_torch": f_t, "focal_mlx": f_m})
        print(it.id, "worst block rel_max", max(b["rel_max"] for b in per_block),
              "final absrel_inv", rows[-1]["final"]["absrel_inv"], "focal", f_t, f_m, flush=True)
    worst = max((b for r in rows for b in r["blocks"]), key=lambda b: b["rel_max"])
    write_result(out, {**stamp(experiment="phase2-mlx-validate", size=a.size,
                               reference="torch CPU FP32", candidate="mlx-vlm depth_pro_2, FP32, Apple pinned weights"),
                       "worst_block": worst,
                       "final_absrel_inv_max": max(r["final"]["absrel_inv"] for r in rows),
                       "focal_rel_diff_max": max(r["final"]["focal_rel_diff"] for r in rows),
                       "items": rows})


if __name__ == "__main__":
    main()
