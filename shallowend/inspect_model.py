"""Count parameters per component of each Depth Pro 2 size (no weights needed: built on the meta device).

Components match the Phase 3 sensitivity groups:
  patch_embed, within_frame_blocks, cross_frame_blocks (the temporal attention), reassemble, decoder, head, fov.
Writes results/env/architecture.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from depth_pro_2.model import PRESETS, DepthPro2

from .provenance import stamp, write_result

OUT = Path(__file__).resolve().parents[1] / "results/env/architecture.json"


def component_of(name: str, cross: frozenset[int]) -> str:
    parts = name.split(".")
    if parts[0] == "encoder":
        if parts[1] == "blocks":
            return "cross_frame_blocks" if int(parts[2]) in cross else "within_frame_blocks"
        if parts[1] in ("patch_embed", "cls_token", "reg_token", "rope"):
            return "patch_embed_and_tokens"
        return parts[1]  # reassemble
    return parts[0]  # decoder, head, fov


def describe(key: str, preset: str) -> dict:
    cfg = PRESETS[preset]
    with torch.device("meta"):
        model = DepthPro2(
            backbone_preset=cfg.backbone_preset,
            reassembled_blocks=cfg.reassembled_blocks,
            cross_frame_blocks=cfg.cross_frame_blocks,
            dims_reassemble=cfg.dims_reassemble,
            dim_decoder=cfg.dim_decoder,
            fov=True,
        )
    cross = frozenset(cfg.cross_frame_blocks)
    counts: dict[str, int] = {}
    linear = conv = 0
    for name, p in model.named_parameters():
        comp = component_of(name, cross)
        counts[comp] = counts.get(comp, 0) + p.numel()
    for name, mod in model.named_modules():
        n = sum(p.numel() for p in mod.parameters(recurse=False))
        if isinstance(mod, torch.nn.Linear):
            linear += n
        elif isinstance(mod, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            conv += n
    enc = model.encoder
    blk = enc.blocks[0]
    depth_params = sum(v for k, v in counts.items() if k != "fov")
    return {
        "preset": preset,
        "backbone": cfg.backbone_preset,
        "embed_dim": enc.embed_dim,
        "num_blocks": len(enc.blocks),
        "num_heads": blk.attn.num_heads,
        "mlp_hidden": blk.mlp.fc1.out_features if hasattr(blk.mlp, "fc1") else None,
        "mlp_type": type(blk.mlp).__name__,
        "patch_size": enc.patch_size,
        "num_prefix_tokens": enc.num_prefix_tokens,
        "reassembled_blocks": list(cfg.reassembled_blocks),
        "cross_frame_blocks": list(cfg.cross_frame_blocks),
        "dims_reassemble": list(cfg.dims_reassemble),
        "dim_decoder": cfg.dim_decoder,
        "params_by_component": counts,
        "params_depth_model": depth_params,
        "params_fov": counts.get("fov", 0),
        "params_in_linear_layers": linear,
        "params_in_conv_layers": conv,
    }


def main() -> None:
    sizes = {k: describe(k, p) for k, p in {"S": "depthpro2-s", "B": "depthpro2-b",
                                             "L": "depthpro2-l", "H": "depthpro2-h"}.items()}
    write_result(OUT, {**stamp(experiment="architecture"), "sizes": sizes})
    for k, d in sizes.items():
        print(k, d["embed_dim"], d["num_blocks"], d["num_heads"], d["mlp_type"], d["params_depth_model"],
              {c: round(v / 1e6, 2) for c, v in d["params_by_component"].items()})


if __name__ == "__main__":
    main()
