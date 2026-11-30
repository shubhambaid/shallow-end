"""The mlx-vlm Depth Pro 2 port (mlx_vlm.models.depth_pro_2), built in memory from Apple's pinned weights.

Precision follows Apple's PyTorch policy as closely as MLX allows (MLX has no autocast; a module computes in its
weights' dtype): ``fp32`` everything in float32; ``bf16`` / ``fp16`` the encoder, reassemble and decoder in that dtype,
the inverse-depth head and the FOV head in float32 (the FOV trunk in the reduced dtype, as under autocast).
Quantization recipes (Phase 3) apply ``mlx.nn.quantize`` to selected linear layers on top.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import hf_hub_download

REPO = Path(__file__).resolve().parents[1]
CFG = json.loads((REPO / "configs/models.json").read_text())
DTYPES = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}


def load_mlx(size: str, precision: str = "fp32"):
    from mlx_vlm.models.depth_pro_2.config import ModelConfig
    from mlx_vlm.models.depth_pro_2.depth_pro_2 import Model

    spec, focal = CFG["hf"][size], CFG["hf"]["focal"]
    config_path = hf_hub_download(spec["repo"], "config.json", revision=spec["revision"])
    config = ModelConfig.from_dict({**json.loads(Path(config_path).read_text()), "fov": True})
    weights = mx.load(hf_hub_download(spec["repo"], "model.safetensors", revision=spec["revision"]))
    weights.update((f"fov.{k}", v) for k, v in
                   mx.load(hf_hub_download(focal["repo"], "model.safetensors", revision=focal["revision"])).items())
    model = Model(config)
    model.load_weights(list(model.sanitize(weights).items()), strict=True)
    if precision != "fp32":
        dt = DTYPES[precision]
        model.encoder.set_dtype(dt)
        model.decoder.set_dtype(dt)
        if model.fov is not None and hasattr(model.fov, "trunk"):
            model.fov.trunk.set_dtype(dt)
    mx.eval(model.parameters())
    return model


def normalize(rgb: np.ndarray) -> mx.array:
    from mlx_vlm.models.depth_pro_2.processing_depth_pro_2 import DepthPro2Processor

    return DepthPro2Processor()(rgb)["pixel_values"]


class MLXPredictor:
    """Same contract as run_eval's predictors: RGB uint8 -> (inverse depth float32, FOV focal in px)."""

    def __init__(self, size: str, precision: str, recipe: str | None = None):
        self.model = load_mlx(size, precision)
        if recipe:
            from .mlx_quant import apply_recipe

            self.quant_report = apply_recipe(self.model, recipe)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        x = normalize(rgb)[None]
        inv = self.model(x)
        f = self.model.fov.focal_length_px(x)
        mx.eval(inv, f)
        return np.asarray(inv[0].astype(mx.float32)), float(f.item())


def mlx_block_states(model, rgb: np.ndarray) -> list[np.ndarray]:
    """Token state after every encoder block for one frame (mirrors DINOv3Trunk.encode with frames == 1)."""
    from mlx_vlm.models.depth_pro_2.encoder import PREFIX_TOKENS, rotary_embeddings

    enc = model.encoder
    x = normalize(rgb)[None]
    h, w = x.shape[1:3]
    ph, pw = -h % 32, -w % 32
    if ph or pw:
        x = mx.pad(x, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="edge")
    patches = enc.patch_embed(x.astype(enc.patch_embed.proj.weight.dtype))
    _, gh, gw, dim = patches.shape
    prefix = mx.concatenate([enc.cls_token, enc.reg_token], axis=1)
    tokens = mx.concatenate([prefix, patches.reshape(1, -1, dim)], axis=1)
    rope = rotary_embeddings(gh, gw, enc.head_dim)
    states = []
    for i, block in enumerate(enc.blocks):
        if i in enc.cross_frame_blocks:
            pre = tokens[:, :PREFIX_TOKENS]
            tokens = mx.concatenate([pre, block(tokens, rope)[:, PREFIX_TOKENS:]], axis=1)
        else:
            tokens = block(tokens, rope)
        mx.eval(tokens)
        states.append(np.asarray(tokens.astype(mx.float32)))
    return states


def base_precision(size: str) -> str:
    """Reduced-precision MLX base for compression and video runs: fp16 where the Phase 2 fp16 runs produced finite
    output on both floor splits (it is about 8x closer to FP32 than bf16), bf16 otherwise (fp16 overflows for L)."""
    from .provenance import RESULTS

    for ds in ("ibims", "kitti"):
        f = RESULTS / "phase2-mlx" / f"{ds}-floor__mlx-{size}-gpu-fp16.json"
        if not f.exists() or json.loads(f.read_text()).get("status", "ok") != "ok":
            return "bf16"
    return "fp16"


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "base":
        print(base_precision(sys.argv[2]))
    else:
        sys.exit("usage: python -m shallowend.mlx_port base SIZE")
