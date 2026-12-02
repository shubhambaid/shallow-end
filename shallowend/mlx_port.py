"""The mlx-vlm Depth Pro 2 port (mlx_vlm.models.depth_pro_2), built in memory from Apple's pinned weights.

Precision follows Apple's PyTorch policy as closely as MLX allows (MLX has no autocast; a module computes in its
weights' dtype): ``fp32`` everything in float32; ``bf16`` / ``fp16`` the encoder, reassemble and decoder in that dtype,
the inverse-depth head and the FOV head in float32 (the FOV trunk in the reduced dtype, as under autocast).
Quantization recipes (Phase 3) apply ``mlx.nn.quantize`` to selected linear layers on top.

``fp16s`` ("FP16-safe") is fp16 with the encoder's residual stream divided by a power of two first, the same idea as
Apple's Core ML exporter (demo/export/fp16.py), written here for the MLX port: everything that writes the residual
stream is divided by d (patch embedding, prefix tokens, each block's attention and MLP output projections), each block's two LayerNorm eps by d^2
(LayerNorm is otherwise invariant to the scale), and each reassemble projection, which reads the stream, is multiplied
by d. In exact arithmetic the inverse depth is unchanged. d is the smallest power of two that brings the FP32 peak
entering any block norm on calibration frames (public clips, disjoint from evaluation) down to 2^14, as in Apple's
exporter. Without it, L overflows FP16 in its first encoder block.

Cross-frame prefix pooling: in a multi-frame window, mlx-vlm averages each cross-frame block's prefix tokens (CLS and
registers) over the frames with ``prefix.mean(axis=0)`` in the model's dtype. Those tokens carry the largest
activations in the stream (about 1.2e3 at S, 1.4e4 at B, 1.3e5 at L), and in float16 the sum over 16 frames (mlx-vlm's
default window) overflows for B and above, so every output is NaN even though no single value is out of range.
The unbuffered cache (CrossFrameCache.update) averages the same tokens over its ring, with the same problem (4
frames are enough at H+). ``_pool_prefix_in_fp32`` (applied on import) takes both means in float32 and casts back; in
float32 it changes nothing.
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


def _pool_prefix_in_fp32() -> None:
    """Replace DINOv3Trunk.encode with the same code, pooling the cross-frame prefix in float32 (module docstring).

    Fails loudly if the installed mlx-vlm no longer has the expected line, so a library update cannot silently drop
    or double the fix."""
    import inspect

    from mlx_vlm.models.depth_pro_2 import encoder as E

    if getattr(E.DINOv3Trunk.encode, "_shallowend_fp32_pool", False):
        return
    if "pooled = prefix.mean(axis=0, keepdims=True)" not in inspect.getsource(E.DINOv3Trunk.encode) \
            or "pooled = prefixes[:count].mean(axis=0)" not in inspect.getsource(E.CrossFrameCache.update):
        raise RuntimeError("mlx-vlm DINOv3Trunk.encode or CrossFrameCache.update changed; review _pool_prefix_in_fp32")

    def update(self, index, block, prefix, key, value):  # CrossFrameCache.update (unbuffered video), same change
        if index not in self.layers:
            _, heads, patches, dim = key.shape
            shape = (1, heads, E.PREFIX_TOKENS + self.window * patches, dim)
            self.layers[index] = (
                0,
                mx.zeros((self.window, *prefix.shape), dtype=prefix.dtype),
                mx.zeros(shape, dtype=key.dtype),
                mx.zeros(shape, dtype=value.dtype),
            )
        seen, prefixes, keys, values = self.layers[index]
        slot = seen % self.window
        count = min(seen + 1, self.window)
        prefixes[slot] = prefix
        pooled = prefixes[:count].astype(mx.float32).mean(axis=0).astype(prefix.dtype)
        _, pooled_key, pooled_value = block.attn.project(block.norm1(pooled), None)

        patches = key.shape[2]
        start = E.PREFIX_TOKENS + slot * patches
        keys[:, :, start : start + patches] = key
        values[:, :, start : start + patches] = value
        keys[:, :, : E.PREFIX_TOKENS] = pooled_key
        values[:, :, : E.PREFIX_TOKENS] = pooled_value
        self.layers[index] = (seen + 1, prefixes, keys, values)
        end = E.PREFIX_TOKENS + count * patches
        return keys[:, :, :end], values[:, :, :end]

    def encode(self, x, *, independent=False, cache=None):
        patches = self.patch_embed(x.astype(self.patch_embed.proj.weight.dtype))
        frames, height, width, dim = patches.shape
        prefix = mx.concatenate([self.cls_token, self.reg_token], axis=1)
        prefix = mx.broadcast_to(prefix, (frames, E.PREFIX_TOKENS, dim))
        tokens = mx.concatenate([prefix, patches.reshape(frames, -1, dim)], axis=1)
        rope = E.rotary_embeddings(height, width, self.head_dim)
        joint_rope = tuple(mx.tile(part, (frames, 1)) for part in rope)
        features = []
        for i, block in enumerate(self.blocks):
            if i not in self.cross_frame_blocks:
                tokens = block(tokens, rope)
            else:
                prefix, patches = tokens[:, : E.PREFIX_TOKENS], tokens[:, E.PREFIX_TOKENS:]
                if cache is not None:
                    q, k, v = block.attn.project(block.norm1(patches), rope)
                    k, v = cache.update(i, block, prefix, k, v)
                    patches = block.finish(patches, q, k, v)
                elif independent or frames == 1:
                    patches = block(tokens, rope)[:, E.PREFIX_TOKENS:]
                else:
                    pooled = prefix.astype(mx.float32).mean(axis=0, keepdims=True).astype(prefix.dtype)
                    joint = mx.concatenate([pooled, patches.reshape(1, -1, dim)], axis=1)
                    patches = block(joint, joint_rope)[:, E.PREFIX_TOKENS:].reshape(frames, height * width, dim)
                tokens = mx.concatenate([prefix, patches], axis=1)
            if i in self.taps:
                features.append(tokens)
        return features, (height, width)

    encode._shallowend_fp32_pool = True
    E.DINOv3Trunk.encode = encode
    E.CrossFrameCache.update = update


_pool_prefix_in_fp32()


FP16_TARGET_PEAK = 2.0**14


def residual_peak(model, frames: list[np.ndarray]) -> float:
    """Largest |x| entering any encoder block norm (norm1 or norm2) over ``frames`` (RGB uint8), single-frame path."""
    from mlx_vlm.models.depth_pro_2.encoder import PREFIX_TOKENS, rotary_embeddings

    enc, peak = model.encoder, 0.0
    for rgb in frames:
        x = normalize(rgb)[None]
        h, w = x.shape[1:3]
        ph, pw = -h % 32, -w % 32
        if ph or pw:
            x = mx.pad(x, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="edge")
        patches = enc.patch_embed(x.astype(enc.patch_embed.proj.weight.dtype))
        _, gh, gw, dim = patches.shape
        tokens = mx.concatenate([enc.cls_token, enc.reg_token, patches.reshape(1, -1, dim)], axis=1)
        rope = rotary_embeddings(gh, gw, enc.head_dim)
        for i, block in enumerate(enc.blocks):
            x1 = tokens + block.gamma_1 * block.attn.attend(*block.attn.project(block.norm1(tokens), rope))
            x2 = x1 + block.gamma_2 * block.mlp(block.norm2(x1))
            mx.eval(x1, x2)
            peak = max(peak, float(mx.abs(tokens).max()), float(mx.abs(x1).max()))
            tokens = mx.concatenate([tokens[:, :PREFIX_TOKENS], x2[:, PREFIX_TOKENS:]], axis=1) \
                if i in enc.cross_frame_blocks else x2
    return peak


def divide_residual_stream(model, d: float) -> None:
    """Divide the encoder's residual stream by ``d`` (see the module docstring); the output is unchanged."""
    enc = model.encoder
    enc.cls_token = enc.cls_token / d
    enc.reg_token = enc.reg_token / d
    enc.patch_embed.proj.weight = enc.patch_embed.proj.weight / d
    if "bias" in enc.patch_embed.proj:
        enc.patch_embed.proj.bias = enc.patch_embed.proj.bias / d
    for block in enc.blocks:
        # The writers are the attention and MLP output projections (as in Apple's exporter); dividing their weights
        # keeps small layer-scale gammas out of FP16's subnormal range.
        for writer in (block.attn.proj, block.mlp.fc2):
            writer.weight = writer.weight / d
            if "bias" in writer:
                writer.bias = writer.bias / d
        block.norm1.eps = block.norm1.eps / d**2
        block.norm2.eps = block.norm2.eps / d**2
    for layers in enc.reassemble:
        layers[0].weight = layers[0].weight * d


def fp16_divisor(size: str, model=None) -> tuple[float, float]:
    """(divisor, FP32 peak) for ``size``, fitted on the calibration frames."""
    import math

    from .coreml_quant import calibration_frames

    model = model or load_mlx(size, "fp32")
    frames = [(f["frame"][0].transpose(1, 2, 0).astype(np.float32) * 255).round().astype(np.uint8)
              for f in calibration_frames(480, 640, n=6)]
    peak = residual_peak(model, frames)
    return 2.0 ** max(0, math.ceil(math.log2(peak / FP16_TARGET_PEAK))), peak


def load_mlx(size: str, precision: str = "fp32"):
    if precision == "fp16s":
        model = load_mlx(size, "fp32")
        d, peak = fp16_divisor(size, model)
        divide_residual_stream(model, d)
        cast(model, mx.float16)
        model.fp16_divisor, model.fp32_peak = d, peak
        print(f"fp16s: FP32 peak {peak:.0f}, residual divisor {d:g}", flush=True)
        return model
    if precision == "bf16d32":  # bf16, decoder in float32
        model = _load(size, "bf16")
        model.decoder.set_dtype(mx.float32)
        mx.eval(model.parameters())
        return model
    if precision == "fp16l32":
        # fp16 without any rescaling, float32 only where float16 overflows at H+: the last encoder block (its output
        # passes 65504 on some inputs), the reassemble stage that reads it, and the decoder (Winograd convolution).
        model = _load(size, "fp16")
        reload = _load(size, "fp32")
        model.encoder.blocks[-1] = reload.encoder.blocks[-1]
        model.encoder.reassemble[-1] = reload.encoder.reassemble[-1]
        model.decoder = reload.decoder
        mx.eval(model.parameters())
        return model
    if precision == "fp16r32":
        # fp16s with the decoder in float32 (no float16 Winograd convolution there) and the stock LayerNorm eps: eps is
        # code, not a weight, so this is exactly what a saved checkpoint gives when stock mlx-vlm loads it.
        model = load_mlx(size, "fp32")
        eps = [(b.norm1.eps, b.norm2.eps) for b in model.encoder.blocks]
        d, peak = fp16_divisor(size, model)
        divide_residual_stream(model, d)
        for b, (e1, e2) in zip(model.encoder.blocks, eps):
            b.norm1.eps, b.norm2.eps = e1, e2
        cast(model, mx.float16)
        model.decoder.set_dtype(mx.float32)
        mx.eval(model.parameters())
        model.fp16_divisor, model.fp32_peak = d, peak
        print(f"fp16r32: FP32 peak {peak:.0f}, residual divisor {d:g}", flush=True)
        return model
    return _load(size, precision)


def cast(model, dt) -> None:
    model.encoder.set_dtype(dt)
    model.decoder.set_dtype(dt)
    if model.fov is not None and hasattr(model.fov, "trunk"):
        model.fov.trunk.set_dtype(dt)
    mx.eval(model.parameters())


def _load(size: str, precision: str = "fp32"):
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
        cast(model, DTYPES[precision])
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
    output on both floor splits (it is about 8x closer to FP32 than bf16); else fp16s (fp16 with the residual
    divisor) where its runs are finite on both; else bf16. Before 2026-12-01 08:40 IST, L used bf16 (round 1)."""
    from .provenance import RESULTS

    def ok(group: str, precision: str) -> bool:
        files = [RESULTS / group / f"{ds}-floor__mlx-{size}-gpu-{precision}.json" for ds in ("ibims", "kitti")]
        return all(f.exists() and json.loads(f.read_text()).get("status", "ok") == "ok" for f in files)

    if ok("phase2-mlx", "fp16"):
        return "fp16"
    return "fp16s" if ok("phase2-mlx-fp16s", "fp16s") else "bf16"


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "base":
        print(base_precision(sys.argv[2]))
    else:
        sys.exit("usage: python -m shallowend.mlx_port base SIZE")
