"""MLX quantization recipes for the Depth Pro 2 port (mlx.nn.quantize on Linear layers).

A recipe is one or more ``w<bits>g<group>[<mode>]:<component>`` terms joined by ``+``, applied in order, e.g.
    w8g64:enc            8-bit affine, group 64, every encoder linear (within- and cross-frame blocks)
    w4g64:within         4-bit on the within-frame blocks only
    w4g64:cross          4-bit on the cross-frame (temporal) blocks only
    w4g32:within+w8g64:cross
    w4g64:fov            the focal-length estimator's trunk linears (its head stays FP32, see _predicate)
Components: enc, within, cross, fov, all (enc + fov). MLX's quantize covers Linear (and Embedding) layers only, so
the convolutional reassemble, decoder and head stay at the model's precision; they hold a few percent of the
weights (docs/ARCHITECTURE.md). Mode suffix: none = affine; ``mx`` = mxfp4/mxfp8 (group 32) where MLX supports it.
"""

from __future__ import annotations

import re

import mlx.nn as nn

TERM = re.compile(r"^w(\d+)g(\d+)(mx)?:(enc|within|cross|fov|all)$")


def _predicate(component: str, cross_blocks: frozenset[int]):
    def pred(path: str, module) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        parts = path.split(".")
        in_enc = parts[0] == "encoder" and len(parts) > 2 and parts[1] == "blocks"
        # FOV trunk only. The FOV head stays FP32: mlx-vlm 0.8.1 FOVHead casts its input to `self.proj.weight.dtype`,
        # which is uint32 once proj is quantized, silently truncating the features (focal off by 4 to 13% at 8-bit,
        # where the same quantization in PyTorch moves it under 1%). The head is 2.1M parameters.
        in_fov = parts[0] == "fov" and len(parts) > 1 and parts[1] == "trunk"
        if component == "all":
            return in_enc or in_fov
        if component == "fov":
            return in_fov
        if not in_enc:
            return False
        block = int(parts[2])
        return {"enc": True, "within": block not in cross_blocks, "cross": block in cross_blocks}[component]

    return pred


def apply_recipe(model, recipe: str) -> dict:
    """Quantize ``model`` in place; returns per-term counts of quantized layers."""
    cross = frozenset(model.encoder.cross_frame_blocks)
    report = {}
    for term in recipe.split("+"):
        m = TERM.match(term)
        if not m:
            raise ValueError(f"bad recipe term {term!r}")
        bits, group, mx_mode, comp = int(m[1]), int(m[2]), bool(m[3]), m[4]
        pred = _predicate(comp, cross)
        count = {"n": 0, "skipped_indivisible": []}

        def counted(path, module, pred=pred, count=count, group=group):
            ok = pred(path, module)
            if ok and module.weight.shape[-1] % group:
                # e.g. the FOV head's 248-wide layers: left at full precision and reported
                count["skipped_indivisible"].append(path)
                return False
            count["n"] += ok
            return ok

        kwargs = {"group_size": group, "bits": bits, "class_predicate": counted}
        if mx_mode:
            kwargs["mode"] = f"mxfp{bits}"
        nn.quantize(model, **kwargs)
        report[term] = {"quantized_layers": count["n"], "skipped_indivisible": count["skipped_indivisible"]}
    return report


def weight_bytes(model) -> int:
    """Bytes of all parameters as stored (quantized weights, scales and biases included)."""
    from mlx.utils import tree_flatten

    return int(sum(v.nbytes for _, v in tree_flatten(model.parameters())))
