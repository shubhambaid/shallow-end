"""Compress our FP16 Core ML packages with coremltools.optimize.coreml, globally or per component.

A recipe is one or more ``<method>:<component>`` terms joined by ``+``:
  methods     lin8            int8 linear symmetric, per output channel
              lin4b32         int4 linear symmetric, per block of 32 (iOS18)
              pal<n>          n-bit k-means palettization, one table per tensor (n = 2..8)
              pal<n>g<k>      n-bit palettization, one table per group of k output channels
              w8a8            int8 activations (calibrated) + int8 weights; component must be ``all``
  components  within, cross (temporal blocks), enc (within + cross), patch, reassemble, decoder, head,
              dec (reassemble + decoder + head), all (every model weight)
Only weights named ``p_model_*`` are eligible: the ``split_*`` constants are RoPE sin/cos tables, not weights.
Calibration for W8A8 uses frames of the CC0/CC BY clips (disjoint from every evaluation set).

    python -m shallowend.coreml_quant S 480x640 pal6:all
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from .coreml_export import package_path
from .models import ROOT, SIZES
from .provenance import RESULTS, stamp, write_result

TERM = re.compile(r"^(lin8|lin4b32|pal\d(?:g\d+)?|w8a8):(within|cross|enc|patch|reassemble|decoder|head|dec|all)$")
CROSS = {"S": (5, 7, 9, 11), "B": (5, 7, 9, 11), "L": (9, 11, 13, 15, 17, 19, 21, 23),
         "H": (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)}


def component_of(name: str, cross: tuple[int, ...]) -> str | None:
    if not name.startswith("p_model_"):
        return None
    m = re.match(r"p_model_encoder_blocks_(\d+)_", name)
    if m:
        return "cross" if int(m[1]) in cross else "within"
    for comp in ("patch_embed", "reassemble", "decoder", "head"):
        if name.startswith(f"p_model_encoder_{comp}") or name.startswith(f"p_model_{comp}"):
            return "patch" if comp == "patch_embed" else comp
    return None


GROUPS = {"enc": {"within", "cross"}, "dec": {"reassemble", "decoder", "head"},
          "all": {"within", "cross", "patch", "reassemble", "decoder", "head"}}


def op_config(method: str):
    import coremltools.optimize.coreml as cto

    if method == "lin8":
        return "linear", cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel",
                                                     weight_threshold=2048)
    if method == "lin4b32":
        return "linear", cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_block",
                                                     block_size=32, weight_threshold=2048)
    m = re.match(r"pal(\d)(?:g(\d+))?$", method)
    if m:
        nbits, group = int(m[1]), m[2]
        if group:
            return "palettize", cto.OpPalettizerConfig(mode="kmeans", nbits=nbits, granularity="per_grouped_channel",
                                                       group_size=int(group), weight_threshold=2048)
        return "palettize", cto.OpPalettizerConfig(mode="kmeans", nbits=nbits, granularity="per_tensor",
                                                   weight_threshold=2048)
    raise ValueError(method)


def calibration_frames(height: int, width: int, n: int = 16) -> list[dict]:
    """Cover-cropped frames from the public clips (fixed, evenly spaced), as float16 model inputs."""
    import math

    from PIL import Image

    files = []
    for clip in ("walk", "drive", "fixed_parking"):
        fs = sorted((ROOT / "data/clips" / clip / "frames").glob("*.png"))
        files += fs[:: max(1, len(fs) // (n // 3 + 1))][: n // 3 + 1]
    out = []
    for f in files[:n]:
        im = Image.open(f).convert("RGB")
        s = max(width / im.width, height / im.height)
        im = im.resize((math.ceil(im.width * s), math.ceil(im.height * s)), Image.Resampling.LANCZOS)
        left, top = (im.width - width) // 2, (im.height - height) // 2
        rgb = np.asarray(im.crop((left, top, left + width, top + height)))
        out.append({"frame": (rgb.astype(np.float32) / 255.0).astype(np.float16).transpose(2, 0, 1)[None]})
    return out


def quantized_path(size: str, height: int, width: int, recipe: str, window: int = 1) -> Path:
    base = package_path(size, height, width, window)
    return base.parent / "q" / f"{base.stem}__{recipe.replace(':', '-').replace('+', '_')}.mlpackage"


def weight_names(model, threshold: int = 2048) -> list[str]:
    """Names of the const weights that compression can touch (ndarray with at least ``threshold`` elements).

    Same rule as coremltools.optimize.coreml.get_weights_metadata, which we cannot use: in coremltools 9.0 it crashes
    on the B and larger packages ("'list' object has no attribute 'val'") when a weight feeds an op with a list
    input, because it reads every child-op input as a single Var. Only the names are needed here."""
    import numpy as np
    from coremltools.converters.mil.frontend.milproto import load as milproto_load
    from coremltools.models import utils as model_utils

    prog = model_utils._convert_model_spec_to_pymil_prog(model, model.get_spec().specificationVersion, milproto_load.load)
    names: list[str] = []

    def walk(block) -> None:
        for op in block.operations:
            for b in op.blocks:
                walk(b)
            if op.op_type == "const" and isinstance(op.val.val, np.ndarray) and op.val.val.size >= threshold:
                names.append(op.name)

    for f in prog.functions.values():
        walk(f)
    return names


def compress(size: str, height: int, width: int, recipe: str, window: int = 1) -> Path:
    """Compress the FP16 package at this size and window (``window`` > 1: the stateful streaming step)."""
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    from .coreml_export import export

    dest = quantized_path(size, height, width, recipe, window)
    if dest.exists():
        print("exists", dest.name)
        return dest
    src = package_path(size, height, width, window)
    if not src.exists():
        export(size, height, width, window)
    model = ct.models.MLModel(str(src), skip_model_load=True)
    names = weight_names(model, 2048)
    report, t0 = {}, time.perf_counter()
    for term in recipe.split("+"):
        m = TERM.match(term)
        if not m:
            raise ValueError(f"bad recipe term {term!r}")
        method, comp = m[1], m[2]
        comps = GROUPS.get(comp, {comp})
        selected = [n for n in names if component_of(n, CROSS[size]) in comps]
        if method == "w8a8":
            if comp != "all":
                raise ValueError("w8a8 applies to the whole model")
            act = cto.OptimizationConfig(global_config=cto.experimental.OpActivationLinearQuantizerConfig(
                mode="linear_symmetric"))
            model = cto.experimental.linear_quantize_activations(model, act, sample_data=calibration_frames(height, width))
            method = "lin8"
        kind, cfg = op_config(method)
        oc = cto.OptimizationConfig(global_config=None, op_name_configs={n: cfg for n in selected})
        model = cto.linear_quantize_weights(model, oc) if kind == "linear" else cto.palettize_weights(model, oc)
        report[term] = {"weights": len(selected)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".tmp-{os.getpid()}-{dest.name}")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save(str(tmp))
    tmp.rename(dest)
    size_bytes = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    write_result(RESULTS / "phase3-coreml-compress" / f"{dest.stem}.json",
                 {**stamp(experiment="coreml-compress", size=size, height=height, width=width, recipe=recipe,
                         window=window),
                  "source": src.name, "package": dest.name, "package_bytes": size_bytes,
                  "source_bytes": sum(f.stat().st_size for f in src.rglob("*") if f.is_file()),
                  "seconds": time.perf_counter() - t0, "terms": report})
    print("wrote", dest.name, f"{size_bytes / 2**20:.1f} MiB", report, flush=True)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", choices=list(SIZES))
    p.add_argument("hw")
    p.add_argument("recipe")
    p.add_argument("--window", type=int, default=1)
    a = p.parse_args()
    h, w = map(int, a.hw.split("x"))
    compress(a.size, h, w, a.recipe, a.window)
