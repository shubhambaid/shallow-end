"""Model cards for the released weights, generated from the result files (no number is typed by hand).

    python -m shallowend.release_cards OUT_DIR    # writes OUT_DIR/<repo name>/README.md for each release

Sources: results/summary/phase3_confirm_pairs.csv (fidelity on the full test sets, judged against the deployment
spread measured on the same images), phase3_confirm.csv and phase1_eval.csv (accuracy against ground truth),
phase1_bench.csv and phase3_bench.csv (latency at 640x480 on an M4 Pro), diag-units (compute-unit check),
release/*.json (files and checksums).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
SITE = "https://shallowend.alethic-labs.com"
REPO = "https://github.com/shubhambaid/shallow-end"
NOTICE = "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."
SIZE_NAME = {"S": "S", "B": "B", "L": "L", "H": "H+"}


def rows(name: str) -> list[dict]:
    with (RESULTS / "summary" / f"{name}.csv").open(newline="") as fh:
        return list(csv.DictReader(fh))


def one(rs: list[dict], **kw) -> dict:
    hits = [r for r in rs if all(r.get(k, "") == v for k, v in kw.items())]
    if len(hits) != 1:
        raise LookupError(f"{len(hits)} rows for {kw}")
    return hits[0]


pct = lambda v, d=3: f"{100 * float(v):.{d}f}%"  # noqa: E731
ms = lambda v: f"{float(v):.0f} ms"  # noqa: E731
gib = lambda v: f"{int(float(v)) / 2**30:.2f} GiB"  # noqa: E731


def fidelity_table(size: str, backend: str, recipe: str, source: str = "phase3_confirm_pairs", **kw) -> str:
    pairs = rows(source)
    lines = ["| Test set | Images | Mean difference from FP32 | Upper 95% bound | Deployment spread | Verdict |",
             "| --- | --- | --- | --- | --- | --- |"]
    for ds, name in (("ibims", "iBims-1 (indoor)"), ("kitti", "KITTI Eigen (outdoor)")):
        r = one(pairs, size=size, dataset=ds, backend=backend, recipe=recipe, **kw)
        lines.append(f"| {name} | {r['n']} | {pct(r['absrel_inv'])} | {pct(r['absrel_inv_hi'])} | "
                     f"{pct(r['deployment_spread_absrel_inv'])} | {r['verdict_fidelity']} |")
    return "\n".join(lines)


def accuracy_table(size: str, variant: dict, base: dict | None, base_name: str, source: str = "phase3_confirm") -> str:
    conf, ev = rows("phase3_confirm"), rows("phase1_eval")
    var = rows(source)
    lines = ["| Test set | Model | delta1 | AbsRel |", "| --- | --- | --- | --- |"]
    for ds, name in (("ibims", "iBims-1"), ("kitti", "KITTI")):
        ref = one(ev, size=size, dataset=ds, backend="torch", device="mps", precision="fp32", compute_units="", recipe="")
        lines.append(f"| {name} | Apple's PyTorch model, FP32 | {float(ref['gt_focal.delta1']):.4f} | {float(ref['gt_focal.abs_rel']):.4f} |")
        if base is not None:
            b = one(conf, size=size, dataset=ds, **base)
            lines.append(f"| {name} | {base_name} | {float(b['gt_focal.delta1']):.4f} | {float(b['gt_focal.abs_rel']):.4f} |")
        v = one(var, size=size, dataset=ds, **variant)
        lines.append(f"| {name} | **this model** | {float(v['gt_focal.delta1']):.4f} | {float(v['gt_focal.abs_rel']):.4f} |")
    return "\n".join(lines)


HUB = "https://huggingface.co/shubhambaid/shallowend-dp2-h-mlx-w8g64"
FIRST_WEIGHTS = "332ed379f7452076e7a84cc556104a87c730c9c8"  # Hub commit of the first release (float16, 2026-12-01)
NEW = "candidate-h-mlx-w8g64-fp16l32"  # how results/release names the replacement


def h_changelog() -> str:
    """Dated changelog of the H+ repo. Refuses to build unless the replacement is finite and within the spread."""
    old = json.loads((RESULTS / "release" / "shallowend-dp2-h-mlx-w8g64-sintel-single.json").read_text())
    o = old["summary"]["as_released"]
    new = json.loads((RESULTS / "release" / f"{NEW}-sintel-every-frame.json").read_text())
    tot = new["totals"]
    pairs = [r for r in rows("phase5_h_repair_pairs") if r["precision"] == "fp16l32"]
    if new["n_scenes"] != 12 or tot["single"] or tot["rolling4"] or tot["buffered16"] or len(pairs) != 2 \
            or any(r["verdict_fidelity"] != "within deployment spread" for r in pairs):
        raise SystemExit("H+ replacement: not finite on every frame or not within the spread; no card")
    vid = [r for r in rows("phase4_video") if r["variant"].startswith("mlx-H-") and r["source"].startswith("sintel")]
    v_all, v_bad = {r["source"] for r in vid}, {r["source"] for r in vid if r["status"] != "ok"}
    return f"""## Changelog

**2026-12-03: weights replaced.**

- *What was wrong:* the first weights returned NaN or inf for part of the image on some inputs. Every fifth frame of
  {old['n_scenes']} Sintel scenes as single images: {o['frames_affected']} of {o['frames']} frames, on {o['scenes_affected']} scenes, up to
  {100 * o['max_fraction']:.0f}% of the pixels. In video, {len(v_bad)} of {len(v_all)} scenes. The iBims-1 and KITTI test images were all
  finite, so the check before release did not catch it. The first card also said that single images were not affected,
  which was wrong.
- *When found:* 2026-12-02 (IST), the day after the release, when the study's Sintel video runs finished.
- *Cause:* two float16 overflows. The output of the last encoder block passes float16's maximum (65504) on some inputs,
  and MLX's Winograd convolution on the GPU overflows inside the decoder although its inputs and outputs are in range.
- *What changed:* the last encoder block, the reassemble stage that reads it and the decoder are now float32. The rest
  stays float16 and the encoder keeps the same 8-bit recipe. Every frame of the same {new['n_scenes']} scenes ({tot['frames']} frames): 0 with a
  non-finite pixel, as single images and in both video modes (video with the fix of mlx-vlm PR #2864, see below).
- *Old weights:* still in this repository's history, at revision [`{FIRST_WEIGHTS[:7]}`]({HUB}/tree/{FIRST_WEIGHTS}). Do not use them.

**2026-12-02: card corrected** to describe the problem, before the fix was known.

**2026-12-01: first release.**"""


def header(size: str, fmt_tag: str, base_model: str) -> str:
    return f"""---
license: other
license_name: apple-machine-learning-research-model-license
license_link: LICENSE
base_model: {base_model}
pipeline_tag: depth-estimation
tags:
- depth-estimation
- metric-depth
- depth-pro-2
- {fmt_tag}
- research-only
---
"""


def common_footer(size: str) -> str:
    return f"""## License and terms

{NOTICE}

The weights are Apple's Depth Pro 2 {SIZE_NAME[size]} weights, modified as listed above, and remain under the
Apple Machine Learning Research Model License Agreement, included as `LICENSE` (byte-identical to Apple's
`LICENSE_MODEL`). They are for non-commercial scientific research only. This is an unofficial release derived from
Apple's Depth Pro 2; it is not made, reviewed or endorsed by Apple.

## Evaluation data

iBims-1 (100 test images) and the KITTI Eigen test split (200 images used here) are not included. Fidelity is the
mean relative difference of inverse depth from Apple's PyTorch model at FP32 on the same image, with a bootstrap 95%
interval. The deployment spread is the largest such difference among Apple's own full-precision paths (bf16 on the
GPU, Core ML FP16 on the GPU and on the Neural Engine) on the same images, at its upper 95% bound: "within" means no
more different from FP32 than choosing another of Apple's official paths. Accuracy uses the ground-truth focal
length. Every number here is generated from the study's result files.

## More

Study, method and all results: {SITE}. Code and per-image results: {REPO}.
"""


def card_h() -> str:
    size, recipe, name = "H", "w8g64:enc", "shallowend-dp2-h-mlx-w8g64"
    rel = json.loads((RESULTS / "release" / f"{NEW}.json").read_text())
    if rel["reload_parameters_mismatched"] or not all(rel["reload_outputs_bitwise_equal"]):
        raise SystemExit("H+ replacement: reload check failed; no card")
    fb = rows("phase5_h_final_bench")
    b_new, b_old = one(fb, size=size, precision="fp16l32", recipe=recipe), one(fb, size=size, precision="fp16", recipe=recipe)
    b_base = one(rows("phase1_bench"), size=size, hw="480x640", backend="mlx", device="gpu", precision="fp16", compute_units="", recipe="")
    group, bits = rel["config"]["quantization"]["group_size"], rel["config"]["quantization"]["bits"]
    st = rel["files"]["model.safetensors"]
    n_test = sum(int(r["n"]) for r in rows("phase5_h_repair_pairs") if r["precision"] == "fp16l32")
    tot = json.loads((RESULTS / "release" / f"{NEW}-sintel-every-frame.json").read_text())["totals"]
    return header(size, "mlx", "apple/DepthPro2-H") + f"""
# Depth Pro 2 H+, MLX, {bits}-bit encoder (groups of {group})

{h_changelog()}

## What this is

Unofficial; derived from Apple's Depth Pro 2; not endorsed by Apple. For non-commercial scientific research only.

Apple's Depth Pro 2 H+ for [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) on Apple Silicon, with every linear layer of
the encoder's transformer blocks quantized to {bits} bits ({rel['quantized_layers']} layers, affine, groups of {group}). The rest is float16,
except float32 where float16 overflows (see Modifications). Its output is within the deployment spread on both of the
study's full test sets.

> **Check the output for non-finite values.** "Finite" is tested, not proven: {n_test} test images and {tot['frames']} Sintel frames.
> Use `mx.isfinite(result["inverse_depth"]).all()`, on the inverse depth: depth itself is infinite where the inverse
> depth is zero, such as sky. Where it fails, use Apple's float32 weights.

## Use

```python
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor, read_image

model, processor = load("shubhambaid/{name}")
predictor = DepthPro2Predictor(model, processor)
result = predictor.infer(read_image("image.jpg"))
assert mx.isfinite(result["inverse_depth"]).all()
depth_m = result["depth"]
```

Do not call `model.to_float16()` or `set_dtype` on it: that would undo the float32 parts.

**Video needs mlx-vlm PR #2864.** Released mlx-vlm averages the frames' prefix tokens in float16 before each cross-frame
block, and for H+ that sum overflows. This is in the library's code, so the weights cannot fix it. The fix (average in
float32) is [PR #2864](https://github.com/Neywa-Labs/mlx-vlm/pull/2864); the video checks above were run with it.

## Results

Fidelity to Apple's PyTorch model at FP32, full test sets:

{fidelity_table(size, "mlx", recipe, source="phase5_h_repair_pairs", precision="fp16l32")}

Accuracy against ground truth:

{accuracy_table(size, {"backend": "mlx", "precision": "fp16l32", "recipe": recipe}, {"backend": "mlx", "precision": "fp16", "recipe": ""}, "the same port, float16, unquantized", source="phase5_h_repair")}

Speed and size (one 640x480 frame, Mac mini M4 Pro, 24 GB, MLX on the GPU). Timed back to back in one session:

| | Median latency | p90 | Weights | Peak process memory |
| --- | --- | --- | --- | --- |
| **these weights** | {float(b_new['median_ms']):.1f} ms | {float(b_new['p90_ms']):.1f} ms | {gib(b_new['mlx_weight_bytes'])} | {gib(b_new['peak_footprint_bytes'])} |
| first release (replaced) | {float(b_old['median_ms']):.1f} ms | {float(b_old['p90_ms']):.1f} ms | {gib(b_old['mlx_weight_bytes'])} | {gib(b_old['peak_footprint_bytes'])} |

The unquantized float16 port took {ms(b_base['median_ms'])} with {gib(b_base['mlx_weight_bytes'])} of weights in an earlier session. What 8 bits buys
here is a smaller download, not speed.

## Modifications from Apple's release

- Converted from Apple's PyTorch checkpoint (`apple/DepthPro2-H`) and focal estimator (`apple/DepthPro2-focal`) to the
  mlx-vlm Depth Pro 2 port, in the layout of the converted mlx-vlm checkpoints (focal estimator bundled).
- Encoder, reassemble stages and the focal estimator's trunk cast to float16, except the last encoder block and the
  last reassemble stage, which are float32. The decoder, the inverse-depth head and the focal head are float32.
- Every `Linear` in the encoder's transformer blocks quantized with `mlx.nn.quantize` ({bits} bits, group size {group}, affine).
  Nothing else is quantized.
- No retraining, no change to the architecture.

Reloading this folder with stock `mlx_vlm.load` gives parameters and outputs bitwise identical to the model the study
evaluated (checked on {len(rel['check_items'])} iBims-1 images). `model.safetensors` SHA-256: `{st['sha256']}`.

""" + common_footer(size)


def card_coreml(size: str, name: str) -> str:
    rel = json.loads((RESULTS / "release" / f"{name}.json").read_text())
    bench1, bench3 = rows("phase1_bench"), rows("phase3_bench")
    b_gpu = one(bench1, size=size, hw="480x640", backend="coreml", device="", precision="", compute_units="gpu", recipe="")
    v_gpu = one(bench3, size=size, hw="480x640", backend="coreml", device="", precision="", compute_units="gpu", recipe="lin8:all")
    du = json.loads((RESULTS / "diag-units" / f"ibims__{size}-lin8-all-diag10.json").read_text())
    u = {k: du["units"][k]["absrel_inv_mean"] for k in ("cpu", "gpu", "ane")}
    n_du = du["units"]["cpu"]["n"]
    comp = {r: json.loads((RESULTS / "phase3-coreml-compress" / f"depthpro2-{size.lower()}_{r}_w1__lin8-all.json").read_text())
            for r in ("480x640", "352x1216")}
    pk = "\n".join(f"| `depthpro2-{size.lower()}_{r}_w1_lin8.mlpackage` | {r.replace('x', ' x ')} (height x width) | "
                   f"{c['package_bytes'] / 2**20:.0f} MiB | {c['source_bytes'] / 2**20:.0f} MiB |" for r, c in comp.items())
    return header(size, "coreml", f"apple/DepthPro2-{size}") + f"""
# Depth Pro 2 {SIZE_NAME[size]}, Core ML, 8-bit weights

Unofficial; derived from Apple's Depth Pro 2; not endorsed by Apple. For non-commercial scientific research only.

> **Load with `CPU_AND_GPU` (or `CPU_ONLY`). Do not use the Neural Engine.** On `CPU_AND_NE`, and therefore on
> `ALL`, Core ML computes this file wrongly: on the first {n_du} iBims-1 images the output is {pct(u['ane'], 0)} off
> FP32 on the Neural Engine, against {pct(u['cpu'], 2)} on the CPU and {pct(u['gpu'], 2)} on the GPU. Reported to
> Apple as [coremltools#2932](https://github.com/apple/coremltools/issues/2932).

Apple's Depth Pro 2 {SIZE_NAME[size]} as single-image Core ML packages, with every model weight quantized to int8
(linear, symmetric, per output channel) by coremltools 9.0. In the Shallow End study it is within the deployment
spread on iBims-1 and statistically indistinguishable from it on KITTI, on the full test sets.

| Package | Input | Size | Uncompressed FP16 |
| --- | --- | --- | --- |
{pk}

## Use

```python
import coremltools as ct
import numpy as np

model = ct.models.MLModel("depthpro2-{size.lower()}_480x640_w1_lin8.mlpackage", compute_units=ct.ComputeUnit.CPU_AND_GPU)
frame = rgb_uint8.astype(np.float32) / 255.0                      # (480, 640, 3) RGB
out = model.predict({{"frame": frame.astype(np.float16).transpose(2, 0, 1)[None]}})
inverse_depth = out["inverse_depth"][0]
```

Inputs and outputs are those of Apple's exporter (`demo/export` in apple-aiml-research/ml-depth-pro-2): a float16
RGB frame in [0, 1] at the package's fixed size, inverse depth out. Metric depth needs the focal length, as in
Apple's demo.

## Results

Fidelity to Apple's PyTorch model at FP32, full test sets, on `CPU_AND_GPU`:

{fidelity_table(size, "coreml", "lin8:all", compute_units="gpu")}

Accuracy against ground truth (`CPU_AND_GPU`):

{accuracy_table(size, {"backend": "coreml", "compute_units": "gpu", "recipe": "lin8:all"}, None, "")}

Speed (one 640x480 frame, Mac mini M4 Pro, 24 GB, `CPU_AND_GPU`): median {ms(v_gpu['median_ms'])}, against
{ms(b_gpu['median_ms'])} for the uncompressed FP16 package, and the peak process memory in the same benchmark was
not lower ({gib(v_gpu['peak_footprint_bytes'])} against {gib(b_gpu['peak_footprint_bytes'])}). What 8 bits buys
here is half the file size, not speed.

## Modifications from Apple's release

- Exported with Apple's own exporter (ml-depth-pro-2 at commit `aa389cb`, unmodified) as single-image packages
  (window 1) at 480x640 and 352x1216. At 854x480 with a window of 4 the same exporter reproduces Apple's released
  packages bit for bit.
- Every weight with at least 2048 elements quantized with `coremltools.optimize.coreml.linear_quantize_weights`
  (`linear_symmetric`, int8, per channel). No other change, no retraining.

Files and SHA-256 checksums are in the study's `results/release/{name}.json`; the files here are byte copies of the
packages the study evaluated.

""" + common_footer(size)


def main() -> None:
    out = Path(sys.argv[1])
    cards = {"shallowend-dp2-h-mlx-w8g64": card_h(),
             "shallowend-dp2-l-coreml-lin8": card_coreml("L", "shallowend-dp2-l-coreml-lin8")}
    for name, text in cards.items():
        if chr(0x2014) in text:
            raise SystemExit(f"{name}: em dash in card")
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "README.md").write_text(text)
        print(f"{name}: {len(text)} chars")


if __name__ == "__main__":
    main()
