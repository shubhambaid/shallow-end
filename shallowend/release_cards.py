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


def fidelity_table(size: str, backend: str, recipe: str, **kw) -> str:
    pairs = rows("phase3_confirm_pairs")
    lines = ["| Test set | Images | Mean difference from FP32 | Upper 95% bound | Deployment spread | Verdict |",
             "| --- | --- | --- | --- | --- | --- |"]
    for ds, name in (("ibims", "iBims-1 (indoor)"), ("kitti", "KITTI Eigen (outdoor)")):
        r = one(pairs, size=size, dataset=ds, backend=backend, recipe=recipe, **kw)
        lines.append(f"| {name} | {r['n']} | {pct(r['absrel_inv'])} | {pct(r['absrel_inv_hi'])} | "
                     f"{pct(r['deployment_spread_absrel_inv'])} | {r['verdict_fidelity']} |")
    return "\n".join(lines)


def accuracy_table(size: str, variant: dict, base: dict | None, base_name: str) -> str:
    conf, ev = rows("phase3_confirm"), rows("phase1_eval")
    lines = ["| Test set | Model | delta1 | AbsRel |", "| --- | --- | --- | --- |"]
    for ds, name in (("ibims", "iBims-1"), ("kitti", "KITTI")):
        ref = one(ev, size=size, dataset=ds, backend="torch", device="mps", precision="fp32", compute_units="", recipe="")
        lines.append(f"| {name} | Apple's PyTorch model, FP32 | {float(ref['gt_focal.delta1']):.4f} | {float(ref['gt_focal.abs_rel']):.4f} |")
        if base is not None:
            b = one(conf, size=size, dataset=ds, **base)
            lines.append(f"| {name} | {base_name} | {float(b['gt_focal.delta1']):.4f} | {float(b['gt_focal.abs_rel']):.4f} |")
        v = one(conf, size=size, dataset=ds, **variant)
        lines.append(f"| {name} | **this model** | {float(v['gt_focal.delta1']):.4f} | {float(v['gt_focal.abs_rel']):.4f} |")
    return "\n".join(lines)


def only_recipe(size: str, backend: str, recipe: str) -> str:
    """How this recipe ranks among the recipes of its size checked on the full test sets."""
    pairs = [r for r in rows("phase3_confirm_pairs") if r["size"] == size]
    recipes = {(r["backend"], r["recipe"]) for r in pairs}
    both = {k for k in recipes if all(r["verdict_fidelity"] == "within deployment spread"
                                      for r in pairs if (r["backend"], r["recipe"]) == k)}
    if both != {(backend, recipe)}:
        raise SystemExit(f"{size}: recipes within on both test sets are {sorted(both)}, not only {(backend, recipe)}")
    return (f"Of the {len(recipes)} {SIZE_NAME[size]} recipes the Shallow End study checked on the full test sets "
            f"(Core ML and MLX, 4 to 8 bits), it is the only one within the deployment spread on both.")


def overflow_warning(size: str, name: str) -> str:
    """The float16 overflow found after release, from the single-image check and the Phase 4 video results."""
    chk = json.loads((RESULTS / "release" / f"{name}-sintel-single.json").read_text())
    s, f = chk["summary"]["as_released"], chk["summary"]["decoder_fp32"]
    vid = [r for r in rows("phase4_video") if r["variant"].startswith(f"mlx-{size}-") and r["source"].startswith("sintel")]
    v_all, v_bad = {r["source"] for r in vid}, {r["source"] for r in vid if r["status"] != "ok"}
    ok_sets = [r for r in rows("phase3_confirm") if r["size"] == size and r["backend"] == "mlx"]
    n_test = sum(int(r["n"]) for r in ok_sets if r["recipe"] == "")
    return (f"> **Known problem, not yet fixed: float16 overflow on some inputs.** On {s['scenes_affected']} of the "
            f"{chk['n_scenes']} Sintel scenes checked (synthetic frames, 436 x 1024), this checkpoint returns NaN or inf "
            f"for part of the image, for single images too: {s['frames_affected']} of {s['frames']} sampled frames, up to "
            f"{100 * s['max_fraction']:.0f}% of the pixels. In video, {len(v_bad)} of {len(v_all)} scenes are affected. "
            f"On the study's test sets (iBims-1 and KITTI, {n_test} images) every output was finite, which is why the "
            f"full-test-set check did not catch it. Casting the decoder to float32 after loading "
            f"(`model.decoder.set_dtype(mx.float32)`) leaves {f['scenes_affected']} scene ({f['frames_affected']} frames) "
            f"affected; the rest of the overflow happens earlier in the network. Check `mx.isfinite` on the output, and "
            f"use Apple's float32 weights where it fails. In the study's video runs only H+ in MLX float16 shows this: S, B and L, and "
            f"every PyTorch and Core ML path, stayed finite on all scenes.")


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


def card_mlx(size: str, recipe: str, precision: str, name: str) -> str:
    rel = json.loads((RESULTS / "release" / f"{name}.json").read_text())
    bench1, bench3 = rows("phase1_bench"), rows("phase3_bench")
    b_base = one(bench1, size=size, hw="480x640", backend="mlx", device="gpu", precision=precision, compute_units="", recipe="")
    b_var = one(bench3, size=size, hw="480x640", backend="mlx", device="gpu", precision=precision, compute_units="", recipe=recipe)
    group = rel["config"]["quantization"]["group_size"]
    bits = rel["config"]["quantization"]["bits"]
    st = rel["files"]["model.safetensors"]
    return header(size, "mlx", f"apple/DepthPro2-{size}") + f"""
# Depth Pro 2 {SIZE_NAME[size]}, MLX, {bits}-bit encoder (groups of {group})

Unofficial; derived from Apple's Depth Pro 2; not endorsed by Apple. For non-commercial scientific research only.

{overflow_warning(size, name)}

Apple's Depth Pro 2 {SIZE_NAME[size]} for [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) on Apple Silicon, with
every linear layer of the encoder's transformer blocks quantized to {bits} bits ({rel['quantized_layers']} layers,
affine, groups of {group}) and the rest at float16. {only_recipe(size, "mlx", recipe)}

## Use

```python
from mlx_vlm import load
from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor, read_image

model, processor = load("shubhambaid/{name}")
predictor = DepthPro2Predictor(model, processor)
result = predictor.infer(read_image("image.jpg"))
depth_m = result["depth"]
```

The weights are already float16 and quantized: do not call `model.to_float16()` on top.

**Video.** In released mlx-vlm, float16 video averages the frames' prefix tokens in float16, and for
{SIZE_NAME[size]} that sum overflows (already over 4 frames), so every output is NaN; the fix is
[mlx-vlm PR #2864](https://github.com/Neywa-Labs/mlx-vlm/pull/2864). The overflow described above also affects video.

## Results

Fidelity to Apple's PyTorch model at FP32, full test sets:

{fidelity_table(size, "mlx", recipe, precision=precision)}

Accuracy against ground truth:

{accuracy_table(size, {"backend": "mlx", "precision": precision, "recipe": recipe}, {"backend": "mlx", "precision": precision, "recipe": ""}, "the same port, float16, unquantized")}

Size and speed (one 640x480 frame, Mac mini M4 Pro, 24 GB, MLX on the GPU): the weights take
{gib(b_var['mlx_weight_bytes'])}, against {gib(b_base['mlx_weight_bytes'])} unquantized. Median latency
{ms(b_var['median_ms'])}, against {ms(b_base['median_ms'])} for the unquantized float16 port, and the peak process
memory in the same benchmark was not lower ({gib(b_var['peak_footprint_bytes'])} against
{gib(b_base['peak_footprint_bytes'])}). What 8 bits buys here is a smaller download and smaller weights, not speed.

## Modifications from Apple's release

- Converted from Apple's PyTorch checkpoint (`apple/DepthPro2-{size}`) and focal estimator (`apple/DepthPro2-focal`)
  to the mlx-vlm Depth Pro 2 port, in the layout of the converted mlx-vlm checkpoints (focal estimator bundled).
- Encoder, reassemble, decoder and the focal estimator's trunk cast to float16; the inverse-depth head and the focal
  head kept at float32.
- Every `Linear` in the encoder's transformer blocks quantized with `mlx.nn.quantize` ({bits} bits, group size
  {group}, affine). Nothing else is quantized.
- No retraining, no change to the architecture.

Reloading this folder with stock `mlx_vlm.load` gives parameters and outputs bitwise identical to the model the
study evaluated (checked on {len(rel['check_items'])} iBims-1 images). `model.safetensors` SHA-256: `{st['sha256']}`.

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
    cards = {"shallowend-dp2-h-mlx-w8g64": card_mlx("H", "w8g64:enc", "fp16", "shallowend-dp2-h-mlx-w8g64"),
             "shallowend-dp2-l-coreml-lin8": card_coreml("L", "shallowend-dp2-l-coreml-lin8")}
    for name, text in cards.items():
        if "—" in text:
            raise SystemExit(f"{name}: em dash in card")
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "README.md").write_text(text)
        print(f"{name}: {len(text)} chars")


if __name__ == "__main__":
    main()
