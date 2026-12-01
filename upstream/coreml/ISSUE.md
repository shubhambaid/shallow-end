# Core ML issues (filed 2026-12-01: apple/coremltools#2932 and #2933)

Two reports for apple/coremltools. The first is about the Core ML runtime's kernels, so it may also belong in
Feedback Assistant (Core ML framework); the coremltools tracker is where compression problems are usually raised.
Environment for both: coremltools 9.0, macOS 27.2 (26B123), Mac mini M4 Pro 24 GB, Python 3.12.14.

---

## 1. Weight-compressed model gives unit-dependent results: int8 linear wrong on CPU_AND_NE, 4-bit grouped palettization wrong on CPU_AND_GPU

**Summary.** The same compressed `.mlpackage` gives very different outputs depending on the compute unit. With
8-bit linear weight quantization (`linear_symmetric`, int8, per channel), the output on `CPU_AND_NE` is almost
entirely wrong while `CPU_ONLY` and `CPU_AND_GPU` agree with the uncompressed model to about 2%. With 4-bit
palettization in groups of 16 output channels (`per_grouped_channel`, `group_size=16`), `CPU_AND_GPU` is several
times further off than `CPU_ONLY` and `CPU_AND_NE`, which roughly agree. Uncompressed, the FP16 package agrees across
units to about 3.5% on this input (on real images, `CPU_ONLY` is the least precise, up to 2.3% from FP32, while
`CPU_AND_GPU` and `CPU_AND_NE` stay within 0.5%), so the compressed results are far outside that.

**Model.** Apple's Depth Pro 2, size B (ViT-B/16 DINOv3 encoder, DPT decoder), exported with Apple's own exporter
from [ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2) at commit `aa389cb`, unmodified:

```sh
python -m demo.export stream -m depthpro2-b -s 480x640 -w 1 -o out/
```

At 854x480 with a window of 4, this exporter's output is bitwise identical to the packages Apple publishes
(`apple/DepthPro2-coreml`) for S, B and L, so the bug applies to Apple's released files. All weights named `p_model_*` with at
least 2048 elements are compressed (97 tensors); the RoPE tables are left alone.

**Reproduce.** [`repro.py`](repro.py) needs only coremltools and numpy and uses a synthetic image, with no data:

```sh
python repro.py out/depthpro2-b_480x640_w1.mlpackage lin8
python repro.py out/depthpro2-b_480x640_w1.mlpackage pal4g16
```

**Output** (mean relative difference of the output, inverse depth; full log in [output.txt](output.txt)):

```
== lin8
compute units   FP16 vs FP16 on CPU  compressed vs FP16 on CPU  compressed vs FP16 on same unit
CPU_ONLY                     0.0000                     0.0259                           0.0259
CPU_AND_GPU                  0.0345                     0.0125                           0.0213
CPU_AND_NE                   0.0356                     0.9820                           0.9827
== pal4g16
CPU_ONLY                     0.0000                     0.0913                           0.0913
CPU_AND_GPU                  0.0345                     0.5841                           0.5939
CPU_AND_NE                   0.0356                     0.1187                           0.0803
```

**On real images** (first 10 iBims-1 images, against PyTorch FP32 on CPU): B with int8 linear is 1.08% off on
`CPU_ONLY`, 0.63% on `CPU_AND_GPU` and 66% on `CPU_AND_NE`; on 50 iBims-1 images the `CPU_AND_NE` output is
non-finite. L (ViT-L) with int8 linear: 0.43%, 0.33% and 60%. B with 4-bit grouped palettization: 24% on `CPU_ONLY`,
27% on `CPU_AND_NE`, 347% on `CPU_AND_GPU`; S: 52%, 51% and 311%. 6-bit grouped palettization and 4-bit linear
quantization in blocks of 32 agree across `CPU_AND_GPU` and `CPU_AND_NE`.

**Expected.** A compressed model's error should be about the same on every compute unit, with `CPU_ONLY` (the
compressed file's own error) as the reference, as it is for the uncompressed model and for the other recipes.

**Context.** Found in an open benchmark of Depth Pro 2 on Apple Silicon: https://shallowend.alethic-labs.com
(code and per-image results: https://github.com/shubhambaid/shallow-end).

---

## 2. `get_weights_metadata` raises `AttributeError: 'list' object has no attribute 'val'`

**Summary.** `coremltools.optimize.coreml.get_weights_metadata(model, weight_threshold=2048)` raises on the Depth
Pro 2 B, L and H+ packages (S works):

```
  File ".../coremltools/optimize/coreml/_post_training_quantization.py", line 511, in get_weights_meta_block
    res[op.name] = _get_weight_metadata(op)
  File ".../coremltools/optimize/coreml/_post_training_quantization.py", line 480, in _get_weight_metadata
    if _is_valid_const(v.val, weight_threshold):
AttributeError: 'list' object has no attribute 'val'
```

**Cause.** In these models a const (`cat_to_fp16`) feeds an op that takes a list of Vars as one input.
`_get_weight_metadata` reads each input of each child op as a single Var (`v.val`), so a list-valued input raises.
Iterating over list-valued inputs (or skipping them) fixes it; we work around it by walking the MIL program
ourselves with the same rule (const ndarray, at least `weight_threshold` elements), which matches
`get_weights_metadata` exactly on S (87 names).

**Reproduce.** `python repro.py out/depthpro2-b_480x640_w1.mlpackage metadata` (same package as above).
