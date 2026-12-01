---
license: other
license_name: apple-machine-learning-research-model-license
license_link: LICENSE
base_model: apple/DepthPro2-H
pipeline_tag: depth-estimation
tags:
- depth-estimation
- metric-depth
- depth-pro-2
- mlx
- research-only
---

# Depth Pro 2 H+, MLX, 8-bit encoder (groups of 64)

Unofficial; derived from Apple's Depth Pro 2; not endorsed by Apple. For non-commercial scientific research only.

> **Known problem, not yet fixed: float16 overflow on some inputs.** On 4 of the 12 Sintel scenes checked (synthetic frames, 436 x 1024), this checkpoint returns NaN or inf for part of the image, for single images too: 31 of 115 sampled frames, up to 40% of the pixels. In video, 5 of 12 scenes are affected. On the study's test sets (iBims-1 and KITTI, 300 images) every output was finite, which is why the full-test-set check did not catch it. Casting the decoder to float32 after loading (`model.decoder.set_dtype(mx.float32)`) leaves 1 scene (3 frames) affected; the rest of the overflow happens earlier in the network. Check `mx.isfinite` on the output, and use Apple's float32 weights where it fails. In the study's video runs only H+ in MLX float16 shows this: S, B and L, and every PyTorch and Core ML path, stayed finite on all scenes.

Apple's Depth Pro 2 H+ for [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) on Apple Silicon, with
every linear layer of the encoder's transformer blocks quantized to 8 bits (160 layers,
affine, groups of 64) and the rest at float16. Of the 6 H+ recipes the Shallow End study checked on the full test sets (Core ML and MLX, 4 to 8 bits), it is the only one within the deployment spread on both.

## Use

```python
from mlx_vlm import load
from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor, read_image

model, processor = load("shubhambaid/shallowend-dp2-h-mlx-w8g64")
predictor = DepthPro2Predictor(model, processor)
result = predictor.infer(read_image("image.jpg"))
depth_m = result["depth"]
```

The weights are already float16 and quantized: do not call `model.to_float16()` on top.

**Video.** In released mlx-vlm, float16 video averages the frames' prefix tokens in float16, and for
H+ that sum overflows (already over 4 frames), so every output is NaN; the fix is
[mlx-vlm PR #2864](https://github.com/Neywa-Labs/mlx-vlm/pull/2864). The overflow described above also affects video.

## Results

Fidelity to Apple's PyTorch model at FP32, full test sets:

| Test set | Images | Mean difference from FP32 | Upper 95% bound | Deployment spread | Verdict |
| --- | --- | --- | --- | --- | --- |
| iBims-1 (indoor) | 100 | 0.095% | 0.106% | 0.161% | within deployment spread |
| KITTI Eigen (outdoor) | 200 | 0.119% | 0.125% | 0.270% | within deployment spread |

Accuracy against ground truth:

| Test set | Model | delta1 | AbsRel |
| --- | --- | --- | --- |
| iBims-1 | Apple's PyTorch model, FP32 | 0.9443 | 0.0853 |
| iBims-1 | the same port, float16, unquantized | 0.9443 | 0.0853 |
| iBims-1 | **this model** | 0.9442 | 0.0855 |
| KITTI | Apple's PyTorch model, FP32 | 0.9774 | 0.0575 |
| KITTI | the same port, float16, unquantized | 0.9775 | 0.0574 |
| KITTI | **this model** | 0.9775 | 0.0574 |

Size and speed (one 640x480 frame, Mac mini M4 Pro, 24 GB, MLX on the GPU): the weights take
0.94 GiB, against 1.67 GiB unquantized. Median latency
531 ms, against 490 ms for the unquantized float16 port, and the peak process
memory in the same benchmark was not lower (8.36 GiB against
7.48 GiB). What 8 bits buys here is a smaller download and smaller weights, not speed.

## Modifications from Apple's release

- Converted from Apple's PyTorch checkpoint (`apple/DepthPro2-H`) and focal estimator (`apple/DepthPro2-focal`)
  to the mlx-vlm Depth Pro 2 port, in the layout of the converted mlx-vlm checkpoints (focal estimator bundled).
- Encoder, reassemble, decoder and the focal estimator's trunk cast to float16; the inverse-depth head and the focal
  head kept at float32.
- Every `Linear` in the encoder's transformer blocks quantized with `mlx.nn.quantize` (8 bits, group size
  64, affine). Nothing else is quantized.
- No retraining, no change to the architecture.

Reloading this folder with stock `mlx_vlm.load` gives parameters and outputs bitwise identical to the model the
study evaluated (checked on 3 iBims-1 images). `model.safetensors` SHA-256: `325f6f9339c5670a3cc4cdd99596c8b1b082fcce2a7597f3782827dfeed6d3ce`.

## License and terms

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

The weights are Apple's Depth Pro 2 H+ weights, modified as listed above, and remain under the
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

Study, method and all results: https://shallowend.alethic-labs.com. Code and per-image results: https://github.com/shubhambaid/shallow-end.
