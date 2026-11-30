# Depth Pro 2 architecture (as released)

Read from the official code at `aa389cb` (`src/depth_pro_2/`, `demo/export/`), the model cards, and the paper
(arXiv 2611.26603). Parameter counts are computed from the module tree by `shallowend/inspect_model.py`
(`results/env/architecture.json`) and match the cards (24M, 97M, 334M, 872M; focal 23.5M).

## Pipeline

```
RGB uint8 (H, W, 3) -> normalize (ImageNet mean/std) -> pad right/bottom (replicate) to a multiple of 32
  -> MultiViewEncoder (DINOv3 ViT, patch 16, RoPE)  -> 4 tapped blocks -> reassemble to a 4-level pyramid
  -> DPTDecoder (4 fusion stages, 1/2 resolution)   -> head (conv, 2x deconv, conv, ReLU) -> inverse depth >= 0
  -> crop the padding off
depth [m] = f_px / (W * inverse_depth)     (inverse depth is normalized by the focal length)
f_px: given (EXIF / intrinsics) or from the separate FOV estimator (DINOv3 ViT-S/16 + 2-block attention head)
```

The network runs at the input's **native resolution** (no resize). Patch size 16, padding to a multiple of 32, so
480x640 is 30x40 = 1200 tokens, 352x1216 is 22x76 = 1672 tokens, 436x1024 pads to 448x1024 = 28x64 = 1792 tokens.

## Sizes

| | S | B | L | H+ |
|---|---:|---:|---:|---:|
| Backbone (timm preset) | `vit_small_patch16_dinov3` | `vit_base_patch16_dinov3` | `vit_large_patch16_dinov3.lvd1689m` | `vit_huge_plus_patch16_dinov3` |
| Width / blocks / heads | 384 / 12 / 6 | 768 / 12 / 12 | 1024 / 24 / 16 | 1280 / 32 / 20 |
| MLP | GELU MLP | GELU MLP | GELU MLP | SwiGLU |
| Prefix tokens (cls + registers) | 5 | 5 | 5 | 5 |
| Tapped blocks (0-based) | 2, 5, 8, 11 | 2, 5, 8, 11 | 5, 11, 17, 23 | 7, 15, 23, 31 |
| Cross-frame blocks | 5, 7, 9, 11 | 5, 7, 9, 11 | 9, 11, ..., 23 (8) | 11, 13, ..., 31 (11) |
| Pyramid channels | 48, 96, 192, 384 | 96, 192, 384, 768 | 256, 512, 1024, 1024 | 256, 512, 1024, 1024 |
| Decoder channels | 64 | 128 | 256 | 256 |
| **Parameters (M)** | | | | |
| patch embed + tokens | 0.30 | 0.59 | 0.79 | 0.99 |
| within-frame blocks | 14.19 | 56.70 | 201.52 | 550.93 |
| cross-frame blocks | 7.10 | 28.35 | 100.76 | 288.58 |
| reassemble | 1.68 | 6.71 | 14.42 | 15.14 |
| decoder | 1.01 | 4.05 | 16.06 | 16.06 |
| head | 0.03 | 0.11 | 0.40 | 0.40 |
| **depth model total** | **24.31** | **96.51** | **333.96** | **872.11** |
| FOV estimator (shared) | 23.46 | 23.46 | 23.46 | 23.46 |

The FOV estimator is as large as the whole S model. For S, a focal-free deployment (known intrinsics) halves the
weights; this matters for "accuracy per MB".

## Encoder: within-frame and cross-frame attention

`MultiViewEncoder.encode` runs the DINOv3 blocks in order. For frames `(T, 3, H, W)`:

- **Within-frame blocks** run per frame: tokens `(T, 5 + N, C)`.
- **Cross-frame blocks** (`cross_frame_attention`) run the **same timm block** jointly over all frames: the patch
  tokens of all T frames are concatenated into one sequence `(1, T*N, C)`, prefixed by the **mean over frames** of
  the 5 prefix tokens. RoPE is repeated per frame (spatial positions only, no temporal position embedding). After
  the block, each frame keeps its *own* input prefix tokens and gets back its slice of patch tokens.
- There are **no extra temporal parameters**. "Temporal attention" is a scheduling choice for ordinary blocks, so
  quantizing "temporal attention" in Phase 3 means quantizing the weights of the blocks listed as cross-frame. With
  T = 1 these blocks are ordinary single-frame blocks, so the cross-frame weights also affect single images.
- The FOV estimator was trained with cross-frame blocks 5, 7, 9, 11 too; at inference it runs frames independently
  and, in those blocks, keeps each frame's input prefix tokens.

## Decoder and head

DPT style. `reassemble` maps the 4 tapped token grids (1/16) to 1/4, 1/8, 1/16 and 1/32 with 1x1 convs plus
transposed or strided convs. `DPTDecoder` fuses from coarse to fine (3x3 convs, residual blocks, 2x transposed-conv
upsampling) to 1/2 resolution. The head upsamples to full resolution and ends in ReLU, giving non-negative
focal-normalized inverse depth. Each frame is decoded separately.

## Precision as released

- **PyTorch:** `precision` is an **autocast** dtype for the encoder and decoder; the head and FOV head run in FP32.
  Default: **bf16 autocast on CUDA and MPS ("as trained and evaluated")**, FP32 without autocast on CPU. The README
  notes fp16 autocast is closer to FP32 than bf16. Weights on disk are FP32.
- **FP16 overflow:** DINOv3 residual streams contain very large values (a prefix token reaches about 1.3e5 in L
  according to Petrouil's ONNX notes; FP16's maximum is 65504). Apple's Core ML exporter handles this by dividing
  the residual stream by a power of two (`fit_fp16`, writers and norm epsilons rescaled, exact in real arithmetic)
  and by dividing large attention logits (`fit_attention_fp16`), fitted on 2 panning frames of the example photo.
  Apple's S package records `fp16_residual_divisor = 1.0` and logit divisors `0:2048, 5:1, 7:1, 9:1, 11:1` (block 0
  needs a 2048x logit divisor). Any Core ML variant we build inherits this; any FP16 path that skips it may overflow.

## Video modes (PyTorch)

- **`infer(clip)`**: one forward pass over `(T, 3, H, W)`; frames attend to each other, one focal for the clip.
- **Buffered** (`infer_video`, default): clips of N = 16 frames overlapping by K = 4, overlaps cross-faded with a
  linear ramp (no scale fit). Each frame also sees later frames. Throughput = (N - K) / time per clip.
- **Unbuffered** (`stream(mode="unbuffered")`): one frame per step, cross-frame blocks attend over a FIFO
  `KVCache` of the last C = 16 frames' keys and values, plus the pooled prefix of the visible frames. Latency = one
  step. Paper: on par with buffered in quality (Table 22).
- **Focal for video:** median FOV estimate over the first window, then fixed.

## Core ML packages as released (`apple/DepthPro2-coreml`)

- Exported with Apple's `demo/export` (`torch.export` -> coremltools 9.0, iOS18 target, FP16 compute and weights,
  `torch==2.15.0`) as the **unbuffered streaming step** `CausalStep`: input `frame` (1, 3, H, W) float16 in [0, 1]
  (normalization inside the model), output `inverse_depth` (1, H, W) float16, **window 4**, caches as Core ML
  **state** (`keys_i`, `values_i`, `prefixes_i` per cross-frame block, `filled`), empty slots masked with a -3e4 logit.
- Multi-function package per size: `res_854x480` (default), `res_640x360`, `res_896x512`, `res_1138x640`,
  `res_1280x720`. Sizes on disk: S 51 MB, B 188 MB, L 891 MB, H+ 1.6 GB, FOV 91 MB.
- `-w 1` exports a single-image model (no state). The exporter takes any `HxW`; one size per function.
- FOV package: 896x512 only (16:9), FP32 compute, outputs (hfov, vfov) degrees.
- Apple's timings (M4 Max, GPU, median ms, w1): S 17, B 44, L 137, H+ 303 at 854x480.

## Implications for Shallow End

1. **Reference:** PyTorch FP32 on CPU (no autocast) is the most deterministic path; bf16 autocast on MPS is the
   intended deployment dtype. The floor measures the gap between them.
2. **Core ML at dataset resolution** requires our own exports (Apple's exporter, unmodified) at each benchmark
   size, `-w 1` for images and `-w C` for video. We confirm our export matches Apple's package at 854x480.
3. **Component groups for sensitivity:** patch embed, within-frame blocks, cross-frame blocks, reassemble, decoder,
   head, FOV. Encoder linears hold over 90% of parameters; convs (reassemble, decoder, head) are a few percent.
4. **Memory:** cross-frame attention is quadratic in T x N. On 24 GB, H+ video at the default window will need a
   smaller window or resolution; we record what fits instead of guessing.
