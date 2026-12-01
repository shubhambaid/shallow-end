# mlx-vlm PR (opened 2026-12-01: https://github.com/Neywa-Labs/mlx-vlm/pull/2864; the repo moved from Blaizzy to Neywa-Labs)

Patch: [0001-depth_pro_2-float16-without-overflow-for-L-and-H-res.patch](0001-depth_pro_2-float16-without-overflow-for-L-and-H-res.patch),
against `c745aa7` (main, 2026-12-01). Apply with `git am`.

**Title:** depth_pro_2: float16 without overflow for L and H+ (residual-stream divisor)

**Body:**

Casting the Depth Pro 2 L encoder to float16 (`set_dtype(mx.float16)`) returns NaN for every pixel: the residual
stream of the DINOv3 ViT-L trunk exceeds float16's maximum (65504) in its first blocks. On iBims-1 images its float32
peak entering a block norm is about 131,000. H+ peaks near 39,000 and S and B stay far below, so they work.

This adds `Model.to_float16()`, which first divides the encoder's residual stream by a power of two and then casts
the encoder and decoder (the head keeps its dtype). The division is exact in real arithmetic:

- everything that writes the stream is divided: the patch embedding, the prefix tokens, and each block's attention
  and MLP output projections;
- each block's LayerNorm epsilon is divided by `divisor**2` (LayerNorm is otherwise invariant to its input's scale);
- the reassemble projections, which read the raw stream at the feature taps, are multiplied back.

It is the same rescaling Apple's Core ML exporter applies before converting to float16 (`demo/export/fp16.py` in
apple-aiml-research/ml-depth-pro-2); this is an independent MLX implementation. The default divisors are the ones
recorded in the metadata of Apple's released Core ML packages (`depthpro2.fp16_residual_divisor`): 16 for L, 4 for
H+, none for S and B. A different divisor can be passed.

`set_dtype` itself is unchanged, so existing code behaves as before; the README gains a short Float16 section.

**Tests** (`mlx_vlm/tests/test_extraction_models.py`, all 8 `depth_pro_2` tests pass on an M4 Pro, macOS 27.2,
MLX 0.32.5):

- `test_depth_pro_2_residual_division_is_exact`: float32 output with and without a divisor of 16 agrees to
  `rtol=1e-4, atol=1e-8` (with nonzero layer scales and prefix tokens). Without the reassemble correction the
  difference is of the order of the output itself, so the test catches an incomplete rescaling.
- `test_depth_pro_2_to_float16_uses_the_backbone_divisor`: dtype of encoder and head, the default divisor, and a
  second call raises.

**Measured on Apple's weights** (inverse depth against PyTorch float32 on CPU, mean relative difference):

| | plain float16 | `to_float16()` |
| --- | --- | --- |
| L, first 5 iBims-1 images, divisor 16 | NaN on every image | 0.018% to 0.051% |

The same rescaling with a divisor fitted on other images (8 for L, 4 for H+), on 50 iBims-1 and 50 KITTI images:
L 0.029% and 0.042%, H+ 0.024% and 0.037%; for comparison, bfloat16 is 0.45% (L, iBims-1). Per-image results:
https://github.com/shubhambaid/shallow-end (results/phase2-mlx-fp16s).

## Proposed update (2026-12-01, not pushed; waiting for Shubham's yes)

Second commit, [0002-depth_pro_2-average-cross-frame-prefix-tokens-in-float32.patch](0002-depth_pro_2-average-cross-frame-prefix-tokens-in-float32.patch). Comment to post with it:

> Follow-up: with this branch, `to_float16()` still returned NaN for video at the default settings (buffered, window 16). The cause is separate from the residual stream: before each cross-frame block the encoder averages the frames' prefix tokens (CLS and registers) with `prefix.mean(axis=0)` in the model's dtype, and the unbuffered cache does the same over its ring. Those tokens carry the stream's largest activations (about 13,600 for B, before any divisor), so the float16 sum over 16 frames overflows although every token is in range; plain float16 B gave NaN for every pixel of every frame at the default video settings. The second commit takes both means in float32 and casts back (float32 models are unchanged) and adds `test_depth_pro_2_float16_prefix_pooling_does_not_overflow`, which fails without the change. All 9 `depth_pro_2` tests pass. On Apple's weights, 16 frames of a public street clip at the default video settings: B 0.059% and L 0.053% mean relative difference from float32, no non-finite values.
