# Prior work (checked 2026-11-30, ten days after release)

Depth Pro 2 was released on 2026-11-19/20. By 2026-11-30, the Hugging Face search `DepthPro2` and GitHub searches
for `depth_pro_2`, `DepthPro2 mlx` and `depthpro2 coreml` returned the items below. Download counts are as
reported by the HF API that day.

## Official (Apple)

| Item | What it is | Relevance |
|---|---|---|
| `apple/DepthPro2-{S,B,L,H}`, `apple/DepthPro2-focal` | FP32 safetensors + `config.json` (`fov: false`); the same weights are on Apple's CDN as `.pt` files that `depth_pro_2.PRESETS` loads by default | Our source weights. |
| `apple/DepthPro2-coreml` | FP16 Core ML packages, one per size, **unbuffered streaming step with a 4-frame window** (`_w4`), five input sizes per package as functions `res_<W>x<H>` (854x480 default, 640x360, 896x512, 1138x640, 1280x720); FOV package fixed at 896x512, FP32 compute. Spec metadata: coremltools 9.0, `torch==2.15.0`, converted 2026-11-17 from internal commit `90555ca` (FOV: `90555ca-dirty`). | Apple's own Apple-Silicon deployment, and the baseline that any compressed package must beat. Note that it is **not** an FP16 image model at dataset resolution: matching it on GT benchmarks needs our own export at those sizes with Apple's exporter. |
| `demo/README.md` in the code repo | Median GPU latency of the Core ML packages on an **M4 Max** MacBook Pro for `-w 1` and `-w 4`, five sizes, all four models | External sanity check for our M4 Pro timings (expect slower: 16 vs 40 GPU cores). |
| Paper, arXiv 2611.26603, Appendix C | Per-size metric δ1, boundary F1, jitter and TAE on public benchmarks; B200 bf16 runtimes | Targets for a reproduction check of our evaluation code. |

## Community MLX ports

| Item | What it is | Relevance |
|---|---|---|
| **`mlx-vlm` `mlx_vlm.models.depth_pro_2`** (merged 2026-11-20, PR #2777, released in mlx-vlm 0.8.0/0.8.1; repo now Neywa-Labs/mlx-vlm), weights `nativ-community/DepthPro2-{S,B,L,H}` | MLX port with photo, video and live-stream predictors; conv kernels repacked, Apple's FP32 weights preserved, focal estimator bundled | **Phase 2 starts here** instead of a new port: validate it tensor by tensor against PyTorch, then quantize it with `mlx.nn.quantize`. |
| `pratikgx/Depth-Pro-2-MLX-4bit` (0 downloads) | 4-bit affine (group 64) encoder linears for **L and H+ only**, decoder BF16, head FP32, FOV unquantized, built on a separate `depth_pro_2_mlx` 0.1.0 port. Inclusion bar: inverse-depth Pearson r >= 0.999 vs PyTorch MPS BF16 on Apple's single example photo. S and B 4-bit failed the bar (r 0.995 and 0.997). | Existing 4-bit MLX option to compare against at matched size. Its evidence is one photo with no GT and no noise floor; our sweep can test the claim on benchmarks. |
| `mnmly/mlx-swift-DepthPro2` | mlx-swift port | Not used (Swift runtime); listed for completeness. |

## Community quantization and export studies (not Apple Silicon)

| Item | What it is | Relevance |
|---|---|---|
| **`Petrouil/DepthPro2-L-ONNX`** (`BENCHMARKS.md`) | L only, ONNX: fp32, fp16/bf16 storage, int8 group-32, GPTQ 4-bit with 8-bit exceptions, 4-frame clip int8. Fidelity vs fp32 on 300 NYUv2 val images (focal fitted once on fp32), KITTI val_selection 150 images, TUM RGB-D flicker (96 frames), COCO 24 images. Finds full FP16 compute overflows (a prefix token reaches about 1.3e5), int8 costs 0.0019 AbsRel_inv, 4-bit mixed 0.0108, flicker changes 0.99-1.02x. Clip mode shifts scale 2-5% vs single frame. | The closest prior study. Different runtime (ONNX Runtime, fp32 compute), one size, no noise floor, no latency on Apple hardware. We compare our fidelity numbers with theirs where the protocol overlaps (KITTI val_selection) and cite it. |
| `christianengel/DepthPro2-{S,B,focal}-ONNX` | ONNX fp32/fp16/int8, focal-free, stream4 and clip4 graphs, TensorRT script | Not Apple Silicon. |
| `cansik/depthpro2-onnx` | S dynamic ONNX fp32/fp16/int8 (MatMulNBits); fidelity on one photo: int8 0.30% median depth difference | Single-image evidence only. |
| `Petrouil/DepthPro2-H-ONNX`, `nnn112358/depthpro2-onnxruntime` | ONNX exports | Not used. |
| `byoussef/DepthPro2-litert` | LiteRT/WebGPU, 480x854, single and w4 | Not Apple Silicon native. |
| `APLUX-Pandora/DepthPro2-S` | Qualcomm QNN FP16 | Not relevant. |
| `changh95/DepthPro2` | Tenstorrent p150 serving | Not relevant. |
| `JiauZhang/depth-pro-2-*`, `lc700x/DepthPro2` | Weight mirrors / alternative formats | Not used. |
| `Khailx0207/DepthPro2-coreml` | Mirror of Apple's Core ML packages (same card) | Not used. |
| `omerssid/depth-pro-2-trt` | TensorRT C++ / ROS 2 | Not relevant. |

## What this changes in the plan

1. **Phase 2 is validation, not a port.** The mlx-vlm port exists and is maintained upstream. We validate it
   tensor by tensor and end to end against PyTorch FP32, then use MLX's own quantization. If it fails validation,
   we document why, and fall back to fixing it (time-boxed) or dropping MLX.
2. **Core ML baseline is Apple's exporter, not Apple's files at dataset sizes.** Apple's packages exist only at five
   16:9 sizes and in streaming w4 mode. For GT benchmarks we export single-image (`-w 1`) packages at each dataset's
   resolution with Apple's unmodified exporter, and we check that our export reproduces Apple's released package
   at 854x480 (same weights, same outputs).
3. **Nobody has measured compression on Apple's compute units** (CPU, GPU, Neural Engine) or against a noise floor.
   That is the gap Shallow End fills.
