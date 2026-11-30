# Shallow End lab notebook

Dated log of what ran, where, and what we learned. Newest entries at the bottom.

## 2026-11-30: Phase 0, recon, environment, reference

**Setup.** Repo initialized on the laptop (Linux); experiments run on goosemini (Apple M4 Pro, 12 CPU cores, 16 GPU
cores, 16-core Neural Engine, 24 GB, macOS 27.2 build 26B123, on AC power) through `scripts/remote.sh` (rsync,
tmux, logs in `~/shallowend/logs`, the synced commit in `REVISION`, `-dirty` if code is uncommitted). uv
environment pinned in `uv.lock`: Python 3.12.14, torch 2.15.0, torchvision 0.29.2, coremltools 9.0, timm 1.0.31,
mlx 0.32.5, mlx-vlm 0.8.1, `depth_pro_2` from GitHub at `aa389cb`. `iogpu.wired_limit_mb` is 0 (default).
At the first check, Spotlight and Apple Intelligence indexing were running after a login (load average 5 to 11):
timing runs must record load and wait for a quiet machine.

**Facts verified against the brief.**
- All repos exist and are ungated: `apple/DepthPro2-{S,B,L,H,focal,coreml}`; revisions pinned in `configs/models.json`.
- Weights are FP32 on disk. PyTorch's intended GPU path is **bf16 autocast** for encoder and decoder with the
  head in FP32 ("as trained and evaluated"); CPU defaults to FP32.
- `apple/DepthPro2-coreml` is **not** a set of FP16 image models at arbitrary size: each package is the
  **unbuffered streaming step with a 4-frame window** (`_w4`), FP16, with five 16:9 sizes as functions. Exported
  2026-11-17 with coremltools 9.0 and torch 2.15.0 from an internal commit `90555ca`. So the Core ML side of the
  study uses Apple's exporter (unmodified) at each dataset's size, `-w 1` for images.
- The code release has **no evaluation code**. The paper (Appendix C) gives per-size metric delta1, boundary F1,
  jitter and TAE; our reproduction can only be approximate because the exact frames are not listed.
- The paper does not evaluate on NYU (it excludes Kinect ground truth). Indoor in the paper is iBims, Middlebury,
  Booster, HAMMER.
- Parameter counts by component (`results/env/architecture.json`) match the cards. "Temporal attention" has no
  weights of its own: cross-frame blocks are ordinary ViT blocks run jointly over frames (one third of encoder
  parameters). H+ uses SwiGLU; the others GELU MLPs. The FOV estimator (23.5M) is as big as all of S.

**Prior work** (`docs/PRIOR_WORK.md`). mlx-vlm already ships an MLX port (`mlx_vlm.models.depth_pro_2`, since
2026-11-20); Phase 2 becomes validation plus quantization. Closest prior study: `Petrouil/DepthPro2-L-ONNX`
(ONNX, L only, int8 and GPTQ 4-bit, NYU/KITTI/TUM fidelity, no floor, no Apple hardware). `pratikgx` MLX 4-bit
exists for L and H+ only, justified on one photo.

**License** (`docs/LICENSE_NOTES.md`). Research use only; derivatives may be redistributed with the agreement, the
exact notice, disclosure of modifications, and no Apple endorsement. Waiting for Shubham's read before any upload.

**Datasets.** KITTI depth `val_selection_cropped` (CC BY-NC-SA 3.0) and Sintel depth + complete (MPI research
license: metrics only, no frames on the site) downloading to goosemini. Indoor choice pending (iBims-1 vs NYU).

**Reference reproduction** (`results/phase0-reference/`). Apple's `assets/example.jpg` (1920x1440, no EXIF focal),
S on CPU FP32 through the official API: focal estimated 1566.8 px, depth 7.83 m to 50.35 m (5th to 95th
percentile of finite pixels), 45.75% infinitely far. Two runs in one process are **bitwise identical**. The
official CLI (no device option, runs on MPS at FP32) gives the same focal (1566.83 px) and a median relative depth
difference of 8.9e-7 from our CPU run; it reports 45.9% infinitely far, so a fraction of near-sky pixels may flip
between devices (to be measured as `sky_flip_fraction`).

**Core ML exporter works here.** S at 352x1216, `-w 1`: 4 s, 47.3 MiB, logit divisor 2048 on block 0, residual
divisor 1. Smoke test on one random-noise frame: compiles on all four compute-unit settings without NaNs; warm
median S latency 82 ms CPU_ONLY, 37 ms CPU_AND_GPU, 57 ms CPU_AND_NE, 59 ms ALL. **Surprise to check:** CPU_ONLY's
mean output on that noise frame differs from GPU/ANE by about 20% (0.108 vs 0.129) while GPU and ANE agree. Noise is
out of distribution; the KITTI floor will show whether CPU_ONLY diverges on real images.
