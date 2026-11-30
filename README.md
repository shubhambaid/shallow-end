# Shallow End

**How far can Apple's Depth Pro 2 be shrunk and sped up on Apple Silicon before it loses metric accuracy and
frame-to-frame stability?**

An open study by Shubham Baid (Alethic Labs), run end to end on a Mac mini (Apple M4 Pro, 24 GB). It compares
PyTorch (CPU, MPS), Core ML (CPU, GPU, Neural Engine) and MLX, across the four Depth Pro 2 sizes (S, B, L, H+) and
a range of compression recipes, against a measured noise floor.

> **Status: work in progress (Phase 0, noise floor).** No findings are claimed yet. Every number that appears
> here or on the site will come from a result file in `results/`, produced by a script in this repo at a recorded
> commit. Site: shallowend.alethic-labs.com (coming).

Previous study: [LoopTax](https://github.com/shubhambaid/loop-tax) ([looptax.alethic-labs.com](https://looptax.alethic-labs.com)).

## Questions

1. **Backends at full precision:** PyTorch (MPS), Core ML (CPU only, CPU+GPU, CPU+ANE, all) and MLX: latency, peak
   memory and fidelity to the reference, per model size.
2. **Quantization:** how far can each size be compressed (Core ML FP16, 8-bit, 6/4-bit palettization, W8A8; MLX
   8/6/4-bit) before metric accuracy, edge sharpness and focal-length estimates degrade beyond the noise floor?
   Which components are sensitive?
3. **Video:** does compression hurt temporal stability (flicker) more than per-frame accuracy? Is a smaller model
   at higher precision better than a larger model at lower precision, at equal latency or size?
4. **Practical answer:** which size, backend and precision gives the best accuracy per millisecond and per MB?

## Method in one paragraph

The reference is the official PyTorch model in FP32 on the CPU (bitwise repeatable). Before any variant is ranked,
the noise floor is measured: the same weights through other devices, dtypes, repeats and Apple's own Core ML FP16
export. Differences inside the floor are reported as "not distinguishable". Accuracy is measured against ground
truth on KITTI (outdoor), iBims-1 (indoor) and Sintel (synthetic video), fidelity against the reference on the
same inputs, edge agreement with Depth Pro's boundary metric, temporal stability with flow-warped jitter, and
uncertainty with paired bootstrap intervals over items. Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/PRIOR_WORK.md`](docs/PRIOR_WORK.md), [`notebook/LAB_NOTEBOOK.md`](notebook/LAB_NOTEBOOK.md).

## Layout

```
shallowend/   runners, metrics, Core ML export (Apple's exporter), comparisons, provenance
scripts/      downloads (pinned, hashed), remote runner for the Mac, queues
configs/      pinned model revisions, datasets, clips, fixed evaluation splits
results/      small JSON/CSV only: one file per run, each with commit, versions, machine and per-item values
notebook/     dated lab notebook
docs/         architecture, prior work, license notes
tests/        metric tests (boundary F1 checked against Depth Pro's own implementation)
```

## Reproduce

Requires an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/). On the Mac:

```bash
uv sync --frozen --extra mac          # torch 2.15.0, coremltools 9.0, mlx 0.32.5, depth_pro_2 @ aa389cb
python scripts/download_models.py     # pinned weights, sha256 recorded
python -I scripts/download_data.py kitti_val_selection ibims1 sintel_depth sintel_complete
python -m shallowend.datasets         # fixed splits
python -m shallowend.floor S --dataset ibims
```

The `Makefile` drives the same steps from another machine over ssh (`scripts/remote.sh`, address in an untracked
`.remote` file or `$SHALLOWEND_REMOTE`).

## Licenses

- **This repository's code:** Apache 2.0 ([`LICENSE`](LICENSE)).
- **Depth Pro 2 weights:** Apple Machine Learning Research Model License, research use only. This repo contains no
  weights. "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model
  License Agreement." Summary in [`docs/LICENSE_NOTES.md`](docs/LICENSE_NOTES.md). This is independent work; Apple
  does not endorse it.
- **Depth Pro 2 code:** installed from [apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2)
  at a pinned commit, not vendored. `tests/third_party/` holds one file from apple/ml-depth-pro with its license.
- **Data** (not in this repo): KITTI (CC BY-NC-SA 3.0), iBims-1 (CC BY 4.0), MPI Sintel (research license; metrics
  only, no Sintel imagery is published). Video clips from Wikimedia Commons (CC0, public domain, CC BY 3.0), listed
  with authors in `configs/clips.json` and `results/env/clips_manifest.json`.
