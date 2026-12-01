# License notes

Plain-language summary for planning what Shallow End may publish. Not legal advice. Read on 2026-11-30 from
`LICENSE_MODEL` at github.com/apple-aiml-research/ml-depth-pro-2 commit `aa389cb`, byte-identical to the
`LICENSE` file in every `apple/DepthPro2-*` Hugging Face repo, including `apple/DepthPro2-coreml`.

## The three licenses involved

| Component | License | Ours to choose? |
|---|---|---|
| Depth Pro 2 weights (S, B, L, H+, focal), Apple's Core ML packages | Apple Machine Learning Research Model License (`apple-amlr`) | No |
| Depth Pro 2 code (`depth_pro_2` package, `demo/export`) | Apple sample-code license (permissive, keep the notice) | No |
| Shallow End code, configs, results, site | Apache 2.0 | Yes |

Evaluation datasets carry their own licenses (see `configs/datasets.json`).

## Apple Machine Learning Research Model License, clause by clause

**What it covers.** "The model, including but not limited to algorithms, formulas, trained model weights,
parameters, configurations, checkpoints, and any related materials (including documentation)."

**Grant.** A personal, non-exclusive, worldwide, non-transferable, royalty-free, revocable, limited license to
*use, copy, modify, distribute, and create Model Derivatives*, **exclusively for Research Purposes**. Any Model
Derivative we create is limited to Research Purposes too.

**Research Purposes.** "Non-commercial scientific research and academic development activities, such as
experimentation, analysis, testing conducted by You with the sole intent to advance scientific knowledge and
research." Explicitly excluded: "any commercial exploitation, product development or use in any commercial product
or service."

**Model Derivatives.** "Any models or any other artifacts created by modifications, improvements, adaptations,
alterations to the architecture, algorithm or training processes ... or by any retraining, fine-tuning." The text
does not name format conversion or quantization. We treat our converted and quantized packages as Model
Derivatives (they alter the stored weights and, for Core ML, the computation graph), which is the conservative
reading and the one every community port on Hugging Face has taken.

**Redistribution is allowed**, for the model and for derivatives, on four conditions:
1. Give the recipient a copy of the agreement (ship `LICENSE_MODEL` in the repo).
2. Include this exact notice: "Apple Machine Learning Research Model is licensed under the Apple Machine Learning
   Research Model License Agreement."
3. Clearly identify derivatives as derivatives, **disclosing the modifications and changes made**.
4. Do not use Apple's name, trademarks, service marks or logos to endorse or promote the derivatives, or the
   relationship between us and Apple.

**No other rights.** No patent or trademark license.

**Termination.** Apple may terminate if we breach it; we would then have to stop using and delete all copies of
the model and our derivatives.

**Outputs.** Outputs (depth maps) appear only in the disclaimer ("provided AS IS"). Nothing restricts publishing
outputs for research. Our depth-map figures on the site are research outputs.

## What this means for Shallow End

| Plan item | Allowed? | Conditions |
|---|---|---|
| Running the experiments, publishing metrics, charts, per-item results | Yes | Research use. |
| HF results dataset (metrics, configs, manifests; no weights) | Yes | Contains no Model material beyond names and hashes. |
| Depth-map figures and the flicker video on the site and LinkedIn | Yes, as research outputs | Input images must have their own clearance (KITTI yes with attribution; Sintel no, see datasets). |
| Uploading quantized Core ML / MLX packages | **Yes, if all four conditions are met** | `LICENSE_MODEL` in the repo, the exact notice, a card that lists every modification (converter, recipe, compression settings, what was kept at full precision), "research use only", and no Apple branding or implied endorsement. |
| A Hugging Face Space demo | Plausibly yes | Research demo only, non-commercial, same notice and identification. A Space distributes the weights it loads, so the same four conditions apply. |
| Any commercial use (product, paid service, client work) | **No** | Not covered by this license. |

## Points to decide (Shubham)

1. **Non-commercial status.** The license covers only non-commercial research. Please confirm that Shallow End
   under the Alethic Labs name is non-commercial research, with no product, paid service or client work built on
   the weights. If Alethic Labs is a company, the study can still qualify as research, but nothing from it may feed
   a product.
2. **Naming of any weight repos.** Using "Depth Pro 2" descriptively to say what a derivative is based on is
   standard (every community port does it). The license forbids using Apple's marks to *endorse or promote*.
   Proposed: `shubhambaid/shallowend-dp2-<size>-<backend>-<recipe>`, titled "Unofficial ... derived from Apple's
   Depth Pro 2", with no Apple logo and the card stating that Apple does not endorse it.
3. **Release bar.** Even when the license allows a release, the study's rule still applies: only variants that
   beat an existing option (Apple's FP16 Core ML package, or a community port) outside the noise floor.

Nothing is uploaded until you have read this and said yes.

## Apple sample-code license (the `depth_pro_2` code)

Permissive. We may use, reproduce, modify and redistribute it. If we redistribute it unmodified we must keep
Apple's notice; we may not use Apple's name or marks to endorse or promote derived products. Shallow End installs
the package pinned from GitHub rather than vendoring it. Any exporter code we adapt keeps Apple's copyright header,
and the file says what we changed.

## Proposed release (2026-12-01; approved by Shubham on 2026-12-01; upload only what round 2 confirms, any change to this plan goes back to him)

Gate: each weight artifact must be within (or indistinguishable from) the deployment spread on the **full** test
sets in round 2 (`results/summary/phase3_confirm_pairs.csv`), not only on the 50-image floor screening.

| Artifact | What it is | Card must say |
|---|---|---|
| `shubhambaid/shallow-end-results` (dataset) | `results/` as published here: summary CSVs, per-item JSON, provenance; no weights, no images | Apache 2.0 for our files; dataset licenses for the evaluation sets; the exact Apple notice where model names appear |
| `shubhambaid/shallowend-dp2-s-mlx-w8g32` | MLX, Depth Pro 2 S, encoder linear layers at 8 bits in groups of 32 (`mlx.nn.quantize`), on the FP16 port; decoder, head and focal estimator unquantized | the modifications (port: mlx-vlm 0.8.1 at its revision; FP16 cast; which layers are quantized and how), fidelity and GT numbers with their subsets, research use only |
| `shubhambaid/shallowend-dp2-b-mlx-w8g32` | same for B | same |
| `shubhambaid/shallowend-dp2-l-coreml-lin8` | Core ML, Depth Pro 2 L at 480x640 and 352x1216, every model weight int8 linear per channel (coremltools 9.0), from Apple's exporter output (unmodified exporter, pinned commit) | the modifications; **a warning to load it with `CPU_AND_GPU` (or `CPU_ONLY`): on the Neural Engine (`CPU_AND_NE`, and therefore `ALL`) its output is wrong (60% off on our check)**; research use only |

Every weight repo ships: `LICENSE` (Apple's `LICENSE_MODEL`, byte-identical), the exact notice "Apple Machine
Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.", a
"Modifications" section listing every change from Apple's release, "Unofficial; derived from Apple's Depth Pro 2;
not endorsed by Apple", no Apple logos, and "for non-commercial scientific research only".

The mlx-vlm float16 patch (`upstream/mlx-vlm/`) is our own MLX code implementing the idea of Apple's exporter
rescaling (no Apple code copied), so it carries mlx-vlm's license, not Apple's sample-code notice; its description
credits Apple's exporter for the approach.

## Release as approved after round 2 (2026-12-01)

Round 2 changed the plan (S and B MLX w8g32 are outside the spread on iBims-1 on the full test set; H+ and L MLX
w8g64 are within on both). Shubham approved: H+ MLX w8g64 and L Core ML lin8 now; L MLX w8g64 (fp16s, needs the
mlx-vlm float16 patch to reproduce) after PR #2864 is merged; S and B dropped; the results dataset after Phase 4.
Cards are generated from the result files by `shallowend/release_cards.py` (copies in `docs/release/`); the
artifacts are built and verified by `shallowend/release_mlx.py` (reload with stock mlx-vlm, bitwise) and by byte
copies with checksums for Core ML (`results/release/`).

Released 2026-12-01 (public, under Shubham's account, uploaded from the Mac): 
https://huggingface.co/shubhambaid/shallowend-dp2-h-mlx-w8g64 and https://huggingface.co/shubhambaid/shallowend-dp2-l-coreml-lin8.
Checked from the Hub: every file matches the checksums in `results/release/`; the H+ checkpoint loaded from the Hub
with stock mlx_vlm.load gives inverse depth bitwise equal to the local build.
