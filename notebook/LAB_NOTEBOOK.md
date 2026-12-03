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

## 2026-11-30 (later): decisions, iBims, clips, first floor numbers

**Decisions (Shubham, 2026-11-30).** Indoor: iBims-1, plus about 300 NYU images later for comparability with
Petrouil. Real video: freely licensed clips that can be posted publicly. License: the study is non-commercial
(posting on LinkedIn and experimenting in public, nothing else); weight-repo naming as proposed in
`docs/LICENSE_NOTES.md`. sudo on goosemini approved for the wired-memory limit and powermetrics (needs a password
over ssh, so Shubham runs it). Runs over 2 h may go overnight.

**iBims-1** (CC BY 4.0, so usable on the site with attribution): `ibims1_core_mat.zip` via the publisher's public
rsync, sha512 matches the publisher's list. 100 images, 640x480, valid mask = depth > 0, not invalid, not
transparent (99.9% of pixels on `corridor_01`).

**Clips** (`configs/clips.json`, Wikimedia Commons). Camera stillness probed by phase correlation against the first
frame over 300 frames: Yonge-Dundas crosswalk (CC0) 0 px, parking-lot security camera (public domain) 0 px,
roundabout (CC0) 1 px at 256 px width (rejected). Fixed-camera clip: the crosswalk. Walk: "Stegna, Poland" (CC BY
3.0). Drive: "Dashcam Recording (urban)" (CC0). Frames processed at 854x480, the default size of Apple's Core ML
packages, so Apple's released `w4` packages run on them unchanged.

**Provenance fix.** `remote.sh run` used to execute in the same `repo/` that later syncs overwrite, so a queue
running during a sync picked up a new `REVISION` (and once a `-dirty` stamp from an untracked file). Jobs now run
from an immutable snapshot (`~/shallowend/snap/<name>`); results and generated splits go to the shared checkout.
The first S/iBims floor (mixed stamps) was deleted and is being rerun inside the Phase 0 queue.

**Metric fix.** Apple's SI boundary F1 gives 0.963, not 1, for bitwise-identical maps (a direction or threshold
with no edges contributes zero recall). It stays as the GT metric (paper-comparable); fidelity now uses a pooled
edge F1 that is exactly 1 for identical maps.

**First floor look (S, iBims, 50 images; superseded by the clean rerun, numbers to be confirmed).**
- Every repeat in a new process is bitwise identical (CPU FP32, MPS bf16, Core ML GPU): run-to-run noise is zero.
- CPU vs MPS at FP32: inverse-depth AbsRel 1e-6.
- Against CPU FP32: MPS fp16 autocast 0.06%, Core ML FP16 GPU 0.08%, Core ML ANE 0.16%, MPS bf16 autocast
  (Apple's default) 0.35% (GT delta1 -0.31 pt), **Core ML FP16 CPU_ONLY 0.60%** (only 80% of pixels within 1%,
  GT delta1 -0.61 pt). The CPU_ONLY outlier seen on a noise frame holds on real images. To check on KITTI and other
  sizes before writing it up.
- S on this subset: metric delta1 76.2% (GT focal) and 72.3% (predicted focal); the paper reports 78.2% and 74.1% on
  all 100 images.

**Running overnight** (`q_phase0`, snapshot `b638d46`, about 5 to 6 h): floors for S, B, L, H+ on iBims and KITTI
(Core ML exports at 480x640 and 352x1216 for every size), CDN vs HF weight check, H+ reference example.

**Incident (2026-11-30 20:31 local).** Restarting a stalled H+ download with `pkill -f download_models.py` killed
the whole tmux server on goosemini: the server process keeps the command line of the first session it was started
with (the original `dl_models` job), so the pattern matched it. All jobs were resumable and were relaunched from
snapshot `0a5c8b6`; no results were lost (the queue had not started a config yet). Rule: stop jobs with
`tmux kill-session -t NAME` only, never `pkill -f`. The H+ CDN file finished (resumable curl with a stall timeout
replaced `urlretrieve`, which had hung with no timeout).

**Published.** github.com/shubhambaid/shallow-end, public, from commit `f3492b3`. History was not rewritten: result
files record the commits that produced them. Older commits contain the Mac's tailnet address and macOS temp paths
in CLI output; both were removed from the current tree (`.remote` file, `scrub()` in `write_result`).

## 2026-11-30 (night): auto-recovery, bugs found and fixed, Phases 1 to 3 prepared

**Unattended running.** Shubham asked for the work to continue overnight and survive failures. `scripts/jobs.sh` is a
supervisor driven by a user LaunchAgent (`com.alethiclabs.shallowend.supervisor`, at login and every 5 min): every
`remote.sh run` job is registered (command, snapshot, attempts, done marker) and relaunched if it is unfinished and
its tmux session is gone; failing jobs retry up to 6 times, then show GAVE_UP in `remote.sh status`. Jobs run under
`caffeinate -is`. Tested: a killed job is relaunched as attempt 2; after `tmux kill-server` (what a reboot does to
jobs) launchd alone relaunched all jobs, and they outlived the launchd process. Every step is resumable (results
skip, downloads resume, Core ML exports are atomic), so relaunches continue rather than restart. Limits: the Mac
restarts after a power cut (`autorestart 1`), but FileVault holds the boot until someone logs in.

**Bugs found and fixed tonight.**
1. KITTI loader: the GT path replaced both `_image_` in the file name, so every KITTI floor config for S and B
   failed while the queue carried on. Fixed; a dataset self-test (`python -m shallowend.datasets --check`) now gates
   every queue, failed steps make a queue exit non-zero (the supervisor retries), and later phases also start when
   an earlier one gives up.
2. GT metrics: infinite depth (sky predicted on a LiDAR point) was replaced by 1e6 m, which pushed S's KITTI RMSE to
   110 m. Predictions are now clipped to each dataset's evaluation range (KITTI 80 m, iBims 50 m, Sintel 1000 m), as
   in the paper. All floor results were deleted and are being regenerated at one commit (`305e0b7`).
3. mlx-vlm 0.8.1 bug: `FOVHead` casts its input to `self.proj.weight.dtype`, which is uint32 once `proj` is
   quantized, silently truncating features: 8-bit quantization of the FOV moved the focal by 4 to 13%. The same
   quantization applied independently in PyTorch (fake-quant of Apple's module) moves it under 1%. We keep the FOV
   head in FP32 (2.1M parameters); with that, MLX 8-bit matches PyTorch (within 0.3%). Worth reporting upstream
   (public action, Shubham's call).
4. Apple's Core ML package from the HF cache fails to compile ("weight.bin doesn't exist"): the cache stores files as
   symlinks. We copy it without symlinks first.

**Phase 0 checks done.** Our export of S (Apple's exporter, public commit) at 854x480 w4 is **bitwise identical** to
Apple's released `depthpro2-s_w4.mlpackage` (`res_854x480`) on 6 consecutive frames, with the same FP16 divisors. So
Core ML results here apply to Apple's own packages. The queue repeats this for B, L, H+.

**Phase 2 early.** The mlx-vlm port matches PyTorch CPU FP32 for S block by block (worst block relative max error
1.6e-5, block 0) and end to end (inverse-depth AbsRel 1.1e-6, focal 6e-7) on one iBims and one KITTI image. No new
port is needed. MLX quantization covers Linear layers only (encoder blocks and FOV trunk); convs stay unquantized.

**Early signals (one image each, S; to be measured properly, not findings).** MLX: bf16 0.29%, fp16 0.03%, 8-bit
group 64 encoder 0.12%, 4-bit group 64 encoder 7.3% (edge F1 0.42), mxfp4 20.6%. Core ML vs its FP16 package: int8
per-channel 0.75%, int4 per-block-32 encoder 16%, 4-bit palettized cross-frame blocks 14%, **W8A8 50% (edge F1
0.006)**: activation quantization destroys the model, plausibly DINOv3's outlier activations. Compute plan for S at
480x640: CPU_AND_NE puts all 580 ops on the Neural Engine; ALL moves 42 small ops (9% of cost) to the GPU.

**Decisions taken (obvious, logged).** Full-split references run on MPS FP32 (floor pair a: equal to CPU FP32 within
about 1e-6 for S; checked for L and H+ in the floor before relying on it). Core ML CPU_ONLY is evaluated on full
splits for S and B only. Latency runs last, alone, behind a quiet-machine gate (load and busy-process check).
Calibration for W8A8 uses frames of the public clips, disjoint from every evaluation set.

**Queues (supervised, chained).** `q_phase0` floors (all sizes, iBims and KITTI) -> `q_phase1` Apple package check,
exports at 480x640 / 352x1216 / 436x1024 / 480x854, full-split accuracy per backend, compute plans, latency ->
`q_phase2` MLX validation, MLX precisions on the floor sets, MLX latency. Phase 3 (compression sweep) next.

**Finding: Core ML CPU_ONLY drift is FP16 arithmetic on the CPU backend** (`results/phase1-diagnostics/`, 10 floor
items each). The same single-image step exported with compute precision FLOAT32 (Apple's `CausalStep` and exporter
helpers, nothing else changed) matches torch CPU FP32 to about 1e-6 on both CPU_ONLY and CPU_AND_GPU. The FP16
package: CPU_AND_GPU 0.05 to 0.10% AbsRel_inv; CPU_ONLY 0.60% (S iBims), 2.3% (S KITTI), 1.4% (B KITTI), with only
10 to 36% of KITTI pixels within 1%. So Core ML's GPU path keeps more internal precision than the CPU path for the
same FP16 program. Practical: Apple's FP16 package is fine on GPU and ANE; wherever Core ML falls back to CPU,
outdoor depth drifts 1 to 2%; an FP32-compute package removes the drift (its CPU latency still to be measured).

**Published (2026-11-30, Shubham's go-ahead).** Pushed `843aee2` to github.com/shubhambaid/shallow-end. Reported the
mlx-vlm focal-head bug upstream with a standalone reproduction (Apple's example photo, only `head.proj` quantized at
8-bit: focal 1566.83 -> 1731.31 px, +10.5%; with the cast taken from an unquantized parameter: 1566.74 px):
github.com/Neywa-Labs/mlx-vlm/issues/2858. A sync had restored host temp paths in three reference results after the
local scrub; `sync_results.sh` now scrubs after every pull and the Mac copy is scrubbed too. GitHub Pages: workflow
committed; enabling Pages in the repo settings was refused by the session's permission check and is left to Shubham.

**2026-11-30, overnight.** Phase 0 complete (all four sizes, both datasets, no failed steps); the MPS FP32 reference
matches CPU FP32 for L and H+ too (0.5 to 1.4e-6), so the Phase 1 reference choice holds for every size. Core ML
CPU_ONLY drifts about 2% on KITTI at every size; L on the Neural Engine sits higher (0.41 to 0.45%) than S, B, H+
there. Phase 1 bug: Sintel ids contain a slash, so the per-scene prediction folder was never created and every
Sintel eval failed (FileNotFoundError); fixed and Phase 1 re-registered (finished results are skipped). Site
redesigned as a sibling of the LoopTax note after Shubham's feedback, deployed by his push of `008052f`.

## 2026-12-01 03:00 IST: Phase 1 complete

- q_phase1 finished with 0 failed steps after the Sintel path fix (results/phase1-eval, phase1-bench, compute plans).
- Accuracy: for a given size and dataset, every full-precision path except Core ML CPU_ONLY agrees within 0.37 points of delta1 (true focal). Size dominates: S to H+ is 16 points on iBims-1.
- Core ML CPU_ONLY on KITTI loses 1.8 to 1.9 points of delta1 (S, B): the floor's FP16-on-CPU drift is visible against ground truth.
- Focal error is identical across sizes (shared FOV estimator): 7.3% iBims-1, 9.8% KITTI, 37% Sintel (mean relative). With predicted focal, delta1 drops far more than any backend choice moves it.
- Latency at 640x480: Core ML is fastest at every size, 18 to 27% faster than PyTorch MPS FP32. The Neural Engine beats the GPU by more than 5% only at H+ (453 vs 509 ms); at S and B it is slower; at L a tie. CPU_AND_NE+GPU ("all") was never fastest. p90 within about 1% of median.
- Caveat recorded on the site: phys_footprint for Core ML excludes file-mapped weights and ANE buffers (H+ shows 0.44 GiB), so memory is not compared across backends. A fair memory measure (e.g. vmmap or footprint --all including mapped files) is a todo for Phase 3, where package size is the primary size metric anyway.

## 2026-12-01 03:05 IST: MLX L overflows at plain FP16

- Phase 2 run_eval for MLX L fp16 crashed on the first image (lstsq on NaN). Diagnosis (one iBims image, block states): L's token state reaches max |x| = 42272 after encoder block 0 and is non-finite from block 1 on; the whole output is NaN. H+ stays finite on that image but its residual stream peaks at 34592 in the last blocks (FP16 max 65504), so H+ is close to the edge. Apple's Core ML export avoids this with power-of-two divisors on residuals and attention logits; the mlx-vlm port has no such scaling.
- MLX at fp16 where it works is far closer to FP32 than bf16: S 0.07 to 0.09%, B 0.04 to 0.05% vs bf16 0.3 to 0.65% (inverse-depth AbsRel vs torch CPU FP32, floor splits). MLX FP32 matches at about 1e-6, the device floor.
- Decisions: (1) a non-finite output is now recorded as a result (status non_finite_output) and its pair says so, instead of crashing and retrying; (2) Phase 3 and 4 MLX runs use a per-size base from shallowend.mlx_port.base_precision: fp16 where the Phase 2 fp16 runs were finite on both floor splits, otherwise bf16; (3) no MLX fp16 latency for a size whose fp16 output is not finite. q_phase2/3/4 re-registered at the fix commit.
- Possible follow-up (not queued): an fp16-safe MLX port (scale the residual stream like Apple's export) would be a small upstream contribution.

## 2026-12-01 03:20 IST: Phase 2 complete; Phase 3 had silently not run

- q_phase2 done. MLX FP32 matches torch CPU FP32 within 1.4e-6 (the device floor) and is 4 to 14% faster than PyTorch MPS FP32 at 640x480. MLX fp16 (where finite) within 0.09%, bf16 0.17 to 0.65%. At reduced precision MLX ties Core ML GPU at S and B and is the fastest uncompressed path at L (bf16 234 ms vs Core ML GPU 239 ms); Core ML ANE still wins at H+ (453 ms vs MLX fp16 490 ms).
- q_phase3 was marked done after 14 minutes without running anything: macOS /bin/bash is 3.2, `declare -A` is unsupported, set -u then ended the script at line 24 with exit status 0, so the supervisor saw success and q_phase4 started early. Fixes: no associative arrays; every queue now has an EXIT trap that exits 3 unless the last line is reached (verified on the Mac's bash 3.2: crash gives 3, clean run 0); the fixed Phase 3 queue was dry-run end to end under bash 3.2 (991 steps echoed, exit 0). q_phase3 re-registered and running; q_phase4 re-registered to wait for it (its first 30 minutes of video results are kept and will be skipped).

## 2026-12-01 03:55 IST: Phase 3 running; coremltools bug on B and up

- After the bash fix, Phase 3 completed S, then every Core ML recipe at B failed in coremltools 9.0 `get_weights_metadata` ("'list' object has no attribute 'val'"): a B weight (`cat_to_fp16`) feeds an op with a list-valued input and the library reads every input as a single Var. We only used it for weight names, so coreml_quant now walks the MIL program itself with the same rule (const ndarray, >= 2048 elements). Matches coremltools exactly on S (87 names); B gives 101 names, 97 assigned to components. B lin8:all compressed fine (92.9 MiB). q_phase3 re-registered; S work skipped.
- First look at S (screening, floor splits, not yet a finding): every Core ML and MLX recipe is outside the deployment spread on iBims except MLX w8g32:enc (not distinguishable). Best 8-bit: MLX w8g32:enc 0.41 to 0.47%, Core ML lin8:all 0.9 to 1.2%, pal8:all 0.9 to 1.1%. 4-bit per-tensor palettization and W8A8 destroy S (AbsRel_inv over 50%). Per-component pal4: reassemble and patch embed are cheap, the within-frame blocks are the damage (pal4:within alone over 240%).
- MLX `all` = encoder + FOV trunk, so its network fidelity equals `enc` exactly; the difference is only in the focal estimate. Expected, not a bug.

## 2026-12-01 07:10 IST: Phase 3 at H+; compressed packages depend on the compute unit

- Phase 3 screening done for S, B and L; H+ in progress (palettizing H+ takes about 35 minutes per recipe). Lossless on both floor splits (inside the deployment spread or not distinguishable from it): S MLX w8g32:enc, B MLX w8g32:enc, L Core ML lin8:all and pal8:all (GPU). Nothing below 8 bits is close: best 4-bit 9.2% (S), 5.4% (B), 3.7% (L); best 6-bit 1.8%, 1.0%, 0.8%. Core ML lin8:all improves with size: 0.91% S, 0.68% B, 0.36% L (iBims, GPU), and H+ 0.26% on iBims so far.
- Two results looked wrong: pal4g16:all on the GPU is far worse than per-tensor pal4 (B 346% vs 26%, L 5280%), and lin8:all on the Neural Engine is broken for B (non-finite on iBims) and L (63 to 104%) while fine on the GPU. New shallowend.diag_units runs one package on CPU, GPU and ANE for the first 10 iBims items, CPU as arbiter. Results (inverse-depth AbsRel vs torch CPU FP32):
  - B pal4g16:all: CPU 24.2%, ANE 26.7%, GPU 347%. S pal4g16:all: CPU 51.6%, ANE 51.0%, GPU 311%. The recipe is bad on its own; Core ML's GPU path for grouped 4-bit LUTs makes it 6 to 14 times worse.
  - B lin8:all: CPU 1.08%, GPU 0.63%, ANE 66%. L lin8:all: CPU 0.43%, GPU 0.34%, ANE 60%. The file is fine; the Neural Engine's 8-bit linear path is not, for these models. pal6g16 and lin4b32 agree across GPU and ANE.
- Site: sections 4 (compression vs fidelity, faceted by size, with each size's deployment band) and 5 (one component at a time) filled from results; TL;DR gains three items. Every number computed from results/summary and results/diag-units at build time.
- Next (round 2, after H+): mixed recipes keeping the encoder blocks at 8 bits and the decoder lower; confirmation of the lossless recipes on the full eval splits; compressed latency (phase3-bench, end of the queue); a Neural Engine check of the lossless Core ML recipes.

## 2026-12-01 08:45 IST: review fixes, upstream drafts, FP16-safe MLX

- Review (Shubham, 2026-12-01) items 1 to 4: every prose number on the site is now made by `site/src/lib/num.js`, which records its source rows (results file, row, column or JSON path) in a `data-src` attribute and a hover title; `scripts/check_site_numbers.py` runs after every build, recomputes each number from those files and fails on any mismatch or on any digit in the prose outside a sourced span and outside a short static allowlist (precision and recipe names, resolution, machine). Tested by tampering a built page: both a changed number and an unsourced digit fail the build. Subsets are named in the prose (50 floor images, the 10-image diagnostics, the full test sets). The section 2 mismatch the review found came from mixing the 10-image CPU diagnostic with the 50-image floor table; both are now shown with their own subset. Tables print small values with significant digits (the floor table showed L's 1.42e-6 as 0.000001). "Lossless" is replaced by "within the deployment spread", defined in section 2; with that definition no recipe is clearly within the spread on both datasets yet, and four are within on one and indistinguishable on the other.
- Review item 3, cross-frame blocks: the claim that they hold fewer weights stands. From results/env/architecture.json, B's cross-frame blocks hold 28.3M parameters against 56.7M for the within-frame blocks (4 of 12 blocks are cross-frame); a larger package after compressing them alone (144 vs 104 MiB) means fewer weights were compressed. The site now states the parameter counts.
- Queue order changed: compression round 2 now runs right after round 1 and before video (the results release waits on round 2).
- Core ML repro (`upstream/coreml/repro.py`, coremltools + numpy, synthetic input): on B, int8 linear is 2.6% from the FP16 package on CPU_ONLY, 2.1% on CPU_AND_GPU and 98% on CPU_AND_NE; 4-bit grouped-16 palettization is 9.1% on CPU_ONLY, 8.0% on CPU_AND_NE and 59% on CPU_AND_GPU. get_weights_metadata raises on B. Issue drafts in `upstream/coreml/ISSUE.md`, not filed.
- MLX FP16 overflow fixed: `fp16s` divides the encoder residual stream by a power of two (writers: patch embed, prefix tokens, attention and MLP output projections; norms' eps by d^2; reassemble projections multiplied back), fitted on clip frames to a 2^14 peak: L peak 130658, d = 8; H+ 39453, d = 4; S and B d = 1. Floor images vs torch CPU FP32: L 0.029% (iBims) and 0.042% (KITTI), H+ 0.024% and 0.037%; bf16 for L was 0.45% and 0.35%. L's MLX base is now fp16s for round 2 and video (round 1 screened L on bf16). An mlx-vlm patch (`Model.to_float16()`, Apple's released divisors 16 for L and 4 for H+, two tests, README section) passes all 8 depth_pro_2 tests; with it, L at FP16 goes from NaN on every image to 0.018 to 0.051% on 5 iBims images. Draft PR in `upstream/mlx-vlm/PR.md`, not opened.
- LICENSE_NOTES gains the proposed release (results dataset; MLX w8g32 encoder for S and B; Core ML lin8 L with a CPU_AND_GPU warning), gated on round 2 and Shubham's yes.

## 2026-12-01 09:06 IST: upstream reports filed
- Shubham said yes to the upstream reports and the release plan.
- Core ML: apple/coremltools#2932 (compressed packages give unit-dependent results: lin8 on CPU_AND_NE, pal4g16 on CPU_AND_GPU) and #2933 (`get_weights_metadata` AttributeError on list-valued inputs). No earlier duplicates found by search.
- MLX: Neywa-Labs/mlx-vlm#2864 (the repo moved from Blaizzy/mlx-vlm), branch `depth-pro-2-float16` on shubhambaid/mlx-vlm, the patch applied unchanged on upstream main c745aa7 (the commit it was tested on); black and isort clean.
- Hugging Face release: plan in docs/LICENSE_NOTES.md approved; upload only the artifacts that the round 2 full-split confirmation supports.

## 2026-12-01 09:40 IST: Phase 3 round 1 finished (H+ screened); round 2 running
- q_phase3 finished at 04:02 UTC with 0 failed steps; q_phase3b (full-split confirmation) started straight after.
- H+ (floor splits; bar 0.16% iBims, 0.26% KITTI, the tightest of the four sizes): MLX w8g32 0.09% / 0.08% and w8g64 0.09% / 0.12%, both within the spread on both datasets, the first recipes to manage that at any size. Core ML lin8 on the GPU 0.26% / 0.28% (worse), pal6g16 0.73% / 0.92%, lin4b32 2.84% / 3.36%.
- Both compute-unit bugs reproduce on H+: lin8 on CPU_AND_NE 66.6% (iBims) against 0.26% on the GPU; pal4g16 on CPU_AND_GPU 444% / 2292% against 19% / 7% on the Neural Engine.
- H+ sensitivity was screened with pal4g16 per component on the GPU: decoder alone 415% / 1111%, within-frame 12% / 8%, cross-frame 5% / 9%. So the GPU palettization fault sits in the decoder's palettized convolutions, at least at H+. Worth a comment on coremltools#2932 (asked Shubham first).
- MLX w4g32 sensitivity at H+ matches B: cross-frame 0.88% / 1.04%, within-frame 2.41% / 1.30%, FOV estimator 0.02% / 0.04% (free).
- Site: names the strict recipes, adds H+ to the MLX 8-bit comparison, status shows the full-split check running.

## 2026-12-01 10:05 IST: the GPU palettization fault follows spatial conv weights
- Shubham said to post the H+ decoder finding on coremltools#2932 once double-checked. Checked on all three compute units first (diag_units, first 10 iBims-1 floor images, CPU as arbiter):
  - H+ pal4g16 on reassemble + decoder + head: CPU 4.3%, GPU 442%, Neural Engine 4.1%. Control, H+ pal4g16 on the within-frame blocks: 11.3%, 11.4%, 11.3%.
  - B pal4g16 on reassemble + decoder + head: CPU 8.6%, GPU 219%, Neural Engine 8.2%. Per part (CPU, GPU): reassemble 1.5%, 1.0%; decoder 5.8%, 323%; head 2.2%, 29%.
- By op type (repro.py gained a filter on the consuming op and kernel size; synthetic input, B, compressed against uncompressed on CPU_ONLY; output in upstream/coreml/output_by_op.txt): conv_transpose (7 weights) and 1x1 conv (8) agree across units; 3x3 conv (21) is 0.012 on CPU and 2.51 on GPU; the 16x16 patch-embedding conv alone is 0.034 on CPU and 0.80 on GPU.
- Not every 3x3 conv shows it alone: the one 768-channel 3x3 conv in reassemble does not visibly degrade the output.
- Posted as https://github.com/apple/coremltools/issues/2932#issuecomment-7300716433.

## 2026-12-01 12:40 IST: Phase 4 MLX FP16 video NaN found and fixed (prefix pooling overflow)
- Two Phase 4 failures on B (fixed_crosswalk). (1) Core ML w4 on CPU_AND_GPU: "RuntimeError: Caught an unknown exception!" from predict; the same step succeeded on the walk clip, so not deterministic; rerun queued, to diagnose after the queue. (2) MLX fp16 buffered w16k4: every output NaN.
- Diagnosis (B, 16 frames of fixed_crosswalk): fp16 buffered w16 NaN on every pixel; fp16 unbuffered w4, fp32 w16 and fp32 w4 all finite. Residual divisor sweep at w16: d=1, 2 NaN; d=4, 16, 64 finite. FP32 residual peaks entering block norms do not grow with the window (S about 1.2e3, B about 1.36e4, L about 1.3e5 at w1, w4 and w16; L on drive 1.297e5), and in-block FP32 maxima are small (largest 1363). Tracing the fp16 run: block 10 outputs finite (about 2.6e3 on patches), block 11 input infinite.
- Cause: mlx-vlm's DINOv3Trunk.encode averages the per-frame prefix tokens before each cross-frame block with prefix.mean(axis=0) in the model dtype; the prefix tokens carry the 1.36e4 peak, and 16 x 1.36e4 overflows float16 (4 x 1.36e4 does not; d=4 brings 16 x 3.4e3 under the limit, matching the sweep). CrossFrameCache.update (unbuffered) does the same over its ring (4 frames overflow at H+ plain fp16, about 3.9e4 each).
- Fix in the study: mlx_port._pool_prefix_in_fp32 replaces both methods with identical code except the mean in float32 (checked by source diff; fails loudly if mlx-vlm changes). Verified at w16 buffered on fixed_crosswalk: S fp16 0.070%, B fp16 0.059%, L fp16s 0.053% from fp32, all finite.
- Results moved to results/phase4-video/superseded/: fp16-prefix-mean (all MLX buffered S results and all MLX unbuffered S and B results, computed with the float16 mean) and timing-overlap (13 B results whose timings overlapped these GPU diagnostics, 06:22 to 06:31 UTC). q_phase4 re-registered twice (once per method); it reruns exactly the moved and failed steps.
- mlx-vlm PR: the same fix as a second commit on the PR branch, with a test that fails without it (prefix tokens at 2e4, four frames, both paths); 9/9 depth_pro_2 tests pass. With the PR code, to_float16() at the default video settings: B 0.059%, L 0.053%, finite. Not pushed: waiting for Shubham.

## 2026-12-01 16:10 IST: Phase 4 progress; Core ML faults; Sintel metric scale
- Core ML faults in the current q_phase4 run (rerun each alone, twice, after the queue): "RuntimeError: Caught an unknown exception!" from predict on CPU_AND_GPU for B w1 bamboo_2, B w1 bandage_1, L w4 cave_4, L w1 mountain_1; and one CPU_AND_NE load failure ("This model was not loaded with the Core ML Framework. Cannot get state.") for L w4 sleeping_2, where 13 other L w4 CPU_AND_NE runs loaded. Neighbouring runs of the same packages succeed. The watcher now ignores these two signatures and still reports any other failure.
- The MLX prefix-pooling fix holds in production: every B and L MLX buffered and unbuffered video run so far is finite.
- Sintel metric depth: per-scene delta1 swings between modes of one size (L sleeping_2: frame 0.866, buffered w16 0.002), but PyTorch, bf16 and Core ML agree within a mode, so it is the model's global scale estimate changing with the temporal context, not a pipeline fault. Focal lengths are read per scene from the camera files (576 to 3200 px). cave_2 (689 to 1529 px) and sleeping_1 (640 to 690 px) zoom; the video API takes one focal per clip (the first frame's), so their metric depth is off by construction. Report Sintel stability on the scale-free metrics (jitter after one affine fit per video, as in the paper; flow-warped change); flag the two zooming scenes.

## 2026-12-01 21:35 IST: disk full, release artifacts, H+ MLX FP16 video overflow in the decoder
- The Mac's disk filled during H+ video (115 MB free; the other ~300 GB on it are Shubham's other projects). Every step failed on tempfile; the supervisor's relaunches while the disk was full ran with empty command substitutions, so the log holds a burst of nonsense steps (sources taken from words of a log line) that wrote nothing. work/preds (42 GB, phase 0 to 3 per-image predictions) archived to the local machine (~/shallowend-archive/preds, rsync dry run identical) and deleted on the Mac with Shubham's OK; 41 GB free. All 39 H+ results written around then parse and their depth stacks load.
- Release artifacts built and verified (Shubham approved: H+ MLX w8g64 and L Core ML lin8 now, L MLX w8g64 after the mlx-vlm PR, S and B dropped, dataset after Phase 4): shallowend/release_mlx.py reloads the H+ checkpoint with stock mlx_vlm.load, parameters and outputs bitwise equal (3 iBims-1 images); Core ML packages are byte copies (checksums) of the evaluated files. Cards generated from the result files (shallowend/release_cards.py, docs/release/). Both are slower than uncompressed (H+ MLX 531 vs 490 ms; L Core ML GPU 291 vs 239 ms) and the benchmark's peak process memory is not lower (8.36 vs 7.48 GiB; 1.28 vs 0.84 GiB); the cards claim only smaller weights. Waiting for an HF login on the Mac.
- mlx-vlm PR #2864: second commit (float32 prefix pooling) pushed, signed, follow-up comment posted.
- H+ MLX fp16 video on sintel/ambush_2 (buffered 16 and unbuffered 4) failed in the GT affine fit: 4 to 14% non-finite pixels on frames 8 to 14 only. Not the residual stream (FP32 peak 34,416 on single frames; plain fp16 and divisor 4 single frames clean; divisor 4 gives the identical NaN pattern in video). Trace: encoder taps finite, but the deepest tap grows over the frames (34.4e3 at frame 0 to 51.3e3 at frame 9), the last pyramid level reaches about 30e3 and the float16 decoder output becomes inf on frames 9 and 10. FP32 MLX clean on the same frames; Core ML H+ fp16 on the GPU produced a finite result on this scene; torch fine. The residual divisor cannot help (reassemble multiplies back before the decoder). video.py now records non-finite output as a result (status nonfinite_output, fraction and frames) instead of failing the step; q_phase4 re-registered; the H+ card says float16 video with H+ is not reliable yet.
- Timing-overlap moves this session: H+ walk ANE w4 (release build), three H+ ambush_5 torch results (these diagnostics).
- Released (Shubham's go-ahead): huggingface.co/shubhambaid/shallowend-dp2-h-mlx-w8g64 and huggingface.co/shubhambaid/shallowend-dp2-l-coreml-lin8, public. Hub check: all recorded checksums match; Hub load of the H+ checkpoint bitwise equal to the local build. (The Mac's HF token lives in the default ~/.cache/huggingface, not in the study's HF_HOME.)

## 2026-12-02 00:45 IST: Phase 4 finished; H+ MLX float16 overflows on some Sintel inputs, also for single images
- q_phase4 finished at 18:53 UTC, 0 failed steps (non-finite outputs are now results). Only H+ MLX float16 produced non-finite output, on 5 of its 12 Sintel scenes (ambush_2, ambush_7, bandage_2, market_5, shaman_3) in both video modes; every S, B, L run and every PyTorch and Core ML run was finite.
- The released H+ checkpoint is affected for single images too (shallowend.release_check, every fifth frame of the 12 scenes, results/release/shallowend-dp2-h-mlx-w8g64-sintel-single.json): 4 of 12 scenes, 31 of 115 frames, up to 40% of pixels. With the decoder cast to float32: 1 scene (bandage_2), 3 frames, up to 27%, so part of the overflow is before the decoder. iBims-1 and KITTI (300 images) were all finite, which is why round 2 did not see it. The public card says "Single images are not affected": wrong. Corrected card generated (docs/release/), upload to the Hub blocked pending Shubham's OK.
- 2026-12-02: corrected H+ card uploaded to the Hub (Shubham's OK; commit 456600b), now opening with the float16 overflow warning. Replied on mlx-vlm PR #2864 to a maintainer's "why not bf16": measured bf16 vs float16 fidelity (float16 6 to 15x closer), equal speed, and the H+ overflow (the PR's to_float16 with divisor 4 also gives NaN on the 4 failing Sintel scenes, up to 21% of pixels); offered to make H+ default to bf16 or warn.

## 2026-12-02 20:30 IST: site updated with round 2, video and the releases
- report.py writes phase4_modes.csv: medians per size, path and temporal mode over the 12 Sintel scenes (and 3 clips) every size ran; paths with non-finite output on some scenes are marked incomplete (H+ MLX, both video modes) and left out of comparisons.
- Sintel median jitter, PyTorch FP32 (frame, rolling 4, buffered 16): S 0.092, 0.044, 0.035; B 0.085, 0.041, 0.028; L 0.079, 0.043, 0.028; H+ 0.063, 0.033, 0.025. Largest gap between any complete path and PyTorch FP32 in the same mode: 3.8% (B, MLX, rolling 4).
- Page: TL;DR compression item now uses the full-test-set check (22 recipes, 2 within on both, 2 within on one and indistinguishable on the other), new section 6 (video), H+ MLX FP16 caveat, links to the released models. Build check: 208 sourced numbers, 0 problems. Allowlist gained two window lengths named as methods and two scene names.
- Phase 3 packages and Phase 4 depth stacks are being moved to the local archive (S and B done, 68 of 68 packages match their recorded sizes); both machines are on 2.4 GHz Wi-Fi, so the LAN address is no faster than Tailscale (which is already direct).

## 2026-12-02 21:40 IST: H+ MLX FP16 overflow explained: last encoder output, and MLX's Winograd conv
- Traced single frames (bandage_2 and ambush_7, frame 0). (1) The stream after the last block peaks at 66,395 in FP32 on bandage_2, past float16's 65,504; the residual divisor of 4 brings it to 16,592. residual_peak only measures block inputs, so it missed the last block's output. (2) decoder.fusions.1.resnet2.residual.1 (3x3, 256 to 256 channels, 56x128): max input 2815, FP32 output 1825, float16 on the GPU inf, float16 on the CPU 1825.
- MLX 0.32.5 conv.cpp sends 3x3, stride 1 convs with C + O >= 256, both multiples of 32, and N*H*W >= 4096 to Winograd. MLX_CONV_WINOGRAD=0 (added upstream in October) turns it off. Synthetic case (upstream/mlx/repro.py, random data): with Winograd, float16 on the GPU is inf from inputs in [0, 1000] up (correct peak 1203); CPU, bf16 and a split into 64-channel pieces are right; with Winograd off every case is right (output.txt, output_winograd_off.txt).
- H+, every fifth frame of bandage_2, ambush_7, shaman_3, market_5 (40 frames), frames with non-finite pixels: Winograd on, released 8-bit 31, FP16 divisor 4 31; Winograd off, released 8-bit 3 (the last-encoder-output overflow), FP16 divisor 4 0.
- Divisor 4 and a float32 decoder (Winograd on): 0 of 115 single frames (all 12 scenes), and 0 frames in both video modes on the 5 scenes that failed.
- Correction to the 2026-12-01 21:35 entry: the decoder does not overflow because its features are large; the Winograd transform overflows.
- MLX prohibits AI-written issues and PR descriptions (issue templates, PR template, AGENTS.md): no issue text drafted; Shubham would write it.

## 2026-12-02 22:15 IST: H+ MLX 8-bit repair candidates
- Four replacements for the released float16 w8g64 checkpoint, same 8-bit encoder, full test sets against the spread measured on them (bar 0.161% iBims-1, 0.270% KITTI), Sintel single images (every fifth frame, 115 frames), latency at 640x480 in one session (released fp16 re-timed: 519 ms, 0.94 GiB of weights):
  - bf16: 0 non-finite; 0.241%, 0.336%, both worse; 519 ms.
  - bf16d32 (bf16, float32 decoder): 0; 0.245%, 0.354%, both worse; 527 ms.
  - fp16r32 (fp16, residual divisor 4, float32 decoder, stock LayerNorm eps): 0; 1.815%, 1.851%, both worse; 544 ms.
  - fp16l32 (fp16; float32 only for the last encoder block, the reassemble stage that reads it, and the decoder): 0; 0.088% (upper 0.098%), 0.117% (upper 0.123%), both within; 529 ms, timed in a later session; 0.99 GiB.
- fp16r32 failed because the divisor needs the LayerNorm eps divided by d^2, and eps is code, not a weight: in FP32 on 10 iBims-1 images, divisor 4 with scaled eps is 0.000% off, with stock eps 1.803%. My assumption that stock eps would not matter was wrong. PR #2864 scales it.
- fp16l32 reloads with stock mlx_vlm.load bitwise equal. Every frame (221) of the five scenes that had failed: 0 with a non-finite pixel as single images, rolling 4 and buffered 16 (video with the prefix averaged in float32, as in PR #2864; stock mlx-vlm still needs that fix for video). scripts/check_h_every_frame.py.
- Nothing replaced on the Hub: waiting for Shubham. L compressed packages freed on the Mac (30 of 30 match their recorded sizes locally; a stale rsync temp file from a killed copy had blocked the automatic check).

## 2026-12-03 06:00 IST: H+ MLX weights replaced on the Hub; laptop froze overnight
- Shubham approved replacing the H+ weights with fp16l32 (FP16, float32 for the last encoder block, its reassemble stage and the decoder). Before the upload: timed back to back in one session, first release 518.4 ms (p90 518.6), replacement 528.7 ms (p90 528.9), M4 Pro; every frame of the 12 Sintel scenes (571 frames): 0 with a non-finite pixel as single images, rolling 4 and buffered 16 (results/release/candidate-h-mlx-w8g64-fp16l32-sintel-every-frame.json; video with the float32 prefix average of PR #2864).
- Unpatched mlx-vlm on the new weights, 16 frames of fixed_crosswalk: non-finite on 15 of 16 (rolling 4) and 16 of 16 (buffered 16), so the card's video note holds.
- Uploaded to shubhambaid/shallowend-dp2-h-mlx-w8g64 (Hub commit 44e4977). From the Hub: 3 of 3 files match, stock load bitwise equal to the local build on 4 images, finite on three frames that failed before; the first weights stay in the history (332ed37). The card opens with a dated changelog; release_cards.py refuses to build it unless the every-frame totals are zero and both verdicts are within.
- Site: H+ text updated (214 sourced numbers, 0 problems). Selective-float32 suggestion posted on mlx-vlm PR #2864 as Shubham asked.
- The laptop (not the Mac) froze at about 22:33 on 2 December: lid closed at 22:25 with the lid switch set to ignore, journal ends abruptly, no thermal, memory, GPU or kernel error logged. The storage copy was running, as it was at the abrupt stop of 12:21 the same day; two unclean stops in November predate the study. Cause unknown. The archive survived: 112 of 112 compressed packages match their recorded sizes, H+ weight files read back in full. The copy of work/video is not restarted.

## 2026-12-03 07:00 IST: results dataset published; site trigger and models section; minimal MLX repro
- Dataset uploaded at Shubham's request ("upload first"): huggingface.co/datasets/shubhambaid/shallow-end-results (commit dabc189), built by scripts/build_hf_dataset.py.
- Report that the live site was still on bcf0644: every site run listed since then had succeeded, and all four GitHub Pages servers, plain HTTP and the Mac's connection served e2b188d. The workflow skipped pushes that did not touch site/ or results/, so 8823e4d had not deployed; redeployed by hand (all four servers on 8823e4d), and the path filter is removed so every push deploys.
- Site: new section "Released models" with a dated H+ changelog.
- upstream/mlx/minimal.py: float16 Winograd overflow in ten lines (128 channels, 64x64 input in [0, 2000]): float32 GPU 1821.4, float16 CPU 1821, float16 GPU NaN; with MLX_CONV_WINOGRAD=0 the GPU gives 1821. MLX 0.32.5 is the latest release. No issue text written: MLX's bug template has the author confirm that AI did not write the issue.
