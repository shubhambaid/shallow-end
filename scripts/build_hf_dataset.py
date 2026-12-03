"""Build the Hugging Face dataset folder from results/ (no weights, no images): the summary tables as configs, every
per-run JSON as published on GitHub, and a generated card.

    python3 scripts/build_hf_dataset.py OUT_DIR
"""
import csv
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES, OUT = REPO / "results", Path(sys.argv[1])
NOTICE = "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."
ABOUT = {
    "deployment_spread": "Deployment spread per size and dataset, 50-image floor subsets",
    "deployment_spread_full": "The same on the full test sets (the bar for phase3_confirm_pairs)",
    "phase1_eval": "Accuracy against ground truth, full-precision paths, full test sets",
    "phase1_bench": "Latency and memory, full-precision paths",
    "phase2_mlx_pairs": "MLX port against PyTorch FP32, floor subsets",
    "phase3_coreml": "Core ML compression screening, floor subsets",
    "phase3_mlx": "MLX compression screening, floor subsets",
    "phase3_bench": "Latency and memory of compressed variants",
    "phase3_confirm": "Accuracy of the recipes checked on the full test sets",
    "phase3_confirm_pairs": "Fidelity of those recipes to PyTorch FP32, full test sets",
    "phase4_video": "Every video run: jitter, flow-warped change, fidelity to the reference, non-finite output",
    "phase4_modes": "Video medians per size, path and temporal mode",
    "phase5_h_repair": "Accuracy of the candidates to replace the first H+ MLX weights",
    "phase5_h_repair_pairs": "Fidelity of those candidates",
    "phase5_h_repair_bench": "Latency of those candidates",
    "phase5_h_final_bench": "First and replacement H+ MLX weights timed back to back",
}
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(RES, OUT / "results", ignore=shutil.ignore_patterns("superseded"))
tables = sorted(p.stem for p in (RES / "summary").glob("*.csv"))
missing = set(tables) - set(ABOUT)
if missing:
    raise SystemExit(f"describe these tables first: {sorted(missing)}")
n = {t: sum(1 for _ in csv.DictReader((RES / "summary" / f"{t}.csv").open(newline=""))) for t in tables}
configs = "\n".join(f"- config_name: {t}\n  data_files: results/summary/{t}.csv" + ("\n  default: true" if t == "phase3_confirm_pairs" else "") for t in tables)
rows = "\n".join(f"| `{t}` | {n[t]} | {ABOUT[t]} |" for t in tables)
files = sum(1 for p in (OUT / "results").rglob("*.json"))
m = json.loads((RES / "phase3-confirm" / "ibims-eval__mlx-H-gpu-fp16-w8g64-enc.json").read_text())["machine"]
card = f"""---
license: apache-2.0
pretty_name: "Shallow End: Depth Pro 2 on Apple Silicon"
tags:
- depth-estimation
- benchmark
- apple-silicon
- coreml
- mlx
configs:
{configs}
---

# Shallow End: results

Every measurement of an independent study of how far Apple's Depth Pro 2 can be compressed and sped up on Apple
Silicon before it loses accuracy or video stability. Read it at https://shallowend.alethic-labs.com; code and lab
notebook: https://github.com/shubhambaid/shallow-end.

No model weights, no images and no depth maps: numbers and provenance only.

## Tables

| Config | Rows | What it holds |
| --- | --- | --- |
{rows}

`results/` also holds {files} JSON files, one per run or comparison, with per-image values, the git commit, package
versions and the machine's state. Runs superseded by a fix are left out here and kept on GitHub.

```python
from datasets import load_dataset
pairs = load_dataset("shubhambaid/shallow-end-results", "phase3_confirm_pairs", split="train")
```

## How to read it

- `absrel_inv`: mean relative difference of inverse depth from Apple's PyTorch model at FP32, with a 95% interval.
- *Deployment spread*: the largest such difference among Apple's own full-precision paths, at its upper 95% bound.
  "Within" means no more different from FP32 than choosing another official path.
- `size` is S, B, L or H; H is the model Apple calls H+.
- One machine: {m['cpu']}, {m['memory_bytes'] // 2**30} GB, {m['os']}. Other chips are untested.
- Peak memory (`peak_footprint_bytes`) is the process footprint and is not comparable between backends.
- Metric accuracy on Sintel mostly reflects the model's guess of scene scale; use jitter to compare video modes.

## Licenses

The result files are the study's own and are released under Apache 2.0. They contain no part of the evaluation sets,
which keep their own terms: KITTI (CC BY-NC-SA 3.0), iBims-1 (CC BY 4.0), MPI Sintel (research license).

{NOTICE} This is independent research, not made, reviewed or endorsed by Apple.
"""
if chr(0x2014) in card:
    raise SystemExit("em dash in card")
(OUT / "README.md").write_text(card)
print(OUT, "tables", len(tables), "json", files, "MiB", round(sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2**20))
