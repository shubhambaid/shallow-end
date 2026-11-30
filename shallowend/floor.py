"""Phase 0 noise floor: the same weights through paths that should agree, on the same items.

Pairs (reference first):
  a  torch CPU FP32           vs torch MPS FP32                (device)
  b  torch CPU FP32           vs torch MPS bf16 autocast       (Apple's intended dtype on GPU)
  b2 torch CPU FP32           vs torch MPS fp16 autocast
  c  torch CPU FP32           vs torch CPU FP32, new process   (repeat, deterministic path)
  c2 torch MPS bf16           vs torch MPS bf16, new process   (repeat, deployment path)
  d  torch CPU FP32           vs Core ML FP16 (Apple exporter) on CPU_ONLY / CPU_AND_GPU / CPU_AND_NE / ALL
  d2 Core ML CPU_AND_GPU      vs Core ML CPU_AND_GPU, new process (repeat)

    python -m shallowend.floor S [--dataset kitti --split floor] [--no-coreml]
Each config runs in its own process; finished configs and comparisons are skipped.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

CONFIGS = {
    "ref": ["--backend", "torch", "--device", "cpu", "--precision", "fp32"],
    "cpu_fp32_r2": ["--backend", "torch", "--device", "cpu", "--precision", "fp32", "--tag", "repeat2"],
    "mps_fp32": ["--backend", "torch", "--device", "mps", "--precision", "fp32"],
    "mps_bf16": ["--backend", "torch", "--device", "mps", "--precision", "bf16"],
    "mps_bf16_r2": ["--backend", "torch", "--device", "mps", "--precision", "bf16", "--tag", "repeat2"],
    "mps_fp16": ["--backend", "torch", "--device", "mps", "--precision", "fp16"],
    "cml_cpu": ["--backend", "coreml", "--device", "coreml", "--precision", "fp16", "--compute-units", "cpu"],
    "cml_gpu": ["--backend", "coreml", "--device", "coreml", "--precision", "fp16", "--compute-units", "gpu"],
    "cml_gpu_r2": ["--backend", "coreml", "--device", "coreml", "--precision", "fp16", "--compute-units", "gpu",
                   "--tag", "repeat2"],
    "cml_ane": ["--backend", "coreml", "--device", "coreml", "--precision", "fp16", "--compute-units", "ane"],
    "cml_all": ["--backend", "coreml", "--device", "coreml", "--precision", "fp16", "--compute-units", "all"],
}
PAIRS = [
    ("a", "ref", "mps_fp32", "torch CPU FP32 vs torch MPS FP32"),
    ("b", "ref", "mps_bf16", "torch CPU FP32 vs torch MPS bf16 autocast"),
    ("b2", "ref", "mps_fp16", "torch CPU FP32 vs torch MPS fp16 autocast"),
    ("c", "ref", "cpu_fp32_r2", "torch CPU FP32 repeat (new process)"),
    ("c2", "mps_bf16", "mps_bf16_r2", "torch MPS bf16 repeat (new process)"),
    ("d_cpu", "ref", "cml_cpu", "torch CPU FP32 vs Core ML FP16 CPU_ONLY"),
    ("d_gpu", "ref", "cml_gpu", "torch CPU FP32 vs Core ML FP16 CPU_AND_GPU"),
    ("d_ane", "ref", "cml_ane", "torch CPU FP32 vs Core ML FP16 CPU_AND_NE"),
    ("d_all", "ref", "cml_all", "torch CPU FP32 vs Core ML FP16 ALL"),
    ("d2", "cml_gpu", "cml_gpu_r2", "Core ML CPU_AND_GPU repeat (new process)"),
    ("e", "mps_bf16", "cml_gpu", "torch MPS bf16 vs Core ML FP16 CPU_AND_GPU (two deployment paths)"),
]


def rid(name: str, size: str, dataset: str, split: str) -> str:
    args = dict(zip(CONFIGS[name][::2], CONFIGS[name][1::2]))
    parts = [args["--backend"], size, args["--device"], args["--precision"]]
    for k in ("--compute-units", "--tag"):
        if k in args:
            parts.append(args[k])
    return f"{dataset}-{split}__" + "-".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("--dataset", default="kitti")
    p.add_argument("--split", default="floor")
    p.add_argument("--no-coreml", action="store_true")
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    names = [n for n in CONFIGS if not (a.no_coreml and n.startswith("cml"))]
    if a.only:
        names = [n for n in names if n in a.only]
    failed = []
    for name in names:
        cmd = [sys.executable, "-m", "shallowend.run_eval", "--size", a.size, "--dataset", a.dataset,
               "--split", a.split, "--group", "phase0-floor", *CONFIGS[name]]
        print("==", name, " ".join(cmd[2:]), flush=True)
        if subprocess.run(cmd).returncode != 0:
            failed.append(name)
    for tag, ref, var, label in PAIRS:
        if ref in failed or var in failed or ref not in names or var not in names:
            continue
        cmd = [sys.executable, "-m", "shallowend.compare", rid(ref, a.size, a.dataset, a.split),
               rid(var, a.size, a.dataset, a.split), "--group", "phase0-floor", "--label", f"{a.size} {tag}: {label}"]
        subprocess.run(cmd)
    print("failed configs:", failed or "none")
    sys.exit(1 if failed else 0)  # the queue records the failure; the supervisor retries


if __name__ == "__main__":
    main()
