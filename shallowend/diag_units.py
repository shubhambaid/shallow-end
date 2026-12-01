"""Diagnose a compressed Core ML package whose error depends on the compute unit.

    python -m shallowend.diag_units B ibims pal4g16:all --units cpu gpu ane --limit 10

Runs the first N floor items of the package on each compute unit (run_eval, tag "diagN") and compares each with
the torch CPU FP32 reference predictions of the same items. The CPU result is the arbiter: Core ML's CPU path
decompresses weights in a different kernel than the GPU or the Neural Engine. Writes results/diag-units/<...>.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np

from . import metrics
from .provenance import RESULTS, stamp, write_result
from .run_eval import PREDS, safe_recipe


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("size")
    p.add_argument("dataset")
    p.add_argument("recipe")
    p.add_argument("--units", nargs="+", default=["cpu", "gpu", "ane"])
    p.add_argument("--limit", type=int, default=10)
    a = p.parse_args()
    tag = f"diag{a.limit}"
    ref = f"{a.dataset}-floor__torch-{a.size}-cpu-fp32"
    out = {}
    for u in a.units:
        subprocess.run([sys.executable, "-m", "shallowend.run_eval", "--group", "diag-units", "--split", "floor",
                        "--size", a.size, "--dataset", a.dataset, "--backend", "coreml", "--device", "coreml",
                        "--precision", "fp16", "--compute-units", u, "--recipe", a.recipe, "--limit", str(a.limit),
                        "--tag", tag], check=True)
        var = f"{a.dataset}-floor__coreml-{a.size}-coreml-fp16-{u}-{safe_recipe(a.recipe)}-{tag}"
        res = json.loads((RESULTS / "diag-units" / f"{var}.json").read_text())
        if res.get("status", "ok") != "ok":
            out[u] = {"status": res["status"], "non_finite": res.get("non_finite")}
        else:
            ids = [r["id"] for r in res["items"]]
            vals = [metrics.fidelity(np.load(PREDS / var / f"{i}.npz")["inverse_depth"],
                                     np.load(PREDS / ref / f"{i}.npz")["inverse_depth"])["absrel_inv"] for i in ids]
            out[u] = {"status": "ok", "n": len(ids), "absrel_inv_mean": float(np.mean(vals)),
                      "absrel_inv_items": [float(v) for v in vals]}
        print(a.size, a.dataset, a.recipe, u, out[u] if out[u]["status"] != "ok" else round(out[u]["absrel_inv_mean"], 5),
              flush=True)
    name = f"{a.dataset}__{a.size}-{safe_recipe(a.recipe)}-{tag}"
    write_result(RESULTS / "diag-units" / f"{name}.json",
                 {**stamp(experiment="diag-units", run_id=name), "size": a.size, "dataset": a.dataset,
                  "recipe": a.recipe, "reference": ref, "units": out})


if __name__ == "__main__":
    main()
