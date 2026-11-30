"""Compare two evaluated runs on the same items: fidelity of B to reference A, and paired GT-metric differences.

    python -m shallowend.compare RUN_A RUN_B --group phase0-floor --label "a: cpu fp32 vs mps fp32"

RUN_A is the reference. Both runs' predictions must exist under $SHALLOWEND_ROOT/work/preds.
Writes results/<group>/pair__<A>__vs__<B>.json with per-item values and bootstrap summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics
from .models import ROOT
from .provenance import RESULTS, stamp, write_result
from .stats import bootstrap_mean, paired_diff

REPO = Path(__file__).resolve().parents[1]
PREDS = ROOT / "work/preds"
FIDELITY_KEYS = ("absrel_inv", "rel_inv_median", "rel_inv_p95", "delta_1.01", "delta_1.05", "edge_f1_vs_ref",
                 "sky_flip_fraction")
GT_KEYS = (("gt_focal", "abs_rel"), ("gt_focal", "delta1"), ("pred_focal", "abs_rel"), ("pred_focal", "delta1"),
           ("aligned", "affine_abs_rel"), ("aligned", "affine_delta1"))


def find_result(rid: str) -> Path:
    hits = list(RESULTS.rglob(f"{rid}.json"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{rid}: {len(hits)} result files")
    return hits[0]


def compare(ref: str, var: str, group: str, label: str) -> Path:
    A = json.loads(find_result(ref).read_text())
    B = json.loads(find_result(var).read_text())
    if B.get("status", "ok") != "ok":
        name = f"pair__{ref}__vs__{var}"
        out = RESULTS / group / f"{name}.json"
        write_result(out, {**stamp(experiment=group, pair=name), "label": label, "reference": ref, "variant": var,
                           "reference_config": A["config"], "variant_config": B["config"], "n_items": 0,
                           "status": B["status"], "non_finite": B.get("non_finite"), "summary": {}, "items": []})
        print(label, "|", B["status"], B.get("non_finite"))
        return out
    ia = {r["id"]: r for r in A["items"]}
    ib = {r["id"]: r for r in B["items"]}
    ids = [i for i in ia if i in ib]
    if len(ids) != len(ia) or len(ids) != len(ib):
        raise ValueError(f"item sets differ: {len(ia)} vs {len(ib)}, {len(ids)} shared")
    rows = []
    for i in ids:
        pa, pb = np.load(PREDS / ref / f"{i}.npz"), np.load(PREDS / var / f"{i}.npz")
        net = metrics.fidelity(pb["inverse_depth"], pa["inverse_depth"])  # network output only
        full = metrics.fidelity(pb["inverse_depth"], pa["inverse_depth"], float(pb["f_fov"]), float(pa["f_fov"]))
        row = {"id": i, "net": net, "with_fov": {k: full[k] for k in ("absrel_inv", "rel_inv_median", "focal_rel_diff")}}
        for cond, k in GT_KEYS:
            if cond in ia[i]:
                row[f"d_{cond}.{k}"] = ib[i][cond][k] - ia[i][cond][k]
        rows.append(row)
    summary = {f"net.{k}": bootstrap_mean(np.array([r["net"][k] for r in rows])) for k in FIDELITY_KEYS}
    summary["net.max_abs_inv"] = {"max": float(max(r["net"]["max_abs_inv"] for r in rows))}
    summary["net.bitwise_equal_fraction"] = float(np.mean([r["net"]["bitwise_equal"] for r in rows]))
    summary["with_fov.absrel_inv"] = bootstrap_mean(np.array([r["with_fov"]["absrel_inv"] for r in rows]))
    summary["with_fov.focal_rel_diff"] = bootstrap_mean(np.array([r["with_fov"]["focal_rel_diff"] for r in rows]))
    for cond, k in GT_KEYS:
        if cond in ia[ids[0]]:
            summary[f"paired.{cond}.{k}"] = paired_diff([ib[i][cond][k] for i in ids], [ia[i][cond][k] for i in ids])
    name = f"pair__{ref}__vs__{var}"
    out = RESULTS / group / f"{name}.json"
    payload = {**stamp(experiment=group, pair=name), "label": label, "reference": ref, "variant": var,
               "reference_config": A["config"], "variant_config": B["config"], "n_items": len(ids),
               "summary": summary, "items": rows}
    write_result(out, payload)
    print(label, "|", {k: (round(v["mean"], 6) if isinstance(v, dict) and "mean" in v else v)
                       for k, v in summary.items() if k.startswith(("net.absrel", "net.delta_1.01", "net.edge",
                                                                    "with_fov.focal", "paired.gt_focal.delta1",
                                                                    "net.bitwise"))})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("var")
    p.add_argument("--group", default="phase0-floor")
    p.add_argument("--label", default="")
    a = p.parse_args()
    compare(a.ref, a.var, a.group, a.label)
