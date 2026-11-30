"""Summarize Phase 0 floor pairs into results/phase0-floor/summary.csv and a markdown table on stdout.

The floor per (size, dataset, metric) is the largest absolute mean difference, or 1 - mean agreement, over the
"should agree" pairs: same weights through a different device (a), a repeat in a new process (c, c2, d2), and
Core ML FP16 vs reference (d_*). Precision changes (b, b2) are reported against that floor, not part of it.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "results/phase0-floor"  # runs on the laptop after sync-results
COLS = [
    ("net.absrel_inv", "mean", "AbsRel_inv vs ref"),
    ("net.rel_inv_p95", "mean", "p95 rel err"),
    ("net.delta_1.01", "mean", "delta<1.01"),
    ("net.edge_f1_vs_ref", "mean", "edge F1 vs ref"),
    ("net.sky_flip_fraction", "mean", "sky flips"),
    ("with_fov.focal_rel_diff", "mean", "focal rel diff"),
    ("paired.gt_focal.delta1", "mean", "d delta1 (GT f)"),
    ("paired.gt_focal.abs_rel", "mean", "d AbsRel (GT f)"),
]


def label_parts(label: str) -> tuple[str, str, str]:
    m = re.match(r"(\w+) (\w+): (.*)", label)
    return (m.group(1), m.group(2), m.group(3)) if m else ("?", "?", label)


def main() -> None:
    rows = []
    for f in sorted(DIR.glob("pair__*.json")):
        d = json.loads(f.read_text())
        size, tag, desc = label_parts(d["label"])
        s = d["summary"]
        row = {"size": size, "dataset": d["reference_config"]["dataset"], "pair": tag, "description": desc,
               "n": d["n_items"], "git_commit": d["git_commit"][:12],
               "bitwise_equal_fraction": s["net.bitwise_equal_fraction"], "max_abs_inv": s["net.max_abs_inv"]["max"]}
        for key, stat, _ in COLS:
            v = s.get(key)
            row[key] = v[stat] if isinstance(v, dict) else v
            if isinstance(v, dict) and "lo" in v:
                row[key + ".ci"] = f"[{v['lo']:.2e}, {v['hi']:.2e}]"
        rows.append(row)
    rows.sort(key=lambda r: (r["dataset"], "SBLH".find(r["size"]), r["pair"]))
    out = DIR / "summary.csv"
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print("| size | data | pair | description | bitwise | " + " | ".join(c[2] for c in COLS) + " |")
    print("|" + "---|" * (5 + len(COLS)))
    for r in rows:
        vals = " | ".join("" if r.get(k) is None else f"{r[k]:.2e}" for k, _, _ in COLS)
        print(f"| {r['size']} | {r['dataset']} | {r['pair']} | {r['description']} | {r['bitwise_equal_fraction']:.2f} | {vals} |")


if __name__ == "__main__":
    main()
