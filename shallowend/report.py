"""Summaries for the notebook, README and site, built only from result files.

    python -m shallowend.report            writes results/summary/*.csv

Floor definitions (docs in notebook/LAB_NOTEBOOK.md, 2026-11-30 night):
  measurement floor   same weights and precision, another device (CPU vs MPS FP32, pair a): about 1e-6.
  deployment spread   per size and dataset, the largest difference from the CPU FP32 reference among Apple's own
                      full-precision deployment paths: MPS bf16 autocast (b), Core ML FP16 on GPU (d_gpu) and on the
                      Neural Engine (d_ane). The upper 95% bound is used. A variant inside it is "as faithful as an
                      uncompressed Apple deployment".
  verdict             "worse" only when the variant's whole 95% interval lies beyond the deployment spread; "within
                      deployment spread" when its upper bound is inside it; otherwise "not distinguishable".
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = RES / "summary"
SPREAD_PAIRS = ("b", "d_gpu", "d_ane")


def load(group: str, prefix: str = "") -> list[dict]:
    d = RES / group
    return [json.loads(f.read_text()) for f in sorted(d.glob(f"{prefix}*.json"))] if d.exists() else []


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / f"{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{name}.csv: {len(rows)} rows")


def pair_tag(label: str) -> tuple[str, str]:
    size, rest = label.split(" ", 1)
    return size, rest.split(":", 1)[0]


def deployment_spread(group: str = "phase0-floor") -> dict[tuple[str, str], dict[str, float]]:
    """(size, dataset) -> upper 95% bounds of AbsRel_inv and |d delta1| over Apple's full-precision paths.

    phase0-floor: the floor images (and the measurement floor, pair "a"). phase3-confirm-spread: the same paths on the
    full test sets, against torch MPS FP32 (the round 2 reference), so round 2 is judged on the images it ran on."""
    spread = defaultdict(lambda: {"absrel_inv_hi": 0.0, "d_delta1_abs_hi": 0.0, "measurement_floor": 0.0})
    for d in load(group, "pair__"):
        size, tag = pair_tag(d["label"])
        key = (size, d["reference_config"]["dataset"])
        s = d["summary"]
        if tag == "a":
            spread[key]["measurement_floor"] = s["net.absrel_inv"]["hi"]
        if tag in SPREAD_PAIRS:
            spread[key]["absrel_inv_hi"] = max(spread[key]["absrel_inv_hi"], s["net.absrel_inv"]["hi"])
            pd = s.get("paired.gt_focal.delta1")
            if pd:
                spread[key]["d_delta1_abs_hi"] = max(spread[key]["d_delta1_abs_hi"], abs(pd["lo"]), abs(pd["hi"]))
    return dict(spread)


def verdict(lo: float, hi: float, bar: float, higher_is_worse: bool = True) -> str:
    if higher_is_worse:
        if lo > bar:
            return "worse than deployment spread"
        if hi <= bar:
            return "within deployment spread"
        return "not distinguishable from deployment spread"
    raise NotImplementedError


def compression_rows(group: str, spread: dict) -> list[dict]:
    rows = []
    for d in load(group, "pair__"):
        if re.search(r"-vs-(fp16|bf16)", d["label"]):
            continue  # the vs-FP16 pairs are reported alongside, below
        size, tag = pair_tag(d["label"])
        ds = d["variant_config"]["dataset"]
        s = d["summary"]
        sp = spread.get((size, ds), {})
        vc = d["variant_config"]
        if d.get("status", "ok") != "ok":
            rows.append({"size": size, "dataset": ds, "backend": vc["backend"], "precision": vc.get("precision"),
                         "compute_units": vc.get("compute_units"), "recipe": vc.get("recipe"), "n": 0,
                         "verdict_fidelity": d["status"].replace("_", " "), "git_commit": d["git_commit"][:12]})
            continue
        a = s["net.absrel_inv"]
        row = {"size": size, "dataset": ds, "backend": vc["backend"], "precision": vc.get("precision"),
               "compute_units": d["variant_config"].get("compute_units"), "recipe": d["variant_config"].get("recipe"),
               "n": d["n_items"], "absrel_inv": a["mean"], "absrel_inv_lo": a["lo"], "absrel_inv_hi": a["hi"],
               "delta_1.01": s["net.delta_1.01"]["mean"], "edge_f1_vs_ref": s["net.edge_f1_vs_ref"]["mean"],
               "focal_rel_diff": s["with_fov.focal_rel_diff"]["mean"],
               "d_delta1_gt": s.get("paired.gt_focal.delta1", {}).get("mean"),
               "d_delta1_gt_lo": s.get("paired.gt_focal.delta1", {}).get("lo"),
               "d_delta1_gt_hi": s.get("paired.gt_focal.delta1", {}).get("hi"),
               "d_absrel_gt": s.get("paired.gt_focal.abs_rel", {}).get("mean"),
               "deployment_spread_absrel_inv": sp.get("absrel_inv_hi"),
               "verdict_fidelity": verdict(a["lo"], a["hi"], sp["absrel_inv_hi"]) if sp else "no floor yet",
               "git_commit": d["git_commit"][:12]}
        rows.append(row)
    sizes, fp16 = {}, {}
    for c in load("phase3-coreml-compress"):
        sizes[(c["size"], f"{c['height']}x{c['width']}", c["recipe"])] = c["package_bytes"]
        fp16[(c["size"], f"{c['height']}x{c['width']}")] = c.get("source_bytes")
    for r in rows:
        if r["backend"] == "coreml":
            hw = {"ibims": "480x640", "kitti": "352x1216"}.get(r["dataset"])
            r["package_bytes"] = sizes.get((r["size"], hw, r["recipe"]))
            r["fp16_package_bytes"] = fp16.get((r["size"], hw))
    return rows


def eval_rows(group: str = "phase1-eval") -> list[dict]:
    rows = []
    for d in load(group):
        if d.get("pair") or d.get("status", "ok") != "ok":
            continue
        c, s = d["config"], d["summary"]
        rows.append({"size": c["size"], "dataset": c["dataset"], "backend": c["backend"], "device": c["device"],
                     "precision": c["precision"], "compute_units": c["compute_units"], "recipe": c.get("recipe"),
                     "n": c["n_items"],
                     **{k: v["mean"] for k, v in s.items()}, **{f"{k}_lo": v["lo"] for k, v in s.items()},
                     **{f"{k}_hi": v["hi"] for k, v in s.items()}, "git_commit": d["git_commit"][:12]})
    return rows


def bench_rows(group: str) -> list[dict]:
    rows = []
    for d in load(group):
        c = d["config"]
        rows.append({"size": c["size"], "hw": f"{c['height']}x{c['width']}", "backend": c["backend"],
                     "device": c["device"], "precision": c["precision"], "compute_units": c["compute_units"],
                     "recipe": c["recipe"], "median_ms": d["median_ms"], "p90_ms": d["p90_ms"], "n_timed": d["n_timed"],
                     "first_call_ms": d["first_call_ms"], "load_seconds": d["load_seconds"],
                     "peak_footprint_bytes": d.get("peak_phys_footprint_bytes"),
                     "package_bytes": d.get("package_bytes"), "mlx_weight_bytes": d.get("mlx_weight_bytes"),
                     "busy_at_start": ";".join(d.get("busy_processes_at_start", [])),
                     "thermal": (d.get("state_before") or {}).get("thermal"), "git_commit": d["git_commit"][:12]})
    return rows


def video_rows() -> list[dict]:
    rows = []
    for d in load("phase4-video"):
        r, c = d["results"], d["config"]
        rows.append({"source": d["source"], "size": c["size"], "variant": d["variant"], "is_reference": d["is_reference"],
                     "jitter": r.get("jitter"), "delta1_mean": r.get("delta1_mean"),
                     "flow_warped_log_change": r.get("flow_warped_log_change"),
                     "flicker_std_median": r.get("flicker_std_median"),
                     "fidelity_absrel_inv": (r.get("fidelity_to_ref") or {}).get("absrel_inv"),
                     "baseline_absrel_inv": (r.get("fidelity_to_baseline") or {}).get("absrel_inv"),
                     "seconds": r.get("seconds"), "n_frames": r.get("n_frames"),
                     "status": d.get("status", "ok"), "nonfinite_fraction": r.get("nonfinite_fraction", 0.0),
                     "git_commit": d["git_commit"][:12]})
    return rows


def video_modes() -> list[dict]:
    """Medians per size, path and temporal mode over the sources every size ran (12 Sintel scenes, 3 clips).

    mode: frame (one frame at a time), w4 (rolling window of 4), w16 (rolling window of 16), b16 (buffered windows of
    16, overlap 4). A path that gave non-finite output on some sources has complete = 0 and its median covers only the
    rest, so it is not comparable. jitter_vs_torch: relative gap to PyTorch FP32 on the GPU in the same mode."""
    import statistics

    data = [r for r in video_rows()]
    shared = {r["source"] for r in data if r["size"] == "L"} & {r["source"] for r in data if r["size"] == "H"}
    modes = {"frame": "frame", "w1": "frame", "unbuffered-w4": "w4", "w4": "w4", "unbuffered-w16": "w16", "buffered-w16k4": "b16"}
    groups = defaultdict(list)
    for r in data:
        if r["source"] not in shared:
            continue
        backend, size, device, precision, mode = r["variant"].split("-", 4)
        groups[(r["source"].split("/")[0], size, backend, device, precision, modes[mode])].append(r)
    med = lambda rs, k: statistics.median(v) if (v := [r[k] for r in rs if r["status"] == "ok" and r[k] is not None]) else None
    rows = []
    for (kind, size, backend, device, precision, mode), rs in sorted(groups.items()):
        rows.append({"kind": kind, "size": size, "backend": backend, "device": device, "precision": precision, "mode": mode,
                     "n_sources": len(rs), "n_nonfinite": sum(r["status"] != "ok" for r in rs),
                     "complete": int(all(r["status"] == "ok" for r in rs)), "jitter": med(rs, "jitter"),
                     "flow_warped_log_change": med(rs, "flow_warped_log_change"), "fidelity_to_ref": med(rs, "fidelity_absrel_inv")})
    torch = {(r["kind"], r["size"], r["mode"]): r["jitter"] for r in rows if (r["backend"], r["precision"]) == ("torch", "fp32")}
    for r in rows:
        ref = torch.get((r["kind"], r["size"], r["mode"]))
        r["jitter_vs_torch"] = abs(r["jitter"] / ref - 1) if r["jitter"] and ref else None
    return rows


def main() -> None:
    spread = deployment_spread()
    write_csv("deployment_spread", [{"size": k[0], "dataset": k[1], **v} for k, v in sorted(spread.items())])
    write_csv("phase1_eval", eval_rows())
    write_csv("phase1_bench", bench_rows("phase1-bench"))
    write_csv("phase2_mlx_pairs", compression_rows("phase2-mlx", spread) + compression_rows("phase2-mlx-fp16s", spread))
    write_csv("phase3_coreml", compression_rows("phase3-coreml", spread))
    write_csv("phase3_mlx", compression_rows("phase3-mlx", spread))
    write_csv("phase3_bench", bench_rows("phase3-bench"))
    write_csv("phase3_confirm", eval_rows("phase3-confirm"))
    spread_full = deployment_spread("phase3-confirm-spread")
    write_csv("deployment_spread_full", [{"size": k[0], "dataset": k[1], **v} for k, v in sorted(spread_full.items())])
    write_csv("phase3_confirm_pairs", compression_rows("phase3-confirm", spread_full))
    if (RES / "phase5-h-repair").exists():  # H+ MLX candidates to replace the released float16 checkpoint
        write_csv("phase5_h_repair_pairs", compression_rows("phase5-h-repair", spread_full))
        write_csv("phase5_h_repair", eval_rows("phase5-h-repair"))
        write_csv("phase5_h_repair_bench", bench_rows("phase5-h-repair-bench"))
        write_csv("phase5_h_final_bench", bench_rows("phase5-h-final-bench"))
    write_csv("phase4_video", video_rows())
    write_csv("phase4_modes", video_modes())


if __name__ == "__main__":
    main()
