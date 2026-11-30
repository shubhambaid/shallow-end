"""Where Core ML places each op: preferred compute device per op from Core ML's own compute plan (MLComputePlan).

    python -m shallowend.compute_plan PACKAGE [--units ane]

Writes results/phase1-compute-plan/<package>__<units>.json: op counts and estimated-cost share per device, and the
op types that do not run on the Neural Engine when it is allowed (fallbacks).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .provenance import RESULTS, stamp, write_result

UNITS = {"cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU", "ane": "CPU_AND_NE", "all": "ALL"}


def device_name(dev) -> str:
    name = type(dev).__name__
    return {"MLCPUComputeDevice": "CPU", "MLGPUComputeDevice": "GPU", "MLNeuralEngineComputeDevice": "ANE"}.get(name, name)


def analyse(package: Path, units: str, function: str | None = None) -> dict:
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    import shutil

    compiled = Path(ct.models.utils.compile_model(str(package)))  # the plan is read from a compiled .mlmodelc
    try:
        plan = MLComputePlan.load_from_path(path=str(compiled), compute_units=getattr(ct.ComputeUnit, UNITS[units]))
        return _summarize(plan, units, function)
    finally:
        shutil.rmtree(compiled, ignore_errors=True)


def _summarize(plan, units: str, function: str | None) -> dict:
    program = plan.model_structure.program
    fname = function or next(iter(program.functions))
    ops = []

    def walk(block):
        for op in block.operations:
            ops.append(op)
            for b in getattr(op, "blocks", []) or []:
                walk(b)

    walk(program.functions[fname].block)
    by_dev, cost_by_dev = Counter(), defaultdict(float)
    fallback_types, supported_ane = Counter(), Counter()
    for op in ops:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:  # constants and the like
            continue
        dev = device_name(usage.preferred_compute_device)
        supported = {device_name(d) for d in usage.supported_compute_devices}
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        w = float(cost.weight) if cost is not None else 0.0
        by_dev[dev] += 1
        cost_by_dev[dev] += w
        if "ANE" in supported:
            supported_ane[op.operator_name] += 1
        if units in ("ane", "all") and dev != "ANE":
            fallback_types[f"{op.operator_name}->{dev}" + ("" if "ANE" in supported else " (ANE unsupported)")] += 1
    total_cost = sum(cost_by_dev.values()) or 1.0
    return {
        "function": fname, "n_ops_placed": sum(by_dev.values()), "ops_by_device": dict(by_dev),
        "estimated_cost_share_by_device": {k: v / total_cost for k, v in cost_by_dev.items()},
        "non_ane_op_types": dict(fallback_types.most_common()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("package")
    p.add_argument("--units", default="ane", choices=list(UNITS))
    p.add_argument("--function", default=None)
    a = p.parse_args()
    pkg = Path(a.package)
    out = RESULTS / "phase1-compute-plan" / f"{pkg.stem}{'__' + a.function if a.function else ''}__{a.units}.json"
    if out.exists():
        print("skip", out.name)
        return
    res = analyse(pkg, a.units, a.function)
    write_result(out, {**stamp(experiment="compute-plan", package=pkg.name, compute_units=UNITS[a.units]), **res})
    print(pkg.name, a.units, res["ops_by_device"], {k: round(v, 3) for k, v in res["estimated_cost_share_by_device"].items()})
    print("non-ANE:", list(res["non_ane_op_types"].items())[:12])


if __name__ == "__main__":
    main()
