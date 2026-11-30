"""Latency and peak-memory benchmark for one config, in its own process (call through ``bench_all``).

Protocol (paper Appendix F.5, plus p90): the focal length is given, so the FOV network is excluded; a fixed frame
(Apple's example photo, cover-cropped to the size, as Apple's exporter does); warm-up calls, then timed calls with a
device sync after each; median and p90 over the timed calls. The machine must be quiet: we wait for the 1-minute
load average to fall below a threshold and record load and thermal state before and after.

    python -m shallowend.bench --backend coreml --size S --hw 480x854 --compute-units gpu
    python -m shallowend.bench --backend torch --size B --hw 352x1216 --device mps --precision bf16
"""

from __future__ import annotations

import argparse
import gc
import os
import resource
import time
from pathlib import Path

import numpy as np

from .models import OFFICIAL_REPO, ROOT
from .provenance import RESULTS, runtime_state, stamp, write_result

QUIET_LOAD = 3.0


def frame(height: int, width: int) -> np.ndarray:
    import math

    from PIL import Image

    image = Image.open(OFFICIAL_REPO / "assets/example.jpg").convert("RGB")
    scale = max(width / image.width, height / image.height)
    size = (math.ceil(image.width * scale), math.ceil(image.height * scale))
    image = image.resize(size, Image.Resampling.LANCZOS)
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    return np.asarray(image.crop((left, top, left + width, top + height)))


def busy_processes(threshold: float = 25.0) -> list[str]:
    """Other processes using more than ``threshold`` % CPU over one second (this process and its parents excluded)."""
    import psutil

    me = psutil.Process()
    skip = {me.pid, *(p.pid for p in me.parents())}
    procs = [p for p in psutil.process_iter(["pid", "name"]) if p.info["pid"] not in skip]
    for p in procs:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    time.sleep(1.0)
    busy = []
    for p in procs:
        try:
            c = p.cpu_percent(None)
            if c > threshold:
                busy.append(f"{p.info['name']}:{c:.0f}%")
        except psutil.Error:
            pass
    return busy


def wait_quiet(max_wait_s: float = 1800) -> tuple[float, list[str]]:
    """Wait for a low load average and no other busy process; give up after ``max_wait_s`` and record why."""
    t0 = time.time()
    busy = busy_processes()
    while (os.getloadavg()[0] > QUIET_LOAD or busy) and time.time() - t0 < max_wait_s:
        time.sleep(15)
        busy = busy_processes()
    return time.time() - t0, busy


def peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def phys_footprint_peak() -> int | None:
    """Peak physical footprint (includes Metal/IOAccelerator memory on Apple Silicon), from task_info."""
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))

        class RUsageInfoV4(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]

        info = RUsageInfoV4()
        if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
            return None
        # rusage_info_v4 (sys/resource.h): after ri_uuid, ri_phys_footprint is uint64 field 7 and
        # ri_lifetime_max_phys_footprint is field 28.
        return int(getattr(info, "f28"))
    except Exception:  # noqa: BLE001
        return None


def build(a):
    """Return (call, sync, extra) where call() runs one inference on the fixed frame."""
    h, w = a.height, a.width
    rgb = frame(h, w)
    if a.backend == "torch":
        import torch

        from .models import load_torch, sync

        model, transform = load_torch(a.size, a.device, a.precision)
        x = transform(rgb)
        f_px = torch.tensor(1000.0)

        def call():
            with torch.no_grad():
                model.infer(x, f_px=f_px)

        def extra():
            out = {}
            if a.device == "mps":
                out["mps_driver_allocated_bytes"] = int(torch.mps.driver_allocated_memory())
                out["mps_current_allocated_bytes"] = int(torch.mps.current_allocated_memory())
            return out

        return call, (lambda: sync(a.device)), extra
    if a.backend == "coreml":
        import coremltools as ct

        from .coreml_export import package_path
        from .run_eval import CoreMLPredictor

        from .coreml_quant import quantized_path

        path = Path(a.package) if a.package else (quantized_path(a.size, h, w, a.recipe) if a.recipe
                                                  else package_path(a.size, h, w, 1))
        units = getattr(ct.ComputeUnit, CoreMLPredictor.UNITS[a.compute_units])
        t0 = time.perf_counter()
        model = ct.models.MLModel(str(path), compute_units=units, function_name=a.function)
        a.load_seconds = time.perf_counter() - t0
        x = (rgb.astype(np.float32) / 255.0).astype(np.float16).transpose(2, 0, 1)[None]
        state = model.make_state() if a.stateful else None

        def call():
            if state is not None:
                model.predict({"frame": x}, state=state)
            else:
                model.predict({"frame": x})

        return call, (lambda: None), (lambda: {"package": path.name, "package_bytes":
                                               sum(f.stat().st_size for f in path.rglob("*") if f.is_file())})
    if a.backend == "mlx":
        import mlx.core as mx

        from .mlx_port import MLXPredictor, normalize
        from .mlx_quant import weight_bytes

        pred = MLXPredictor(a.size, a.precision, a.recipe)
        x = normalize(rgb)[None]
        mx.eval(x)
        mx.reset_peak_memory()

        def call():
            mx.eval(pred.model(x))

        return call, (lambda: None), (lambda: {"mlx_peak_memory_bytes": int(mx.get_peak_memory()),
                                               "mlx_weight_bytes": weight_bytes(pred.model)})
    raise NotImplementedError(a.backend)


def run(a) -> None:
    from .run_eval import safe_recipe

    rid = "-".join(x for x in [a.backend, a.size, f"{a.height}x{a.width}", a.device, a.precision,
                               a.compute_units, a.recipe and safe_recipe(a.recipe), a.tag] if x)
    out = RESULTS / a.group / f"{rid}.json"
    if out.exists():
        print("skip", out.name)
        return
    waited, busy = wait_quiet()
    before = runtime_state()
    a.load_seconds = None
    t0 = time.perf_counter()
    call, sync, extra = build(a)
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    call(); sync()
    first_s = time.perf_counter() - t0
    for _ in range(a.warmup):
        call(); sync()
    times = []
    t_end = time.perf_counter() + a.max_seconds
    for _ in range(a.runs):
        t0 = time.perf_counter()
        call(); sync()
        times.append(time.perf_counter() - t0)
        if time.perf_counter() > t_end and len(times) >= 5:
            break
    ms = np.array(times) * 1e3
    result = {
        **stamp(experiment=a.group, run_id=rid),
        "config": {"backend": a.backend, "size": a.size, "height": a.height, "width": a.width, "device": a.device,
                   "precision": a.precision, "compute_units": a.compute_units, "recipe": a.recipe,
                   "stateful": a.stateful, "function": a.function, "warmup": a.warmup},
        "protocol": "focal given (FOV excluded); fixed frame = Apple example.jpg cover-cropped; sync after each call",
        "quiet_wait_seconds": waited, "busy_processes_at_start": busy, "state_before": before, "state_after": runtime_state(),
        "build_seconds": build_s, "load_seconds": a.load_seconds, "first_call_ms": first_s * 1e3,
        "n_timed": int(len(ms)), "median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)),
        "mean_ms": float(ms.mean()), "min_ms": float(ms.min()), "max_ms": float(ms.max()), "times_ms": ms.tolist(),
        "fps_median": float(1e3 / np.median(ms)),
        "peak_rss_bytes": peak_rss_bytes(), "peak_phys_footprint_bytes": phys_footprint_peak(), **extra(),
    }
    write_result(out, result)
    print(f"{rid}: median {result['median_ms']:.1f} ms p90 {result['p90_ms']:.1f} ms n={len(ms)} "
          f"footprint {((result['peak_phys_footprint_bytes'] or 0) / 2**30):.2f} GiB", flush=True)
    gc.collect()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["torch", "coreml", "mlx"])
    p.add_argument("--size", required=True)
    p.add_argument("--hw", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--precision", default=None)
    p.add_argument("--compute-units", default=None)
    p.add_argument("--package", default=None)
    p.add_argument("--function", default=None)
    p.add_argument("--stateful", action="store_true")
    p.add_argument("--recipe", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--max-seconds", type=float, default=240.0)
    p.add_argument("--group", default="phase1-bench")
    a = p.parse_args()
    a.height, a.width = map(int, a.hw.split("x"))
    run(a)


if __name__ == "__main__":
    main()
