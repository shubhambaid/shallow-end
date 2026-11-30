"""Build Core ML packages with Apple's unmodified exporter (demo/export at the pinned commit).

    python -m shallowend.coreml_export S 352x1216 [--window 1]

Packages go to $SHALLOWEND_ROOT/models/coreml/<size>/<preset>_<H>x<W>_w<window>.mlpackage (not committed).
Apple's exporter: FP32 model on CPU -> power-of-two residual and attention-logit rescaling fitted on 2 panning
frames of assets/example.jpg -> torch.export -> coremltools 9.0, FP16 compute and weights, iOS18 target.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .models import OFFICIAL_REPO, ROOT, SIZES
from .provenance import RESULTS, stamp, write_result

REPO = Path(__file__).resolve().parents[1]
COREML_DIR = ROOT / "models/coreml"


def package_path(size: str, height: int, width: int, window: int) -> Path:
    return COREML_DIR / size / f"{SIZES[size]}_{height}x{width}_w{window}.mlpackage"


def export(size: str, height: int, width: int, window: int = 1) -> Path:
    import os

    os.environ.setdefault("TORCH_HOME", str(ROOT / "torch"))
    sys.path.insert(0, str(OFFICIAL_REPO))
    from demo.export.__main__ import export_stream, load_model  # Apple's code, unmodified

    dest = package_path(size, height, width, window)
    if dest.exists():
        print("exists", dest)
        return dest
    import shutil

    # Build in a scratch folder and rename at the end: a crash mid-save must not leave a package that later runs
    # would take as finished and skip.
    scratch = dest.parent / f".tmp-{dest.stem}-{os.getpid()}"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    t0 = time.perf_counter()
    try:
        path = export_stream(load_model(SIZES[size]), SIZES[size], height, width, window, scratch)
        path.rename(dest)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    secs = time.perf_counter() - t0
    import coremltools as ct

    meta = dict(ct.models.MLModel(str(dest), skip_model_load=True).user_defined_metadata)
    size_bytes = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    write_result(RESULTS / "phase1-coreml-export" / f"{dest.stem}.json",
                 {**stamp(experiment="coreml-export", size=size, height=height, width=width, window=window),
                  "exporter": "ml-depth-pro-2 demo/export (unmodified, pinned commit)", "package": dest.name,
                  "package_bytes": size_bytes, "export_seconds": secs, "metadata": meta})
    print("wrote", dest, f"{size_bytes / 2**20:.1f} MiB in {secs:.0f}s", json.dumps(meta)[:300])
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", choices=list(SIZES))
    p.add_argument("hw", help="HxW, e.g. 352x1216")
    p.add_argument("--window", type=int, default=1)
    a = p.parse_args()
    h, w = map(int, a.hw.split("x"))
    export(a.size, h, w, a.window)
