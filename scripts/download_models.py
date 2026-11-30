"""Download pinned Depth Pro 2 weights (HF safetensors, Apple CDN .pt, Core ML packages) and record sha256.

Runs on the Mac. Resumable: files already present are hashed, not fetched again.
    python scripts/download_models.py [S B L H focal coreml cdn]
Writes results/env/models_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SHALLOWEND_ROOT", Path.home() / "shallowend"))
CFG = json.loads((REPO / "configs/models.json").read_text())
CDN_DIR = ROOT / "torch" / "hub" / "checkpoints"  # where depth_pro_2.resolve_checkpoint looks (TORCH_HOME)
MANIFEST = Path(os.environ.get("SHALLOWEND_SHARED", REPO)) / "results/env/models_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_hf(key: str) -> dict:
    spec = CFG["hf"][key]
    local = Path(snapshot_download(spec["repo"], revision=spec["revision"]))
    files = {
        str(p.relative_to(local)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(local.rglob("*"))
        if p.is_file()
    }
    return {"repo": spec["repo"], "revision": spec["revision"], "files": files}


def fetch_cdn(key: str) -> dict:
    url = CFG["cdn"][key]
    dest = CDN_DIR / url.rsplit("/", 1)[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        print(f"downloading {url}", flush=True)
        # curl resumes a partial file and aborts a stalled transfer (urlretrieve hung once with no timeout).
        subprocess.run(["curl", "-L", "--fail", "-C", "-", "--retry", "10", "--retry-all-errors",
                        "--speed-limit", "100000", "--speed-time", "60", "-o", str(tmp), url], check=True)
        tmp.replace(dest)
    return {"url": url, "file": dest.name, "bytes": dest.stat().st_size, "sha256": sha256(dest)}


def main(keys: list[str]) -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"hf": {}, "cdn": {}}
    for key in keys:
        if key == "cdn":
            for k in CFG["cdn"]:
                manifest["cdn"][k] = fetch_cdn(k)
                print("cdn", k, manifest["cdn"][k]["sha256"][:16], flush=True)
        else:
            manifest["hf"][key] = fetch_hf(key)
            print("hf", key, len(manifest["hf"][key]["files"]), "files", flush=True)
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["focal", "S", "B", "L", "H", "coreml", "cdn"])
