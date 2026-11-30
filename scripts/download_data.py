"""Download evaluation datasets listed in configs/datasets.json to $SHALLOWEND_ROOT/data, verify size, record sha256.

Each archive goes into its own directory (untrusted data, never executed). Resumable with HTTP range requests.
    python -I scripts/download_data.py kitti_val_selection sintel_depth sintel_complete
Writes results/env/datasets_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SHALLOWEND_ROOT", Path.home() / "shallowend"))
CFG = json.loads((REPO / "configs/datasets.json").read_text())
MANIFEST = Path(os.environ.get("SHALLOWEND_SHARED", REPO)) / "results/env/datasets_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str) -> dict:
    spec = CFG[key]
    url = spec["url"]
    dest_dir = ROOT / "data" / key
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / url.rsplit("/", 1)[-1]
    if not archive.exists() or archive.stat().st_size != spec["bytes"]:
        print(f"downloading {url}", flush=True)
        if url.startswith("rsync://"):  # public rsync module; the password is published on the dataset page
            env = {**os.environ, "RSYNC_PASSWORD": spec["rsync_password"]}
            subprocess.run(["rsync", "--partial", str(url), str(archive)], check=True, env=env)
            if spec.get("sha512_list"):
                subprocess.run(["rsync", spec["sha512_list"], str(dest_dir / "checksums.sha512")], check=True, env=env)
        else:
            subprocess.run(["curl", "-L", "--fail", "-C", "-", "--retry", "5", "-o", str(archive), url], check=True)
    if (dest_dir / "checksums.sha512").exists():  # verify against the publisher's list when there is one
        listed = {ln.split()[-1].lstrip("*./"): ln.split()[0] for ln in (dest_dir / "checksums.sha512").read_text().splitlines() if ln.strip()}
        if archive.name in listed:
            h = hashlib.sha512(archive.read_bytes()).hexdigest()
            if h != listed[archive.name]:
                raise RuntimeError(f"{key}: sha512 mismatch with the publisher's list")
            print(f"{archive.name}: sha512 matches the publisher's list", flush=True)
    size = archive.stat().st_size
    if size != spec["bytes"]:
        raise RuntimeError(f"{key}: size {size} != expected {spec['bytes']}")
    digest = sha256(archive)
    marker = dest_dir / ".extracted"
    if not marker.exists():
        print(f"extracting {archive.name}", flush=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():  # refuse paths that escape the directory
                target = (dest_dir / member).resolve()
                if not str(target).startswith(str(dest_dir.resolve())):
                    raise RuntimeError(f"unsafe path in archive: {member}")
            z.extractall(dest_dir)
        marker.write_text(digest)
    return {"url": url, "file": archive.name, "bytes": size, "sha256": digest, "license": spec["license"]}


def main(keys: list[str]) -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for key in keys:
        manifest[key] = fetch(key)
        print(key, manifest[key]["sha256"][:16], flush=True)
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
