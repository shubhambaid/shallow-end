"""Fetch freely licensed real-video clips from Wikimedia Commons, record license/author/sha256, extract frames.

    python scripts/fetch_clips.py              # all clips in configs/clips.json
    python scripts/fetch_clips.py --probe      # also report camera stillness (global motion) per candidate

Frames: a fixed segment, resized to 854x480 (16:9, the default size of Apple's Core ML packages), saved as PNG to
$SHALLOWEND_ROOT/data/clips/<key>/frames/. Writes results/env/clips_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SHALLOWEND_ROOT", Path.home() / "shallowend"))
CFG = json.loads((REPO / "configs/clips.json").read_text())
MANIFEST = Path(os.environ.get("SHALLOWEND_SHARED", REPO)) / "results/env/clips_manifest.json"
UA = {"User-Agent": "shallowend-research-script/0.1"}
SIZE = (854, 480)


def commons_info(title: str) -> dict:
    q = urllib.parse.urlencode({"action": "query", "titles": f"File:{title}", "prop": "imageinfo", "format": "json",
                                "iiprop": "url|size|sha1|extmetadata",
                                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit"})
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "https://commons.wikimedia.org/w/api.php?" + q, headers=UA), timeout=30))
    page = next(iter(r["query"]["pages"].values()))
    ii = page["imageinfo"][0]
    em = {k: v.get("value") for k, v in ii.get("extmetadata", {}).items()}
    return {"url": ii["url"].split("?", 1)[0], "page": ii["descriptionurl"], "bytes": ii["size"], "sha1": ii["sha1"],
            "license": em.get("LicenseShortName"), "license_url": em.get("LicenseUrl"),
            "artist_html": em.get("Artist"), "duration": ii.get("duration")}


def phase_shift(a: np.ndarray, b: np.ndarray) -> float:
    """Magnitude of the global translation between two grayscale frames (phase correlation), in pixels."""
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-9
    c = np.abs(np.fft.ifft2(r))
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    dy = dy - a.shape[0] if dy > a.shape[0] // 2 else dy
    dx = dx - a.shape[1] if dx > a.shape[1] // 2 else dx
    return float(np.hypot(dx, dy))


def extract(key: str, spec: dict, src: Path, probe: bool) -> dict:
    import av
    from PIL import Image

    out = ROOT / "data/clips" / key / "frames"
    out.mkdir(parents=True, exist_ok=True)
    start, n = spec["start_s"], spec["frames"]
    container = av.open(str(src))
    stream = container.streams.video[0]
    fps = float(stream.average_rate)
    container.seek(int(start / stream.time_base), stream=stream)
    grays, k = [], 0
    for frame in container.decode(stream):
        if frame.time is None or frame.time < start:
            continue
        img = frame.to_image().convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
        img.save(out / f"{k:05d}.png")
        grays.append(np.asarray(img.convert("L").resize((256, 144)), dtype=np.float64))
        k += 1
        if k >= n:
            break
    info = {"fps": fps, "frames_saved": k, "source_size": [stream.width, stream.height], "processed_size": list(SIZE)}
    if probe and len(grays) > 1:
        shifts = [phase_shift(grays[0], g) for g in grays[1:]]
        info["global_shift_vs_first_px_at_256w"] = {"median": float(np.median(shifts)), "max": float(np.max(shifts))}
    return info


def main(probe: bool) -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for key, spec in CFG["clips"].items():
        meta = commons_info(spec["commons_title"])
        dest = ROOT / "data/clips" / key / meta["url"].rsplit("/", 1)[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != meta["bytes"]:
            print("downloading", meta["url"], flush=True)
            subprocess.run(["curl", "-L", "--fail", "-C", "-", "-A", UA["User-Agent"], "-o", str(dest), meta["url"]],
                           check=True)
        sha1 = hashlib.sha1(dest.read_bytes()).hexdigest()
        if sha1 != meta["sha1"]:
            raise RuntimeError(f"{key}: sha1 differs from Commons")
        manifest[key] = {**meta, "file": dest.name, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                         "role": spec["role"], "segment": {"start_s": spec["start_s"], "frames": spec["frames"]},
                         **extract(key, spec, dest, probe)}
        print(key, manifest[key]["license"], manifest[key].get("global_shift_vs_first_px_at_256w"), flush=True)
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main("--probe" in sys.argv)
