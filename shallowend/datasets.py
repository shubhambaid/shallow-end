"""Evaluation datasets. Each item: id, RGB uint8 (H, W, 3), GT metric depth (H, W) float32, valid mask, focal f_px.

Splits are fixed lists of item ids in configs/splits/<dataset>_<split>.txt, generated once by ``make_splits`` and
committed, so every variant sees exactly the same items.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("SHALLOWEND_ROOT", Path.home() / "shallowend"))
DATA = ROOT / "data"
SPLITS = Path(os.environ.get("SHALLOWEND_SHARED", Path(__file__).resolve().parents[1])) / "configs/splits"

KITTI_MAX_DEPTH = 80.0  # standard KITTI evaluation cap
IBIMS_MAX_DEPTH = 50.0  # iBims-1 laser scans reach about 50 m (corridor_01 max 51.8 m)


@dataclass
class Item:
    id: str
    rgb: np.ndarray
    depth: np.ndarray | None
    valid: np.ndarray | None
    f_px: float | None
    max_depth: float | None = None  # evaluation range cap: predictions are clipped to it (sky -> max_depth)


# ---------------------------------------------------------------- KITTI depth val_selection_cropped (352x1216)


def _kitti_dir() -> Path:
    return DATA / "kitti_val_selection/depth_selection/val_selection_cropped"


def kitti_ids() -> list[str]:
    """Image file stems, e.g. ``2011_09_26_drive_0002_sync_image_0000000005_image_02``."""
    return sorted(p.stem for p in (_kitti_dir() / "image").glob("*.png"))


def kitti_item(item_id: str) -> Item:
    d = _kitti_dir()
    img = d / "image" / f"{item_id}.png"
    # "_image_" appears twice in the name; only the first (after the drive) names the folder type.
    gt = d / "groundtruth_depth" / (item_id.replace("_sync_image_", "_sync_groundtruth_depth_", 1) + ".png")
    K = np.loadtxt(d / "intrinsics" / f"{item_id}.txt").reshape(3, 3)
    rgb = np.asarray(Image.open(img).convert("RGB"))
    depth = np.asarray(Image.open(gt), dtype=np.float32) / 256.0
    valid = (depth > 1e-3) & (depth <= KITTI_MAX_DEPTH)
    return Item(item_id, rgb, depth, valid, float(K[0, 0]), KITTI_MAX_DEPTH)


# ---------------------------------------------------------------- iBims-1 core (640x480, dense laser GT, CC BY 4.0)


def _ibims_dir() -> Path:
    return DATA / "ibims1/ibims1_core_mat"


def ibims_ids() -> list[str]:
    return sorted(p.stem for p in _ibims_dir().glob("*.mat"))


def ibims_item(item_id: str) -> Item:
    from scipy.io import loadmat

    d = loadmat(_ibims_dir() / f"{item_id}.mat")["data"][0, 0]
    depth = np.asarray(d["depth"], dtype=np.float32)
    # Official masks: 1 = usable. Drop invalid laser returns and transparent surfaces.
    valid = (depth > 1e-3) & (d["mask_invalid"] == 1) & (d["mask_transp"] == 1)
    return Item(item_id, np.ascontiguousarray(d["rgb"]), depth, valid, float(d["calib"][0, 0]), IBIMS_MAX_DEPTH)


# ---------------------------------------------------------------- MPI Sintel (1024x436, dense depth, flow, occlusions)
# Metrics only: the Sintel license forbids making the data available to third parties.

SINTEL_TAG = 202021.25
SINTEL_MAX_DEPTH = 1000.0  # sky and far background carry huge synthetic depths; excluded from GT metrics
SINTEL_PASS = "final"  # motion blur, defocus and atmospherics: closer to real footage than "clean"


def _sintel_depth_root() -> Path:
    return DATA / "sintel_depth/training"


def _sintel_complete_root() -> Path:
    return DATA / "sintel_complete/training"


def _read_tagged(path: Path, channels: int, dtype=np.float32) -> np.ndarray:
    with path.open("rb") as f:
        tag = np.fromfile(f, np.float32, 1)[0]
        if abs(tag - SINTEL_TAG) > 1e-3:
            raise ValueError(f"bad Sintel tag in {path}")
        w, h = np.fromfile(f, np.int32, 2)
        data = np.fromfile(f, dtype, int(w) * int(h) * channels)
    return data.reshape(int(h), int(w), channels) if channels > 1 else data.reshape(int(h), int(w))


def sintel_cam(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        tag = np.fromfile(f, np.float32, 1)[0]
        if abs(tag - SINTEL_TAG) > 1e-3:
            raise ValueError(f"bad Sintel tag in {path}")
        return np.fromfile(f, np.float64, 9).reshape(3, 3)


def sintel_scenes() -> list[str]:
    return sorted(p.name for p in (_sintel_depth_root() / "depth").iterdir() if p.is_dir())


def sintel_ids() -> list[str]:
    return [f"{s}/{p.stem}" for s in sintel_scenes() for p in sorted((_sintel_depth_root() / "depth" / s).glob("*.dpt"))]


def sintel_item(item_id: str) -> Item:
    scene, frame = item_id.split("/")
    depth = _read_tagged(_sintel_depth_root() / "depth" / scene / f"{frame}.dpt", 1)
    K = sintel_cam(_sintel_depth_root() / "camdata_left" / scene / f"{frame}.cam")
    rgb = np.asarray(Image.open(_sintel_complete_root() / SINTEL_PASS / scene / f"{frame}.png").convert("RGB"))
    valid = np.isfinite(depth) & (depth > 1e-3) & (depth < SINTEL_MAX_DEPTH)
    return Item(item_id, rgb, depth.astype(np.float32), valid, float(K[0, 0]), SINTEL_MAX_DEPTH)


def sintel_flow(item_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Forward flow from this frame to the next and the occlusion mask (True = occluded); None on a scene's last frame."""
    scene, frame = item_id.split("/")
    root = _sintel_complete_root()
    flo = root / "flow" / scene / f"{frame}.flo"
    if not flo.exists():
        return None
    occ = np.asarray(Image.open(root / "occlusions" / scene / f"{frame}.png")) > 127
    return _read_tagged(flo, 2), occ


# ---------------------------------------------------------------- registry and splits

LOADERS = {"kitti": (kitti_ids, kitti_item), "ibims": (ibims_ids, ibims_item), "sintel": (sintel_ids, sintel_item)}


def split_ids(dataset: str, split: str) -> list[str]:
    return (SPLITS / f"{dataset}_{split}.txt").read_text().split()


def iterate(dataset: str, split: str, limit: int | None = None) -> Iterator[Item]:
    _, load = LOADERS[dataset]
    ids = split_ids(dataset, split)
    for item_id in ids[:limit]:
        yield load(item_id)


def make_splits() -> None:
    """Deterministic subsets: ``eval`` every 5th KITTI frame (200), ``floor`` the first 50 of ``eval``;
    iBims-1 ``eval`` all 100 images, ``floor`` every 2nd (50)."""
    SPLITS.mkdir(parents=True, exist_ok=True)
    if _ibims_dir().exists():
        ib = ibims_ids()
        (SPLITS / "ibims_eval.txt").write_text("\n".join(ib) + "\n")
        (SPLITS / "ibims_floor.txt").write_text("\n".join(ib[::2]) + "\n")
        print("ibims", len(ib))
    if (_sintel_depth_root() / "depth").exists() and _sintel_complete_root().exists():
        # Single-image setting as in the paper: every frame of every scene (scenes have up to 50 frames).
        si = sintel_ids()
        (SPLITS / "sintel_eval.txt").write_text("\n".join(si) + "\n")
        (SPLITS / "sintel_floor.txt").write_text("\n".join(si[::20]) + "\n")
        print("sintel", len(si), "scenes", len(sintel_scenes()))
    if not _kitti_dir().exists():
        return
    ids = kitti_ids()
    ev = ids[::5]
    (SPLITS / "kitti_eval.txt").write_text("\n".join(ev) + "\n")
    (SPLITS / "kitti_floor.txt").write_text("\n".join(ev[:50]) + "\n")
    print("kitti", len(ids), "eval", len(ev))


def check() -> None:
    """Self-test before any queue: every split's first and last item loads, with GT coverage and a focal length.
    Exits non-zero on any failure so a broken loader stops the queue instead of failing every config quietly."""
    import sys

    bad = []
    for f in sorted(SPLITS.glob("*_eval.txt")):
        name = f.stem.removesuffix("_eval")
        ids = split_ids(name, "eval")
        for item_id in (ids[0], ids[-1]):
            try:
                it = LOADERS[name][1](item_id)
                cover = float(it.valid.mean())
                ok = it.rgb.ndim == 3 and it.rgb.dtype == np.uint8 and cover > 0.001 and it.f_px and it.f_px > 0
                print(f"{name:7s} {item_id[:60]:60s} rgb {it.rgb.shape} valid {cover:.3f} f {it.f_px:.1f}", "ok" if ok else "BAD")
                if not ok:
                    bad.append(item_id)
            except Exception as e:  # noqa: BLE001
                print(f"{name} {item_id}: {type(e).__name__}: {e}")
                bad.append(item_id)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    import sys

    check() if "--check" in sys.argv else make_splits()
