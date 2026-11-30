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
SPLITS = Path(__file__).resolve().parents[1] / "configs/splits"

KITTI_MAX_DEPTH = 80.0  # standard KITTI evaluation cap


@dataclass
class Item:
    id: str
    rgb: np.ndarray
    depth: np.ndarray | None
    valid: np.ndarray | None
    f_px: float | None


# ---------------------------------------------------------------- KITTI depth val_selection_cropped (352x1216)


def _kitti_dir() -> Path:
    return DATA / "kitti_val_selection/depth_selection/val_selection_cropped"


def kitti_ids() -> list[str]:
    return sorted(p.name.replace("_image_", "_X_").removesuffix(".png") for p in (_kitti_dir() / "image").glob("*.png"))


def kitti_item(item_id: str) -> Item:
    d = _kitti_dir()
    img = d / "image" / (item_id.replace("_X_", "_image_") + ".png")
    gt = d / "groundtruth_depth" / (item_id.replace("_X_", "_groundtruth_depth_") + ".png")
    K = np.loadtxt(d / "intrinsics" / (item_id.replace("_X_", "_image_") + ".txt")).reshape(3, 3)
    rgb = np.asarray(Image.open(img).convert("RGB"))
    depth = np.asarray(Image.open(gt), dtype=np.float32) / 256.0
    valid = (depth > 1e-3) & (depth <= KITTI_MAX_DEPTH)
    return Item(item_id, rgb, depth, valid, float(K[0, 0]))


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
    return Item(item_id, np.ascontiguousarray(d["rgb"]), depth, valid, float(d["calib"][0, 0]))


# ---------------------------------------------------------------- registry and splits

LOADERS = {"kitti": (kitti_ids, kitti_item), "ibims": (ibims_ids, ibims_item)}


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
    if not _kitti_dir().exists():
        return
    ids = kitti_ids()
    ev = ids[::5]
    (SPLITS / "kitti_eval.txt").write_text("\n".join(ev) + "\n")
    (SPLITS / "kitti_floor.txt").write_text("\n".join(ev[:50]) + "\n")
    print("kitti", len(ids), "eval", len(ev))


if __name__ == "__main__":
    make_splits()
