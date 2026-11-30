"""Load Depth Pro 2 through the official package, with a recorded precision and device."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from depth_pro_2 import create_model_and_transforms

SIZES = {"S": "depthpro2-s", "B": "depthpro2-b", "L": "depthpro2-l", "H": "depthpro2-h"}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
ROOT = Path(os.environ.get("SHALLOWEND_ROOT", Path.home() / "shallowend"))
OFFICIAL_REPO = ROOT / "ml-depth-pro-2"


def load_torch(size: str, device: str = "cpu", precision: str = "fp32"):
    """Official model and transform. ``precision`` is the autocast dtype (fp32 = no autocast), as in the CLI."""
    if "TORCH_HOME" not in os.environ:  # checkpoints live under $SHALLOWEND_ROOT/torch/hub/checkpoints
        os.environ["TORCH_HOME"] = str(ROOT / "torch")
    model, transform = create_model_and_transforms(SIZES[size], device=device, precision=DTYPES[precision])
    return model, transform


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()
