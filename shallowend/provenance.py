"""Provenance for every result file: commit, machine, OS, package versions, thermal and power state."""

from __future__ import annotations

import datetime as dt
import importlib.metadata as md
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
# Code and configs are read from REPO (an immutable snapshot on the Mac); results and generated splits go to the
# shared checkout, so a queue keeps one commit stamp even when newer code is synced while it runs.
SHARED = Path(os.environ.get("SHALLOWEND_SHARED", REPO))
RESULTS = SHARED / "results"
PACKAGES = (
    "torch", "torchvision", "coremltools", "timm", "depth_pro_2", "mlx", "mlx-vlm", "mlx-metal",
    "numpy", "safetensors", "huggingface-hub", "av", "pillow",
)


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def git_revision() -> str:
    """Commit the code was synced from (REVISION, written by scripts/remote.sh), else the local HEAD."""
    rev_file = REPO / "REVISION"
    if rev_file.exists():
        return rev_file.read_text().strip()
    rev = _run(["git", "-C", str(REPO), "rev-parse", "HEAD"]) or "unknown"
    dirty = _run(["git", "-C", str(REPO), "status", "--porcelain", "--", "shallowend", "configs", "scripts"])
    return f"{rev}-dirty" if dirty else rev


def package_versions() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def depth_pro_2_commit() -> str | None:
    """The git commit uv installed depth_pro_2 from (direct_url.json), if any."""
    try:
        dist = md.distribution("depth_pro_2")
        info = json.loads(dist.read_text("direct_url.json") or "{}")
        return info.get("vcs_info", {}).get("commit_id")
    except (md.PackageNotFoundError, json.JSONDecodeError):
        return None


def machine() -> dict[str, Any]:
    is_mac = platform.system() == "Darwin"
    info: dict[str, Any] = {
        "hostname_alias": os.environ.get("SHALLOWEND_MACHINE", "goosemini"),  # never the real hostname
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    if is_mac:
        info.update(
            os=f"macOS {_run(['sw_vers', '-productVersion'])} ({_run(['sw_vers', '-buildVersion'])})",
            cpu=_run(["sysctl", "-n", "machdep.cpu.brand_string"]),
            cpu_cores=_run(["sysctl", "-n", "hw.ncpu"]),
            memory_bytes=int(_run(["sysctl", "-n", "hw.memsize"]) or 0),
            iogpu_wired_limit_mb=_run(["sysctl", "-n", "iogpu.wired_limit_mb"]),
            xcode_clt=_run(["pkgutil", "--pkg-info=com.apple.pkg.CLTools_Executables"]),
        )
    return info


def runtime_state() -> dict[str, Any]:
    """Power source and thermal state at the time of the run (Mac only)."""
    if platform.system() != "Darwin":
        return {}
    batt = _run(["pmset", "-g", "batt"]) or ""
    therm = _run(["pmset", "-g", "therm"]) or ""
    load = os.getloadavg()
    return {
        "power_source": "AC" if "AC Power" in batt else ("battery" if batt else None),
        "thermal": " ".join(therm.split()) or None,
        "loadavg_1_5_15": [round(x, 2) for x in load],
    }


def stamp(**extra: Any) -> dict[str, Any]:
    """The provenance block every result file starts with."""
    return {
        "git_commit": git_revision(),
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": machine(),
        "runtime_state": runtime_state(),
        "packages": package_versions(),
        "depth_pro_2_commit": depth_pro_2_commit(),
        **extra,
    }


_PATH_PATTERNS = [
    (re.compile(r"/(?:private/)?var/folders/[^\s\\\"',]+"), "<tmp>"),
    (re.compile(r"/Users/[^/\s\"']+"), "~"),
    (re.compile(r"/home/[^/\s\"']+"), "~"),
]


def scrub(text: str) -> str:
    """Replace per-user home and temp paths in result text (published files carry no host paths)."""
    for pattern, repl in _PATH_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def write_result(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a result JSON atomically (runners skip configs whose file exists, so no partial files)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(scrub(json.dumps(payload, indent=1, sort_keys=False, default=_default)) + "\n")
    tmp.replace(path)
    return path


def _default(obj: Any) -> Any:
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


if __name__ == "__main__":
    print(json.dumps(stamp(), indent=1))
