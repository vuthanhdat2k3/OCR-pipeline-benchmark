from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from mineru_stage_bench import __version__


def _env_snapshot(prefixes: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in os.environ.items():
        if any(k.startswith(p) for p in prefixes):
            out[k] = v
    return dict(sorted(out.items()))


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mineru_git_revision(mineru_dir: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(mineru_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def mineru_package_version() -> str | None:
    try:
        from mineru.version import __version__ as mv

        return str(mv)
    except Exception:
        return None


def nvidia_driver_via_nvml() -> str | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return str(pynvml.nvmlSystemGetDriverVersion())
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def build_run_config(
    *,
    cli_args: dict[str, Any],
    manifest_path: Path | None,
    mineru_dir: Path,
    workspace_dir: Path,
) -> dict[str, Any]:
    torch_version: str | None
    torch_cuda: str | None
    try:
        import torch

        torch_version = str(torch.__version__)
        torch_cuda = str(torch.version.cuda) if torch.version.cuda else None
    except Exception:
        torch_version = None
        torch_cuda = None

    uv_lock = mineru_dir / "uv.lock"
    uv_lock_mtime: float | None
    try:
        uv_lock_mtime = uv_lock.stat().st_mtime
    except Exception:
        uv_lock_mtime = None

    gpu_models: list[str] = []
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                gpu_models.append(str(pynvml.nvmlDeviceGetName(h)))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    return {
        "runner_version": __version__,
        "cli_args": cli_args,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
        "mineru_dir": str(mineru_dir),
        "mineru_git_revision": mineru_git_revision(mineru_dir),
        "mineru_package_version": mineru_package_version(),
        "uv_lock_path": str(uv_lock),
        "uv_lock_mtime": uv_lock_mtime,
        "workspace_dir": str(workspace_dir),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "torch_version": torch_version,
        "torch_cuda": torch_cuda,
        "nvidia_driver_version": nvidia_driver_via_nvml(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_models": gpu_models,
        "env_mineru_cuda_nvidia": _env_snapshot(("MINERU_", "CUDA_", "NVIDIA_")),
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
