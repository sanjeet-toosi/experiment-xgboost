"""
Auto-detect compute device: CUDA (Linux/Colab) > MPS (Apple Silicon) > CPU.

XGBoost only accelerates via CUDA (device='cuda'). MPS is detected for the
system GPU and shown in the UI; XGBoost still uses CPU on Mac unless CUDA is present.
"""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ComputeDevice:
    """Resolved device for training, inference, and UI."""

    # Best accelerator for this machine: cuda | mps | cpu
    accelerator: str
    # What XGBoost can actually use: cuda | cpu
    xgboost_device: str
    tree_method: str
    predictor_gpu: str
    predictor_cpu: str
    gpu_name: str | None
    cuda_available: bool
    mps_available: bool
    cuda_version: str | None
    demo_mode: str  # hardware_accelerator_cpu | cpu_governance
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accelerator": self.accelerator,
            "xgboost_device": self.xgboost_device,
            "tree_method": self.tree_method,
            "predictor_gpu": self.predictor_gpu,
            "predictor_cpu": self.predictor_cpu,
            "gpu_name": self.gpu_name,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
            "cuda_version": self.cuda_version,
            "demo_mode": self.demo_mode,
            "note": self.note,
        }


def _nvidia_smi() -> dict[str, str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            parts = out.stdout.strip().split("\n")[0].split(",")
            return {
                "gpu_name": parts[0].strip(),
                "driver": parts[1].strip() if len(parts) > 1 else None,
            }
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return {}


def _torch_devices() -> dict[str, Any]:
    try:
        import torch

        cuda = torch.cuda.is_available()
        mps = bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
        info: dict[str, Any] = {
            "torch_version": torch.__version__,
            "cuda_available": cuda,
            "mps_available": mps,
            "cuda_version": torch.version.cuda if cuda else None,
            "gpu_name": None,
        }
        if cuda:
            info["gpu_name"] = torch.cuda.get_device_name(0)
        elif mps:
            info["gpu_name"] = "Apple Silicon (MPS)"
        return info
    except ImportError:
        return {
            "torch_version": None,
            "cuda_available": False,
            "mps_available": False,
        }


def _xgboost_cuda_build() -> bool:
    try:
        import xgboost as xgb

        return bool(xgb.build_info().get("USE_CUDA", False))
    except Exception:
        return False


def _probe_xgboost_cuda() -> bool:
    """Runtime check: can XGBoost actually train on CUDA here?"""
    if not _xgboost_cuda_build():
        return False
    torch_cuda = _torch_devices().get("cuda_available", False)
    nvidia = _nvidia_smi()
    return bool(torch_cuda or nvidia.get("gpu_name"))


def resolve_compute_device() -> ComputeDevice:
    """
    Pick device automatically based on where code is running.

    Priority: CUDA (Colab, Ubuntu+NVIDIA) > MPS (Mac Apple Silicon) > CPU
    """
    torch_info = _torch_devices()
    nvidia = _nvidia_smi()
    xgb_cuda_build = _xgboost_cuda_build()
    xgb_cuda_works = _probe_xgboost_cuda()

    cuda_available = bool(
        torch_info.get("cuda_available") or nvidia.get("gpu_name")
    )
    mps_available = bool(torch_info.get("mps_available"))

    # Apple Silicon without torch: heuristic
    if not mps_available and platform.system() == "Darwin" and platform.machine() == "arm64":
        mps_available = True
        if not torch_info.get("gpu_name"):
            torch_info["gpu_name"] = "Apple Silicon (Metal)"

    cuda_version = torch_info.get("cuda_version") or nvidia.get("driver")

    if xgb_cuda_works:
        return ComputeDevice(
            accelerator="cuda",
            xgboost_device="cuda",
            tree_method="hist",  # device=cuda uses hist internally in xgb 2.x
            predictor_gpu="gpu_predictor",
            predictor_cpu="cpu_predictor",
            gpu_name=torch_info.get("gpu_name") or nvidia.get("gpu_name"),
            cuda_available=True,
            mps_available=mps_available,
            cuda_version=str(cuda_version) if cuda_version else None,
            demo_mode="hardware_accelerator_cpu",
            note="NVIDIA CUDA — XGBoost GPU vs CPU cross-check enabled.",
        )

    if mps_available:
        return ComputeDevice(
            accelerator="mps",
            xgboost_device="cpu",
            tree_method="hist",
            predictor_gpu="cpu_predictor",
            predictor_cpu="cpu_predictor",
            gpu_name=torch_info.get("gpu_name") or "Apple Silicon (MPS)",
            cuda_available=False,
            mps_available=True,
            cuda_version=None,
            demo_mode="hardware_accelerator_cpu",
            note=(
                "Apple MPS GPU detected. XGBoost has no MPS backend — "
                "inference uses CPU; PyTorch/other stacks can use MPS."
            ),
        )

    return ComputeDevice(
        accelerator="cpu",
        xgboost_device="cpu",
        tree_method="hist",
        predictor_gpu="cpu_predictor",
        predictor_cpu="cpu_predictor",
        gpu_name=None,
        cuda_available=cuda_available,
        mps_available=False,
        cuda_version=str(cuda_version) if cuda_version else None,
        demo_mode="cpu_governance",
        note="No GPU accelerator — primary vs strict CPU governance paths.",
    )


# Module-level cache (resolved once per process)
_DEVICE: ComputeDevice | None = None


def get_compute_device() -> ComputeDevice:
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = resolve_compute_device()
    return _DEVICE
