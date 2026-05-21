"""Collect platform, Python, CUDA/MPS, GPU, and model configuration."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

from core.device_resolver import get_compute_device

ROOT = Path(__file__).resolve().parent.parent
MODEL_CONFIG_PATH = ROOT / "models" / "model_config.json"
MODEL_PATH = ROOT / "models" / "credit_model.json"


def _xgboost_build_info() -> dict[str, Any]:
    try:
        import xgboost as xgb

        raw = xgb.build_info()
        return {
            "xgboost_version": xgb.__version__,
            "xgboost_use_cuda": raw.get("USE_CUDA", False),
            "xgboost_use_openmp": raw.get("USE_OPENMP", False),
        }
    except Exception as exc:
        return {"xgboost_error": str(exc)}


def get_runtime_environment() -> dict[str, Any]:
    """Platform + Python + auto-detected accelerator snapshot."""
    dev = get_compute_device()
    xgb_info = _xgboost_build_info()

    try:
        import torch

        torch_version = torch.__version__
    except ImportError:
        torch_version = None

    device_label = dev.accelerator
    if dev.gpu_name:
        device_label = f"{dev.accelerator} ({dev.gpu_name})"

    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "python_version": sys.version.split()[0],
        "python_full": sys.version.replace("\n", " ").strip(),
        "pytorch_version": torch_version,
        "device": device_label,
        "accelerator": dev.accelerator,
        "xgboost_device": dev.xgboost_device,
        "cuda_available": dev.cuda_available,
        "mps_available": dev.mps_available,
        "cuda_version": dev.cuda_version,
        "gpu_name": dev.gpu_name,
        "demo_mode": dev.demo_mode,
        "device_note": dev.note,
        **xgb_info,
    }


def load_model_config() -> dict[str, Any]:
    if MODEL_CONFIG_PATH.exists():
        with open(MODEL_CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_booster_summary() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        return {"model_file": None}
    try:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(MODEL_PATH))
        cfg = booster.save_config()
        config = json.loads(cfg) if cfg else {}
        learner = config.get("learner", {})
        grad_booster = learner.get("gradient_booster", {})
        gbtree = grad_booster.get("gbtree_train_param", {})
        return {
            "model_file": MODEL_PATH.name,
            "num_features": booster.num_features(),
            "num_trees": len(booster.get_dump()),
            "booster": grad_booster.get("name", "unknown"),
            "tree_method": gbtree.get("tree_method", "unknown"),
            "max_depth": gbtree.get("max_depth"),
        }
    except Exception as exc:
        return {"model_file": MODEL_PATH.name, "load_error": str(exc)}


def cuda_hardware_available() -> bool:
    return get_compute_device().accelerator == "cuda"


def get_demo_mode() -> str:
    return get_compute_device().demo_mode


def get_demo_labels() -> tuple[str, str, str]:
    """UI labels for path A, path B, and banner hint."""
    dev = get_compute_device()
    if dev.accelerator == "cuda":
        return (
            "CUDA GPU",
            "CPU",
            "Auto-detected **NVIDIA CUDA** — XGBoost GPU vs CPU comparison.",
        )
    if dev.accelerator == "mps":
        return (
            "MPS (Apple GPU)",
            "CPU reference",
            "Auto-detected **Apple MPS**. XGBoost runs on CPU; MPS applies to PyTorch stacks. "
            "Comparing accelerator-labeled vs strict CPU governance path.",
        )
    return (
        "Primary inference",
        "Strict replay (CPU)",
        "No GPU detected — comparing two governed **CPU** execution paths.",
    )


def get_full_system_report() -> dict[str, Any]:
    dev = get_compute_device()
    runtime = get_runtime_environment()
    return {
        "runtime": runtime,
        "compute_device": dev.to_dict(),
        "demo_mode": dev.demo_mode,
        "cuda_hardware_available": dev.accelerator == "cuda",
        "mps_available": dev.mps_available,
        "model_config": load_model_config(),
        "model_artifact": load_booster_summary(),
    }
