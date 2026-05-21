"""Accelerator-path inference (CUDA GPU, or MPS-labeled CPU for XGBoost on Mac)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.device_resolver import get_compute_device
from core.execution_context import ExecutionContext
from inference.inference_cpu import run_cpu_inference
from inference.inference_gpu import run_gpu_inference


def run_accelerator_inference(
    sample: pd.Series,
    model_path: str | None = None,
    policy: dict[str, Any] | None = None,
    sample_id: int | None = None,
    log_provenance: bool = True,
) -> ExecutionContext:
    """Auto-pick CUDA GPU, MPS (CPU backend), or CPU based on host."""
    dev = get_compute_device()

    if dev.accelerator == "cuda":
        ctx = run_gpu_inference(sample, model_path, policy, sample_id, log_provenance)
        ctx.extra["accelerator"] = "cuda"
        ctx.extra["hardware"] = "cuda"
        return ctx

    label = "MPS" if dev.accelerator == "mps" else "CPU"
    ctx = run_cpu_inference(
        sample,
        model_path,
        policy,
        sample_id,
        device_label=label,
        log_provenance=log_provenance,
    )
    ctx.extra["accelerator"] = dev.accelerator
    ctx.extra["hardware"] = dev.accelerator
    ctx.extra["xgboost_device"] = dev.xgboost_device
    ctx.extra["note"] = dev.note
    return ctx
