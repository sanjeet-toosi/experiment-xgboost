"""Governed replay orchestration (inference-only, strict FP32 on CPU)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from core.divergence_detector import DivergenceResult
from core.execution_context import ExecutionContext
from core.policy_loader import get_nested
from core.provenance_logger import log_replay
from core.signature_engine import generate_signature
from inference.inference_cpu import run_cpu_inference


def build_replay_policy(policy: dict[str, Any]) -> dict[str, Any]:
    replay = get_nested(policy, "replay_controls", "replay_policy", default={})
    return {
        "precision_mode": get_nested(replay, "precision_mode", "active", default="strict_fp32"),
        "deterministic_kernels": get_nested(
            replay, "deterministic_kernels", "enforced", default=True
        ),
        "fallback_device": get_nested(replay, "fallback_device", "active", default="CPU"),
    }


def should_trigger_replay(
    divergence: DivergenceResult,
    policy: dict[str, Any],
) -> bool:
    if not divergence.diverged:
        return False
    triggers = get_nested(policy, "replay_controls", "replay_trigger", default=[])
    if "signature_mismatch" in triggers and divergence.signature_mismatch:
        return True
    if "threshold_crossing" in triggers and divergence.threshold_crossing:
        return True
    if "signature_mismatch" in triggers and divergence.prediction_delta > 0:
        return True
    return divergence.diverged


def run_replay(
    sample: pd.Series | np.ndarray,
    policy: dict[str, Any],
    model_path: str,
    reference_prediction: float,
    sample_id: int | None = None,
) -> tuple[ExecutionContext, bool]:
    """Re-run inference under replay policy (CPU, strict settings)."""
    replay_policy = build_replay_policy(policy)
    profile = get_nested(policy, "metadata", "profile_name", default="regulated_finance_demo")

    ctx = run_cpu_inference(
        sample=sample,
        model_path=model_path,
        policy=policy,
        sample_id=sample_id,
        strict=True,
        device_label="REPLAY_CPU",
    )
    ctx.extra["replay_policy"] = replay_policy

    threshold = get_nested(
        policy, "verification_controls", "divergence_threshold", "active", default=0.0001
    )
    delta = abs(ctx.prediction - reference_prediction)
    verified = delta <= threshold

    log_replay(
        original_prediction=reference_prediction,
        replay_prediction=ctx.prediction,
        verified=verified,
        replay_policy=replay_policy,
        extra={"sample_id": sample_id, "prediction_delta": delta},
    )
    return ctx, verified
