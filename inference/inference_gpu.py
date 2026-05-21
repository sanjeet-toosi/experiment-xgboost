"""CUDA GPU governed inference (NVIDIA only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from core.device_resolver import get_compute_device
from core.execution_context import ExecutionContext
from core.policy_loader import get_nested, load_policy
from core.provenance_logger import log_execution
from core.signature_engine import generate_signature
from inference.inference_utils import load_booster, predict_proba, prepare_features

ROOT = Path(__file__).resolve().parent.parent


def run_gpu_inference(
    sample: pd.Series,
    model_path: str | None = None,
    policy: dict[str, Any] | None = None,
    sample_id: int | None = None,
    log_provenance: bool = True,
) -> ExecutionContext:
    dev = get_compute_device()
    if dev.accelerator != "cuda":
        raise RuntimeError(
            f"No CUDA GPU for XGBoost (detected: {dev.accelerator}). "
            "Use run_accelerator_inference() for auto device selection."
        )

    policy = policy or load_policy()
    profile = get_nested(policy, "metadata", "profile_name", default="regulated_finance_demo")
    precision = get_nested(
        policy, "numerical_controls", "precision_mode", "active", default="FP32"
    )

    booster = load_booster(model_path or str(ROOT / "models" / "credit_model.json"))
    features = prepare_features(sample)
    predictor = dev.predictor_gpu
    prediction = predict_proba(booster, features, predictor)

    ctx = ExecutionContext(
        device="CUDA",
        precision=precision,
        policy_profile=profile,
        sample_id=sample_id,
        prediction=prediction,
        extra={"predictor": predictor, "hardware": "cuda", "accelerator": "cuda"},
    )
    ctx.signature = generate_signature(prediction, ctx.metadata(), policy)
    ctx.decision = ctx.decision_label(
        get_nested(policy, "output_controls", "decision_threshold", "active", default=0.5)
    )

    if log_provenance and get_nested(
        policy, "provenance_controls", "provenance_storage", "enabled", default=True
    ):
        log_execution(
            device=ctx.device,
            prediction=prediction,
            signature=ctx.signature,
            policy=profile,
            event="accelerator_execution",
            extra={"sample_id": sample_id, "decision": ctx.decision, "predictor": predictor},
        )
    return ctx
