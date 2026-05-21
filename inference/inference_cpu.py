"""CPU governed inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from core.execution_context import ExecutionContext
from core.policy_loader import get_nested, load_policy
from core.provenance_logger import log_execution
from core.signature_engine import generate_signature
from inference.inference_utils import load_booster, predict_proba, prepare_features

ROOT = Path(__file__).resolve().parent.parent


def run_cpu_inference(
    sample: pd.Series,
    model_path: str | None = None,
    policy: dict[str, Any] | None = None,
    sample_id: int | None = None,
    strict: bool = False,
    device_label: str = "CPU",
    log_provenance: bool = True,
) -> ExecutionContext:
    policy = policy or load_policy()
    profile = get_nested(policy, "metadata", "profile_name", default="regulated_finance_demo")
    precision = (
        "strict_fp32"
        if strict
        else get_nested(policy, "numerical_controls", "precision_mode", "active", default="FP32")
    )

    booster = load_booster(model_path or str(ROOT / "models" / "credit_model.json"))
    features = prepare_features(sample)
    predictor = "cpu_predictor"
    prediction = predict_proba(booster, features, predictor)

    ctx = ExecutionContext(
        device=device_label,
        precision=precision,
        policy_profile=profile,
        sample_id=sample_id,
        prediction=prediction,
        extra={
            "predictor": predictor,
            "strict": strict,
            "hardware": "cpu",
            "path": "strict_replay" if strict else "primary",
        },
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
            event="cpu_execution" if device_label == "CPU" else "replay_execution",
            extra={"sample_id": sample_id, "decision": ctx.decision},
        )
    return ctx
