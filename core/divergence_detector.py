"""CPU vs GPU execution equivalence checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DivergenceResult:
    diverged: bool
    prediction_delta: float
    cpu_decision: bool
    gpu_decision: bool
    threshold_crossing: bool
    signature_mismatch: bool
    reasons: list[str]


def detect_divergence(
    cpu_prediction: float,
    gpu_prediction: float,
    threshold: float,
    decision_threshold: float = 0.5,
    cpu_signature: str | None = None,
    gpu_signature: str | None = None,
) -> DivergenceResult:
    prediction_delta = abs(cpu_prediction - gpu_prediction)
    cpu_decision = cpu_prediction >= decision_threshold
    gpu_decision = gpu_prediction >= decision_threshold
    threshold_crossing = cpu_decision != gpu_decision
    signature_mismatch = (
        cpu_signature is not None
        and gpu_signature is not None
        and cpu_signature != gpu_signature
    )

    reasons: list[str] = []
    if prediction_delta > threshold:
        reasons.append(f"prediction_delta ({prediction_delta:.6f}) > threshold ({threshold})")
    if threshold_crossing:
        reasons.append("decision threshold crossing (approve vs manual review)")
    if signature_mismatch:
        reasons.append("reproducibility signature mismatch")

    diverged = bool(reasons)
    return DivergenceResult(
        diverged=diverged,
        prediction_delta=prediction_delta,
        cpu_decision=cpu_decision,
        gpu_decision=gpu_decision,
        threshold_crossing=threshold_crossing,
        signature_mismatch=signature_mismatch,
        reasons=reasons,
    )


def result_to_dict(result: DivergenceResult) -> dict[str, Any]:
    return {
        "diverged": result.diverged,
        "prediction_delta": result.prediction_delta,
        "cpu_decision": result.cpu_decision,
        "gpu_decision": result.gpu_decision,
        "threshold_crossing": result.threshold_crossing,
        "signature_mismatch": result.signature_mismatch,
        "reasons": result.reasons,
    }
