"""Execution context for a single governed inference run."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class ExecutionContext:
    device: str
    precision: str
    policy_profile: str
    model_version: str = "credit_model.json"
    sample_id: int | None = None
    prediction: float | None = None
    signature: str | None = None
    decision: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extra: dict[str, Any] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "precision": self.precision,
            "policy": self.policy_profile,
            "model_version": self.model_version,
            "timestamp": self.timestamp,
            "sample_id": self.sample_id,
            **self.extra,
        }

    def decision_label(self, threshold: float = 0.5) -> str:
        if self.prediction is None:
            return "UNKNOWN"
        return "APPROVE" if self.prediction >= threshold else "MANUAL_REVIEW"
