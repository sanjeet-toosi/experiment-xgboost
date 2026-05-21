"""SHA256 reproducibility signatures for governed execution."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def generate_signature(
    prediction: float,
    metadata: dict[str, Any],
    policy: dict[str, Any],
) -> str:
    payload = {
        "prediction": round(float(prediction), 8),
        "metadata": metadata,
        "policy": policy.get("metadata", {}).get("profile_name", "unknown"),
    }
    payload_str = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(payload_str.encode()).hexdigest()
