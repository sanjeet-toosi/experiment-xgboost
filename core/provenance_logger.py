"""Persist execution provenance and replay history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROVENANCE_PATH = ROOT / "logs" / "provenance.json"
REPLAY_HISTORY_PATH = ROOT / "logs" / "replay_history.json"


def _ensure_logs_dir() -> None:
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def _save_json(path: Path, records: list[dict[str, Any]]) -> None:
    _ensure_logs_dir()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def log_execution(
    device: str,
    prediction: float,
    signature: str,
    policy: str,
    event: str = "execution",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "device": device,
        "prediction": prediction,
        "signature": signature,
        "policy": policy,
        **(extra or {}),
    }
    records = _load_json(PROVENANCE_PATH)
    records.append(record)
    _save_json(PROVENANCE_PATH, records)
    return record


def log_replay(
    original_prediction: float,
    replay_prediction: float,
    verified: bool,
    replay_policy: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "replay",
        "original_prediction": original_prediction,
        "replay_prediction": replay_prediction,
        "verified": verified,
        "replay_policy": replay_policy,
        **(extra or {}),
    }
    records = _load_json(REPLAY_HISTORY_PATH)
    records.append(record)
    _save_json(REPLAY_HISTORY_PATH, records)
    log_execution(
        device="REPLAY",
        prediction=replay_prediction,
        signature="",
        policy=replay_policy.get("precision_mode", "strict_fp32"),
        event="replay_reconciled" if verified else "replay_failed",
        extra=extra,
    )
    return record


def load_provenance() -> list[dict[str, Any]]:
    return _load_json(PROVENANCE_PATH)


def load_replay_history() -> list[dict[str, Any]]:
    return _load_json(REPLAY_HISTORY_PATH)


def clear_logs() -> None:
    _save_json(PROVENANCE_PATH, [])
    _save_json(REPLAY_HISTORY_PATH, [])
