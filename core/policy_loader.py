"""Load and expose Scanzer execution policy from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policies.yaml"


def load_policy(path: str | Path | None = None) -> dict[str, Any]:
    policy_path = Path(path) if path else DEFAULT_POLICY_PATH
    with open(policy_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return raw["scanzer_execution_policy"]


def get_nested(policy: dict, *keys: str, default: Any = None) -> Any:
    node = policy
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node
