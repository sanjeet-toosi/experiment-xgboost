"""Simple Streamlit UI helpers for Scanzer demo."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.divergence_detector import DivergenceResult
from core.execution_context import ExecutionContext


def _sig(sig: str | None) -> str:
    return (sig or "")[:10].upper() or "—"


def render_demo_mode_banner(demo_mode: str, hint: str) -> None:
    if demo_mode == "hardware_accelerator_cpu":
        st.success(hint)
    else:
        st.warning(hint)


def render_run_card(label: str, ctx: ExecutionContext | None) -> None:
    """Compact execution result card with actual device/predictor."""
    st.markdown(f"**{label}**")
    if ctx is None:
        st.caption("Not run yet")
        return
    pred = ctx.prediction or 0.0
    decision = ctx.decision or ctx.decision_label()
    color = "#22c55e" if decision == "APPROVE" else "#f59e0b"
    predictor = ctx.extra.get("predictor", "—")
    hardware = ctx.extra.get("hardware", ctx.device.lower())
    st.markdown(
        f'<p style="font-size:2rem;font-weight:700;margin:0">{pred:.4f}</p>'
        f'<p style="color:{color};font-weight:600;margin:0.25rem 0">{decision}</p>'
        f'<p style="font-size:0.85rem;color:#888">'
        f'device {ctx.device} · {hardware} · {predictor}<br>sig {_sig(ctx.signature)}</p>',
        unsafe_allow_html=True,
    )


def render_status_banner(result: DivergenceResult | None, demo_mode: str) -> None:
    """Single center status — pass/fail."""
    if result is None:
        if demo_mode == "hardware_accelerator_cpu":
            st.info("Select a sample and click **Run demo** to compare accelerator vs CPU paths.")
        else:
            st.info("Select a sample and click **Run demo** to compare primary vs strict CPU paths.")
        return
    if result.diverged:
        st.error(
            f"**Equivalence failed** · Δ = {result.prediction_delta:.6f} · "
            + ("decisions differ · " if result.threshold_crossing else "")
            + ("signatures differ" if result.signature_mismatch else "")
        )
    else:
        st.success(f"**Equivalence verified** · Δ = {result.prediction_delta:.6f}")


def render_replay_result(
    replay_ctx: ExecutionContext | None,
    verified: bool | None,
) -> None:
    if replay_ctx is None:
        return
    if verified:
        st.success(f"Replay verified · prediction {replay_ctx.prediction:.4f}")
    else:
        st.warning(f"Replay completed · prediction {replay_ctx.prediction:.4f} (review)")


def render_environment_panel(report: dict[str, Any]) -> None:
    """Platform, Python, CUDA, GPU, and model configuration."""
    runtime = report.get("runtime", {})
    model_cfg = report.get("model_config", {})
    artifact = report.get("model_artifact", {})

    st.markdown("**Runtime environment**")
    compute = report.get("compute_device", {})
    demo_mode = report.get("demo_mode", "—")
    st.caption(f"Demo mode: **{demo_mode}** · accelerator: **{compute.get('accelerator', '—')}**")
    cols = st.columns(2)
    rows_left = [
        ("Platform", runtime.get("platform")),
        ("Python", runtime.get("python_version")),
        ("PyTorch", runtime.get("pytorch_version") or "—"),
        ("Selected accelerator", compute.get("accelerator") or runtime.get("accelerator")),
        ("XGBoost device", compute.get("xgboost_device") or runtime.get("xgboost_device")),
    ]
    rows_right = [
        ("CUDA available", str(runtime.get("cuda_available", False)).lower()),
        ("MPS available", str(report.get("mps_available", runtime.get("mps_available", False))).lower()),
        ("CUDA version", runtime.get("cuda_version") or "—"),
        ("GPU name", runtime.get("gpu_name") or "—"),
        ("XGBoost", runtime.get("xgboost_version")),
        ("XGBoost CUDA build", str(runtime.get("xgboost_use_cuda", False)).lower()),
    ]
    with cols[0]:
        for label, val in rows_left:
            st.text(f"{label}: {val}")
    with cols[1]:
        for label, val in rows_right:
            st.text(f"{label}: {val}")

    st.markdown("**Model config**")
    if model_cfg:
        summary = {
            "dataset": model_cfg.get("dataset"),
            "target": model_cfg.get("target"),
            "train_device": model_cfg.get("train_device"),
            "tree_method": model_cfg.get("tree_method"),
            "predictor": model_cfg.get("predictor"),
            "n_features": model_cfg.get("n_features"),
            "n_rows": model_cfg.get("n_rows"),
            "metrics": model_cfg.get("metrics"),
        }
        st.json(summary)
        with st.expander("Hyperparameters"):
            st.json(model_cfg.get("hyperparameters", {}))
    elif artifact:
        st.json(artifact)
    else:
        st.caption("Run `python training/train_model.py` to generate model_config.json")


def render_provenance_compact(records: list[dict[str, Any]]) -> None:
    if not records:
        st.caption("No events logged yet.")
        return
    df = pd.DataFrame(records)
    cols = [c for c in ["timestamp", "event", "device", "prediction"] if c in df.columns]
    st.dataframe(df[cols].tail(8), use_container_width=True, hide_index=True)
