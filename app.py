#!/usr/bin/env python3
"""
Scanzer MVP — simple demo UI (auto device: CUDA / MPS / CPU)
Run: streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.divergence_detector import detect_divergence, result_to_dict
from core.environment_info import get_demo_labels, get_demo_mode, get_full_system_report
from core.policy_loader import get_nested, load_policy
from core.provenance_logger import clear_logs, load_provenance, log_execution
from core.replay_engine import run_replay, should_trigger_replay
from dashboard.components import (
    render_demo_mode_banner,
    render_environment_panel,
    render_provenance_compact,
    render_replay_result,
    render_run_card,
    render_status_banner,
)
from inference.inference_accelerator import run_accelerator_inference
from inference.inference_cpu import run_cpu_inference

st.set_page_config(page_title="Scanzer Demo", layout="centered")

for key in ("path_a_ctx", "path_b_ctx", "divergence", "replay_ctx", "replay_verified"):
    if key not in st.session_state:
        st.session_state[key] = None

policy = load_policy()
profile = get_nested(policy, "metadata", "profile_name", default="regulated_finance_demo")
threshold = float(
    get_nested(policy, "verification_controls", "divergence_threshold", "active", default=0.0001)
)
decision_threshold = float(
    get_nested(policy, "output_controls", "decision_threshold", "active", default=0.5)
)
model_path = str(ROOT / "models" / "credit_model.json")
borderline_path = ROOT / "dataset" / "borderline_samples.csv"

demo_mode = get_demo_mode()
label_a, label_b, compare_hint = get_demo_labels()

st.title("Scanzer")
st.caption("Governed AI execution · auto device (CUDA / MPS / CPU)")
render_demo_mode_banner(demo_mode, compare_hint)

if not Path(model_path).exists():
    st.error("Train the model first: `python training/train_model.py`")
    st.stop()

if borderline_path.exists():
    borderline_df = pd.read_csv(borderline_path)
else:
    borderline_df = pd.DataFrame()
    st.warning("No borderline samples. Run training first.")
    st.stop()

labels = [
    f"Sample {i} — p≈{borderline_df.iloc[i].get('_pred_proba', 0):.3f}"
    for i in range(len(borderline_df))
]
c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    sample_idx = st.selectbox("Borderline applicant", range(len(borderline_df)), format_func=lambda i: labels[i])
with c2:
    run_demo = st.button("Run demo", type="primary", use_container_width=True)
with c3:
    run_replay_btn = st.button("Replay", use_container_width=True)


def get_sample():
    row = borderline_df.iloc[sample_idx].drop(labels=["_pred_proba", "_test_index"], errors="ignore")
    sid = int(borderline_df.iloc[sample_idx].get("_test_index", sample_idx))
    return row, sid


if run_demo:
    sample, sid = get_sample()
    st.session_state.path_a_ctx = run_accelerator_inference(sample, model_path, policy, sid)
    if demo_mode == "cpu_governance":
        st.session_state.path_b_ctx = run_cpu_inference(
            sample, model_path, policy, sid, strict=True, device_label="CPU_STRICT"
        )
    else:
        st.session_state.path_b_ctx = run_cpu_inference(
            sample, model_path, policy, sid, device_label="CPU"
        )

    a, b = st.session_state.path_a_ctx, st.session_state.path_b_ctx
    st.session_state.divergence = detect_divergence(
        b.prediction, a.prediction, threshold, decision_threshold, b.signature, a.signature
    )
    log_execution(
        "SYSTEM",
        a.prediction,
        "",
        profile,
        event="divergence_detected" if st.session_state.divergence.diverged else "equivalence_verified",
        extra={**result_to_dict(st.session_state.divergence), "demo_mode": demo_mode},
    )
    st.session_state.replay_ctx = None
    st.session_state.replay_verified = None

if run_replay_btn and st.session_state.divergence:
    if should_trigger_replay(st.session_state.divergence, policy):
        sample, sid = get_sample()
        ref = (st.session_state.path_a_ctx or st.session_state.path_b_ctx).prediction
        ctx, verified = run_replay(sample, policy, model_path, ref, sid)
        st.session_state.replay_ctx = ctx
        st.session_state.replay_verified = verified
    else:
        st.toast("No divergence — replay not needed")

render_status_banner(st.session_state.divergence, demo_mode)

col_a, col_b = st.columns(2)
with col_a:
    render_run_card(label_a, st.session_state.path_a_ctx)
with col_b:
    render_run_card(label_b, st.session_state.path_b_ctx)

render_replay_result(st.session_state.replay_ctx, st.session_state.replay_verified)

with st.expander("Environment & model config", expanded=False):
    render_environment_panel(get_full_system_report())

with st.expander("Audit log"):
    render_provenance_compact(load_provenance())
    if st.button("Clear log"):
        clear_logs()
        for key in ("path_a_ctx", "path_b_ctx", "divergence", "replay_ctx", "replay_verified"):
            st.session_state[key] = None
        st.rerun()

with st.expander("Demo talking points"):
    st.markdown(
        f"""
**Auto device:** {compare_hint}

**Flow:** {label_a} vs {label_b} → equivalence → replay → audit log

**Colab/Ubuntu:** CUDA is picked automatically for XGBoost GPU training/inference.

**Mac Apple Silicon:** MPS is detected; XGBoost uses CPU (no MPS kernel in XGBoost).
        """
    )
