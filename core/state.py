"""Shared Streamlit session state for the investigation workflow."""
from __future__ import annotations

from typing import Any

import streamlit as st

DEFAULTS: dict[str, Any] = {
    # Module A
    "doc": None,
    "chunks": [],
    "chunk_engine": None,
    "chunk_warnings": [],
    "embedder": None,
    "retriever": None,
    "retrieved": [],
    "retrieval_query": None,
    "all_scores": None,
    "embedding_projection": None,
    "summary": None,
    "baseline_summary": None,
    "verification": None,
    "baseline_verification": None,
    "evaluation": None,
    "multi_evaluation": None,
    "benchmark": None,
    # Module C
    "event_meta": None,
    "geocode": None,
    "rainfall_bundle": None,
    "rainfall_findings": [],
    # Module B
    "image_path": None,
    "segmentation": None,
    "references": [],
    "geometry": None,
    "monte_carlo": None,
    "llm_ensemble": {},
    "coco_candidates": [],
    "coco_proposals": [],
    "coco_notes": [],
    # bookkeeping
    "reports_processed": 0,
    "images_processed": 0,
    "activity": [],
    "last_report_path": None,
    "case_name": "",
    "investigator_name": "",
    "case_notes": "",
    "case_tags": "",
    "theme_mode": "night",
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value() if callable(value) else value


def log_activity(message: str) -> None:
    from datetime import datetime

    st.session_state.activity = (
        [f"{datetime.now():%H:%M:%S} — {message}"] + st.session_state.get("activity", [])
    )[:40]


def reset_module_a() -> None:
    for key in ("doc", "chunks", "chunk_engine", "chunk_warnings", "retriever",
                "retrieved", "all_scores", "embedding_projection", "summary",
                "baseline_summary", "verification", "baseline_verification",
                "evaluation", "multi_evaluation", "benchmark", "event_meta"):
        st.session_state[key] = DEFAULTS[key]


def reset_module_b() -> None:
    for key in ("image_path", "segmentation", "references", "geometry",
                "monte_carlo", "llm_ensemble", "coco_candidates",
                "coco_proposals", "coco_notes"):
        st.session_state[key] = DEFAULTS[key]
    for role in ("vertical", "horizontal"):
        for prefix in ("lib", "name", "dim", "low", "high", "x1", "y1", "x2", "y2"):
            st.session_state.pop(f"{prefix}_{role}", None)
    st.session_state.pop("_last_plotly_box", None)
    st.session_state.pop("llm_ensemble_error", None)


def reset_all() -> None:
    """Reset the current investigation workspace while preserving theme preference."""
    theme = st.session_state.get("theme_mode", "night")
    reset_module_a()
    reset_module_b()
    for key in (
        "geocode", "rainfall_bundle", "rainfall_findings", "last_report_path",
        "activity", "case_name", "investigator_name", "case_notes", "case_tags",
    ):
        st.session_state[key] = DEFAULTS[key]
    st.session_state["theme_mode"] = theme


def get_case_title() -> str:
    """Return the user's case name or a clean default label."""
    from core.case_file import validate_case_name

    raw = st.session_state.get("case_name", "")
    return validate_case_name(str(raw))


def has_any_data() -> bool:
    """Return True if any core workflow step has produced results."""
    return any(
        bool(st.session_state.get(key))
        for key in ("doc", "summary", "image_path", "geometry", "rainfall_bundle")
    )


def clear_activity() -> None:
    """Clear only the recent activity log without touching investigation data."""
    st.session_state["activity"] = []
