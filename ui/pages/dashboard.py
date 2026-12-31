"""Home: the four steps of an investigation."""
from __future__ import annotations

import streamlit as st

from core.case_file import (
    CaseMeta,
    build_case_checklist,
    checklist_progress,
    export_case_json,
    format_case_summary_line,
)
from core.state import clear_activity, has_any_data, reset_all
from ui import nav
from ui.components import _html, esc, page_header, stats

STEPS = [
    ("witness", "Witness reports", "Turn what witnesses said into a timeline with sources.",
     "summary"),
    ("image", "Site photograph", "Measure the scar and estimate the debris volume.", "geometry"),
    ("rainfall", "Rainfall", "See how much it rained around the event date.", "rainfall_bundle"),
    ("report", "Report", "Download all findings as one PDF.", "last_report_path"),
]


def render() -> None:
    page_header(
        "Urban landslide investigation",
        "What happened, and how big was it?",
        "Four steps take you from raw evidence to a report an engineer can check.",
    )
    st.markdown('<div class="ls-steps"></div>', unsafe_allow_html=True)
    completed = sum(1 for _, _, _, flag in STEPS if st.session_state.get(flag))
    if completed:
        st.progress(completed / len(STEPS))
        st.caption(f"Progress: {completed} of {len(STEPS)} steps completed.")
    if has_any_data():
        chunks = st.session_state.get("chunks") or []
        geom = st.session_state.get("geometry")
        summary_items = []
        if chunks:
            summary_items.append((len(chunks), "witness statements"))
        if geom is not None:
            summary_items.append((f"{geom.debris_volume_m3:,.0f} m³", "debris volume"))
        if st.session_state.get("rainfall_bundle") is not None:
            summary_items.append(("Loaded", "rainfall data"))
        if summary_items:
            stats(summary_items)
    for i, (key, title, text, flag) in enumerate(STEPS, start=1):
        row = st.container(key=f"step_{key}")
        left, right = row.columns([5, 1], vertical_alignment="center")
        with left:
            _html(f'<div class="ls-step"><div class="n">{i:02d}</div>'
                  f'<div><div class="t">{esc(title)}</div><div class="d">{esc(text)}</div></div></div>')
        with right:
            done = bool(st.session_state.get(flag))
            st.page_link(nav.PAGES[key], label="Done ✓" if done else "Start →")

    activity = st.session_state.get("activity") or []
    if activity:
        with st.expander("Recent activity"):
            for entry in activity[:8]:
                st.caption(entry)
            if st.button("Clear activity log", key="clear_activity_btn"):
                clear_activity()
                st.rerun()

    if st.button("Start a new case", help="Clear the current results and begin fresh"):
        reset_all()
        st.rerun()

    _html(f'<div class="ls-foot">Method: Pang et al. (2026), '
          '<i>Soils and Foundations</i> 66, 101789.</div>')
