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

    meta = CaseMeta(
        case_name=st.session_state.get("case_name", ""),
        location=st.session_state.get("rain_location", ""),
        investigator=st.session_state.get("investigator_name", ""),
        event_date=str(st.session_state.get("rain_date") or ""),
        notes=st.session_state.get("case_notes", ""),
        tags=[t.strip() for t in st.session_state.get("case_tags", "").split(",") if t.strip()],
    )
    if meta.case_name.strip() or meta.investigator.strip():
        st.caption(format_case_summary_line(meta))

    with st.expander("Case details & quick notes"):
        col_c1, col_c2 = st.columns(2)
        col_c1.text_input("Case name", key="case_name", placeholder="e.g. Malin 2014 slope slide")
        col_c2.text_input("Investigator name", key="investigator_name", placeholder="Your name")
        st.text_input("Tags (comma separated)", key="case_tags", placeholder="monsoon, road blocked")
        st.text_area("Quick notes", key="case_notes", height=80, placeholder="Write any notes here...")

    checklist = build_case_checklist(
        has_doc=bool(st.session_state.get("doc")),
        has_summary=bool(st.session_state.get("summary")),
        has_image=bool(st.session_state.get("image_path")),
        has_geometry=bool(st.session_state.get("geometry")),
        has_mc=bool(st.session_state.get("monte_carlo")),
        has_rainfall=bool(st.session_state.get("rainfall_bundle")),
        has_report=bool(st.session_state.get("last_report_path")),
    )
    done_n, total_n, pct = checklist_progress(checklist)
    with st.expander(f"Investigation checklist ({done_n}/{total_n} done, {pct}%)"):
        for item_label, is_done, hint in checklist:
            mark = "✓" if is_done else "○"
            st.caption(f"{mark} **{item_label}**" + ("" if is_done else f" — {hint}"))
        step_flags = {item_label: is_done for item_label, is_done, _ in checklist}
        st.download_button(
            "Save case info (JSON)",
            data=export_case_json(meta, steps_done=step_flags).encode("utf-8"),
            file_name="case_details.json",
            mime="application/json",
            key="dl_case_json_btn",
        )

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
