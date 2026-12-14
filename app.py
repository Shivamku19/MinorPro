"""Urban Landslide Investigation — Streamlit entry point.

Reproduces the agentic AI workflows of Pang, Lo, Leung & Wu (2026),
"Reconstruction of landslide events in urban setting using LLM-based Agentic
AI with multimodal data", Soils and Foundations 66, 101789.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import logging
import traceback

import streamlit as st

st.set_page_config(
    page_title="Landslide Investigation",
    page_icon=":material/landslide:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from config.settings import ROOT_DIR  # noqa: E402
from core.state import init_state  # noqa: E402
from ui import nav, theme  # noqa: E402
from ui.pages import (  # noqa: E402
    dashboard,
    final_report,
    image_analysis,
    rainfall_analysis,
    witness_analysis,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def _guarded(render):
    """Show an error with its traceback instead of a blank page."""
    def run() -> None:
        try:
            render()
        except Exception as exc:  # noqa: BLE001 - surfaced, never swallowed
            st.error(f"Something went wrong on this page: {exc}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc(), language="text")
    run.__name__ = render.__module__.rsplit(".", 1)[-1]
    return run


nav.PAGES.update({
    "home": st.Page(_guarded(dashboard.render), title="Home", url_path="home", default=True),
    "witness": st.Page(_guarded(witness_analysis.render), title="1 · Witnesses",
                       url_path="witnesses"),
    "image": st.Page(_guarded(image_analysis.render), title="2 · Photograph",
                     url_path="photograph"),
    "rainfall": st.Page(_guarded(rainfall_analysis.render), title="3 · Rainfall",
                        url_path="rainfall"),
    "report": st.Page(_guarded(final_report.render), title="4 · Report", url_path="report"),
})


def main() -> None:
    init_state()
    theme.inject()
    logo_name = "logo_light.svg" if theme.is_day() else "logo.svg"
    st.logo(str(ROOT_DIR / "assets" / logo_name), size="large")
    page = st.navigation(list(nav.PAGES.values()), position="top")
    _, toggle_col = st.columns([0.84, 0.16])
    with toggle_col:
        btn_label = "☀ Day" if not theme.is_day() else "☾ Night"
        if st.button(
            btn_label,
            key="theme_toggle",
            use_container_width=True,
            help="Switch between Night and Day mode",
        ):
            st.session_state.theme_mode = "day" if not theme.is_day() else "night"
            st.rerun()
    page.run()


if __name__ == "__main__":
    main()
