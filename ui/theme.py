"""Visual theme: minimal Night (dark) and Day (light) palettes.

One neutral grey scale, high-contrast foreground accent, and two data colours
(amber for the landslide scar, blue-grey for the debris) used in images and
charts. Structure comes from spacing, type size and hairline rules.
"""
from __future__ import annotations

import streamlit as st

THEMES: dict[str, dict[str, str]] = {
    "night": {
        "BG": "#0a0a0a",
        "SURFACE": "#111111",
        "TEXT": "#ededed",
        "BODY": "#a1a1a1",
        "MUTED": "#6e6e6e",
        "BORDER": "#262626",
        "DIVIDER": "#1a1a1a",
        "HEADER_BG": "rgba(10, 10, 10, 0.85)",
        "PRIMARY_HOVER": "#ffffff",
        "SECONDARY_HOVER_BORDER": "#3a3a3a",
        "SECONDARY_HOVER_TEXT": "#ffffff",
        "SCAR": "#e2a75a",
        "DEBRIS": "#7fa6c4",
        "WARN": "#e2a75a",
        "BAD": "#e0796b",
    },
    "day": {
        "BG": "#f8f9fb",
        "SURFACE": "#ffffff",
        "TEXT": "#111827",
        "BODY": "#374151",
        "MUTED": "#6b7280",
        "BORDER": "#d1d5db",
        "DIVIDER": "#e5e7eb",
        "HEADER_BG": "rgba(248, 249, 251, 0.88)",
        "PRIMARY_HOVER": "#1f2937",
        "SECONDARY_HOVER_BORDER": "#9ca3af",
        "SECONDARY_HOVER_TEXT": "#111827",
        "SCAR": "#c97a16",
        "DEBRIS": "#3b76a3",
        "WARN": "#b45309",
        "BAD": "#dc2626",
    },
}

# Default Night-mode module constants kept for backwards-compatible imports.
BG = THEMES["night"]["BG"]
SURFACE = THEMES["night"]["SURFACE"]
TEXT = THEMES["night"]["TEXT"]
BODY = THEMES["night"]["BODY"]
MUTED = THEMES["night"]["MUTED"]
BORDER = THEMES["night"]["BORDER"]
DIVIDER = THEMES["night"]["DIVIDER"]

SCAR = THEMES["night"]["SCAR"]     # amber
DEBRIS = THEMES["night"]["DEBRIS"]  # blue-grey
WARN = THEMES["night"]["WARN"]
BAD = THEMES["night"]["BAD"]

# Kept for modules that import the older names.
ACCENT = SCAR
LEAD = BODY

PLOTLY_SEQUENCE = [SCAR, DEBRIS, BODY, BAD]

FONT_SANS = "'Geist', -apple-system, 'Segoe UI', sans-serif"
FONT_MONO = "'Geist Mono', ui-monospace, 'SF Mono', Menlo, monospace"


def current_mode() -> str:
    """Return the active UI mode ('night' or 'day')."""
    try:
        mode = st.session_state.get("theme_mode", "night")
    except Exception:  # noqa: BLE001 - safe outside a Streamlit runtime
        mode = "night"
    return mode if mode in THEMES else "night"


def is_day() -> bool:
    return current_mode() == "day"


def tokens(mode: str | None = None) -> dict[str, str]:
    """Return the palette token dictionary for the active or requested mode."""
    return THEMES[mode if mode in THEMES else current_mode()]


def plotly_layout() -> dict:
    t = tokens()
    seq = [t["SCAR"], t["DEBRIS"], t["BODY"], t["BAD"]]
    axis = {
        "gridcolor": t["DIVIDER"], "zerolinecolor": t["BORDER"], "linecolor": t["BORDER"],
        "tickfont": {"family": FONT_MONO, "size": 11, "color": t["MUTED"]},
        "title": {"font": {"family": FONT_SANS, "size": 12, "color": t["MUTED"]}},
    }
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": t["BODY"], "family": FONT_SANS, "size": 12},
        "title": {"font": {"family": FONT_SANS, "size": 14, "color": t["TEXT"]},
                  "x": 0, "xanchor": "left"},
        "margin": {"l": 52, "r": 16, "t": 48, "b": 44},
        "xaxis": axis,
        "yaxis": axis,
        "legend": {"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "y": -0.2,
                   "font": {"size": 11, "color": t["BODY"]}},
        "colorway": seq,
        "hoverlabel": {"bgcolor": t["SURFACE"], "bordercolor": t["BORDER"],
                       "font": {"family": FONT_MONO, "size": 12, "color": t["TEXT"]}},
    }


def build_css(mode: str | None = None) -> str:
    t = tokens(mode)
    day_overrides = ""
    if (mode or current_mode()) == "day":
        # Override Streamlit's config.toml dark base tokens when Day mode is active.
        day_overrides = f"""
:root {{
  color-scheme: light;
  --background-color: {t["BG"]};
  --secondary-background-color: {t["SURFACE"]};
  --text-color: {t["TEXT"]};
}}
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {{
  background: {t["BG"]} !important;
  color: {t["TEXT"]} !important;
}}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] span {{
  color: {t["BODY"]};
}}
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] strong {{
  color: {t["TEXT"]};
}}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {{
  color: {t["BODY"]} !important;
  fill: currentColor;
}}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-baseweb="textarea"], .stNumberInput input, .stTextInput input, .stTextArea textarea,
.stDateInput input {{
  background-color: {t["SURFACE"]} !important;
  color: {t["TEXT"]} !important;
  border-color: {t["BORDER"]} !important;
}}
[data-baseweb="select"] span, [data-baseweb="select"] svg {{
  color: {t["TEXT"]} !important;
  fill: {t["TEXT"]} !important;
}}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {{
  background-color: {t["SURFACE"]} !important;
  color: {t["TEXT"]} !important;
  border: 1px solid {t["BORDER"]} !important;
}}
[role="option"] {{
  background-color: {t["SURFACE"]} !important;
  color: {t["TEXT"]} !important;
}}
[role="option"]:hover, [aria-selected="true"][role="option"] {{
  background-color: {t["DIVIDER"]} !important;
}}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
[data-testid="stSlider"] label, [data-testid="stRadio"] p, [data-testid="stCheckbox"] p {{
  color: {t["TEXT"]} !important;
}}
[data-testid="stFileUploaderDropzone"] {{
  background: {t["SURFACE"]} !important;
  color: {t["BODY"]} !important;
}}
[data-testid="stFileUploaderDropzone"] button {{
  background: {t["SURFACE"]} !important;
  color: {t["TEXT"]} !important;
  border-color: {t["BORDER"]} !important;
}}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {{
  background: transparent !important;
}}
pre, code {{
  background: {t["SURFACE"]} !important;
  color: {t["TEXT"]} !important;
  border-color: {t["BORDER"]} !important;
}}
"""
    return f"""
<style>
:root {{ --bg:{t["BG"]}; --surface:{t["SURFACE"]}; --text:{t["TEXT"]}; --body:{t["BODY"]}; --muted:{t["MUTED"]}; --border:{t["BORDER"]}; }}

.stApp {{ background:{t["BG"]}; color:{t["TEXT"]}; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display:none; }}

/* content column */
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 980px; padding-top: 3.2rem; padding-bottom: 6rem;
}}

/* top bar */
header[data-testid="stHeader"] {{
  background: {t["HEADER_BG"]}; backdrop-filter: blur(8px);
  border-bottom: 1px solid {t["DIVIDER"]};
}}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] [data-testid*="NavLink"] span {{
  font-size: 14px !important; color: {t["BODY"]} !important;
}}
header[data-testid="stHeader"] [aria-current="page"] span,
header[data-testid="stHeader"] a[aria-current="page"] {{ color: {t["TEXT"]} !important; }}

/* night/day toggle pill */
[class*="st-key-theme_toggle"] {{ display:flex; justify-content:flex-end; margin-bottom: -14px; }}
[class*="st-key-theme_toggle"] button {{
  border-radius: 999px !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  padding: 4px 14px !important;
  min-height: 30px !important;
  background: {t["SURFACE"]} !important;
  color: {t["TEXT"]} !important;
  border: 1px solid {t["BORDER"]} !important;
}}
[class*="st-key-theme_toggle"] button:hover {{
  border-color: {t["SECONDARY_HOVER_BORDER"]} !important;
  color: {t["SECONDARY_HOVER_TEXT"]} !important;
}}

/* type */
h1, h2, h3 {{ letter-spacing: -0.01em; color:{t["TEXT"]}; }}
.ls-kicker {{ font-family:{FONT_MONO}; font-size:12px; color:{t["MUTED"]}; margin:0 0 14px; }}
.ls-title {{ font-size: 34px !important; font-weight: 600 !important; line-height: 1.15 !important;
  color:{t["TEXT"]}; margin:0 0 12px !important; padding:0 !important; }}
.ls-lead {{ font-size: 16px; line-height: 1.6; color:{t["BODY"]}; max-width: 56ch; margin: 0 0 8px; }}

.ls-section {{ margin-top: 56px; padding-top: 28px; border-top: 1px solid {t["DIVIDER"]}; }}
.ls-section h2 {{ font-size: 18px !important; font-weight: 600 !important; margin:0 !important;
  padding:0 !important; color:{t["TEXT"]}; display:flex; gap:14px; align-items:baseline; }}
.ls-section h2 .n {{ margin-right:14px; font-family:{FONT_MONO}; font-size:12px; font-weight:400; color:{t["MUTED"]}; }}
.ls-section p {{ color:{t["BODY"]}; font-size:14px; margin:6px 0 0; }}
.ls-label {{ font-size:13px; color:{t["MUTED"]}; margin: 20px 0 8px; }}
.ls-source {{ font-size:12.5px; color:{t["MUTED"]}; margin: 4px 0 12px; }}
.ls-source b {{ color:{t["BODY"]}; font-weight:500; }}

/* inline figures: value over label, no boxes */
.ls-stats {{ display:flex; flex-wrap:wrap; gap: 12px 48px; margin: 20px 0 8px; }}
.ls-stats .v {{ font-size: 24px; font-weight: 500; color:{t["TEXT"]}; line-height:1.2;
  font-variant-numeric: tabular-nums; }}
.ls-stats .v.warn {{ color:{t["WARN"]}; }}
.ls-stats .l {{ font-size: 12.5px; color:{t["MUTED"]}; margin-top:4px; }}

/* plain table */
table.ls-table {{ width:100%; border-collapse:collapse; font-size:14px; margin: 8px 0; }}
table.ls-table th {{ text-align:left; font-weight:400; color:{t["MUTED"]}; font-size:12.5px;
  padding: 0 16px 10px 0; border-bottom:1px solid {t["BORDER"]}; }}
table.ls-table td {{ padding: 11px 16px 11px 0; border-bottom:1px solid {t["DIVIDER"]}; color:{t["TEXT"]};
  vertical-align: top; }}
table.ls-table td.mono {{ font-family:{FONT_MONO}; font-size:13px; color:{t["BODY"]}; }}
[data-testid="stMarkdownContainer"] table.ls-table th,
[data-testid="stMarkdownContainer"] table.ls-table td {{ background: transparent; border-left:0; border-right:0; border-top:0; }}

/* home step list */
.ls-steps {{ margin-top: 40px; border-top:1px solid {t["DIVIDER"]}; }}
[class*="st-key-step_"] {{ border-bottom:1px solid {t["DIVIDER"]}; }}
[data-testid="stPageLink"] a {{ justify-content:flex-end; background:transparent; }}
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] p {{ color:{t["BODY"]} !important; font-size:14px; }}
[data-testid="stPageLink"] a:hover span, [data-testid="stPageLink"] a:hover p {{ color:{t["TEXT"]} !important; }}
.ls-step {{ display:grid; grid-template-columns: 48px 1fr; padding: 22px 0;
}}
.ls-step .n {{ font-family:{FONT_MONO}; font-size:12px; color:{t["MUTED"]}; padding-top:3px; }}
.ls-step .t {{ font-size:16px; font-weight:500; color:{t["TEXT"]}; }}
.ls-step .d {{ font-size:14px; color:{t["BODY"]}; margin-top:4px; }}
.ls-foot {{ margin-top: 40px; font-size: 12.5px; color:{t["MUTED"]}; line-height:1.6; }}

.ls-empty {{ color:{t["MUTED"]}; font-size:14px; padding: 18px 0; }}
.ls-formula {{ font-family:{FONT_MONO}; font-size:13px; color:{t["BODY"]}; margin: 12px 0 4px; }}

/* buttons */
.stButton button, .stDownloadButton button {{ border-radius:6px; font-weight:500; font-size:14px;
  padding: 6px 16px; min-height: 36px; box-shadow:none; }}
[data-testid="stBaseButton-primary"] {{ background:{t["TEXT"]}; color:{t["BG"]}; border:1px solid {t["TEXT"]}; }}
[data-testid="stBaseButton-primary"]:hover {{ background:{t["PRIMARY_HOVER"]}; border-color:{t["PRIMARY_HOVER"]}; color:{t["BG"]}; }}
[data-testid="stBaseButton-secondary"] {{ background:transparent; color:{t["TEXT"]}; border:1px solid {t["BORDER"]}; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color:{t["SECONDARY_HOVER_BORDER"]}; color:{t["SECONDARY_HOVER_TEXT"]}; background:{t["SURFACE"]}; }}

/* widgets */
[data-testid="stWidgetLabel"] p {{ font-size:13px !important; color:{t["BODY"]} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background:transparent; border:1px dashed {t["BORDER"]}; }}
[data-testid="stExpander"] details {{ border:0; border-top:1px solid {t["DIVIDER"]}; border-radius:0; }}
[data-testid="stExpander"] summary {{ padding-left:0; font-size:14px; color:{t["BODY"]}; }}
[data-testid="stExpander"] summary:hover {{ color:{t["TEXT"]}; }}
[role="tablist"] {{ gap: 24px; border-bottom:1px solid {t["DIVIDER"]}; }}
[data-testid="stTab"] {{ padding: 8px 0; font-size:14px; color:{t["MUTED"]}; }}
[data-testid="stTab"][aria-selected="true"] {{ color:{t["TEXT"]}; }}
[data-testid="stAlertContainer"] {{ background:transparent; border:1px solid {t["BORDER"]}; border-radius:6px; }}
[data-testid="stAlertContainer"] p {{ font-size:14px; color:{t["BODY"]}; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color:{t["MUTED"]}; font-size:12.5px; }}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{ border:1px solid {t["DIVIDER"]}; border-radius:6px; }}
[data-testid="stImage"] img {{ border-radius:4px; }}
[data-testid="stImageCaption"] {{ color:{t["MUTED"]}; font-size:12.5px; }}
[data-testid="stStatusWidget"] {{ color:{t["MUTED"]}; }}
[data-testid="stProgress"] > div > div > div {{ background:{t["TEXT"]}; }}

/* generated summary: keep its headings at body scale */
[class*="st-key-summary_doc"] h1 {{ font-size: 20px !important; }}
[class*="st-key-summary_doc"] h2 {{ font-size: 15px !important; margin-top: 24px !important; }}
[class*="st-key-summary_doc"] h3, [class*="st-key-summary_doc"] h4 {{ font-size: 14px !important; color:{t["BODY"]}; }}
[class*="st-key-summary_doc"] p, [class*="st-key-summary_doc"] li {{ font-size:14px; color:{t["BODY"]}; line-height:1.65; }}
{day_overrides}
@media (max-width: 760px) {{
  .ls-title {{ font-size: 28px !important; }}
  .ls-stats {{ gap: 12px 28px; }}
}}
</style>
"""


def inject() -> None:
    st.markdown(build_css(), unsafe_allow_html=True)
