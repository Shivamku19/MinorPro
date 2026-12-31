"""Step 3 · Rainfall around the event date."""
from __future__ import annotations

from datetime import date, datetime, time, timezone

import plotly.graph_objects as go
import streamlit as st

from config.settings import SAMPLE_RAINFALL_DIR, get_settings
from core.llm_client import get_llm_client
from core.rainfall_analyzer import (
    antecedent_totals,
    build_date_window,
    build_rainfall_csv_template,
    check_rainfall_thresholds,
    compare_event_to_average,
    cumulative_series,
    daily_rainfall_to_csv,
    extract_event_metadata,
    fetch_open_meteo,
    find_missing_dates,
    find_peaks,
    geocode,
    intensity_day_counts,
    load_rainfall_csv,
    longest_dry_streak,
    longest_wet_streak,
    rainfall_intensity_guide,
    rainfall_intensity_label,
    rainfall_summary_to_csv,
    rolling_cumulative_max,
    rolling_sum_series,
    summarise_rainfall,
)
from core.state import log_activity
from ui.components import label, page_header, section, source, stats, styled_plot, table
from ui.theme import BAD, BODY, DEBRIS, PLOTLY_SEQUENCE, SCAR


def _use(bundle, note: str) -> None:
    st.session_state.rainfall_bundle = bundle
    st.session_state.rainfall_findings = summarise_rainfall(bundle, st.session_state["rain_date"])
    log_activity(note)


def render() -> None:
    page_header("Step 3 of 4", "Rainfall",
                "How much did it rain in the days around the landslide?")

    section(1, "Where and when")
    summary = st.session_state.get("summary")
    if summary is not None and st.button("Read from the witness timeline"):
        st.session_state.event_meta = extract_event_metadata(summary.markdown, get_llm_client())
    meta = st.session_state.get("event_meta")
    col_a, col_b = st.columns([2, 1])
    location = col_a.text_input(
        "Location", meta.location if meta and meta.location else "Malin, Pune, Maharashtra, India")
    event_date = col_b.date_input(
        "Date", meta.event_date if meta and meta.event_date else date(2014, 7, 30),
        min_value=date(1940, 1, 1), max_value=date.today())
    st.session_state["rain_location"], st.session_state["rain_date"] = location, event_date

    section(2, "Get rainfall")
    tab_sample, tab_api, tab_csv = st.tabs(["Sample", "Live ERA5", "Upload CSV"])
    with tab_sample:
        samples = sorted(SAMPLE_RAINFALL_DIR.glob("*.csv"))
        pick = st.selectbox("Sample", samples, format_func=lambda p: p.name)
        if st.button("Use sample"):
            _use(load_rainfall_csv(pick, source_label=f"bundled ERA5 sample '{pick.name}'"),
                 f"Loaded sample rainfall {pick.name}")
    with tab_api:
        if st.button("Find location and fetch"):
            try:
                with st.spinner("Fetching"):
                    g = geocode(location)
                    st.session_state.geocode = g
                    start, end = build_date_window(event_date, get_settings().rainfall_window_days)
                    bundle = fetch_open_meteo(g.latitude, g.longitude, start, end,
                                              n_points=get_settings().n_rainfall_points)
                if bundle.available:
                    _use(bundle, "Retrieved ERA5 rainfall")
                else:
                    st.error(bundle.detail)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not fetch rainfall: {exc}")
        st.caption("OpenStreetMap for the location, Open-Meteo ERA5 for rainfall.")
    with tab_csv:
        up = st.file_uploader("CSV with date and rainfall_mm", type=["csv"])
        if up is not None and st.button("Load CSV"):
            _use(load_rainfall_csv(up, source_label=f"uploaded file '{up.name}'"),
                 f"Loaded rainfall CSV {up.name}")
        st.download_button(
            "Download CSV template",
            data=build_rainfall_csv_template(event_date).encode("utf-8"),
            file_name="rainfall_template.csv",
            mime="text/csv",
            key="dl_rain_template",
        )

    bundle = st.session_state.get("rainfall_bundle")
    if bundle is None or not bundle.available:
        return
    section(3, "Result")
    source(bundle.source)
    g = st.session_state.get("geocode")
    if g is not None:
        st.caption(
            f"Geocoded ({g.provider}): {g.display_name} — "
            f"lat {g.latitude:.6f}, lon {g.longitude:.6f}"
        )

    s = bundle.series[0]
    peak = s.peak()
    storm3 = rolling_cumulative_max(s, window_days=3)
    totals = antecedent_totals(s, event_date)
    stats([
        (f"{totals.get('Event day', 0):.1f} mm", "on the day"),
        (f"{totals.get('3-day antecedent (to event day)', 0):.1f} mm", "last 3 days"),
        (f"{totals.get('14-day antecedent (to event day)', 0):.1f} mm", "last 14 days"),
        (f"{peak[1]:.1f} mm" if peak else "—",
         f"wettest day, {peak[0].strftime('%d %b')}" if peak else "wettest day"),
        (f"{storm3[1]:.1f} mm" if storm3 else "—",
         f"wettest 3-day stretch (to {storm3[0].strftime('%d %b')})" if storm3 else "wettest 3 days"),
    ])

    event_ms = int(datetime.combine(event_date, time.min, tzinfo=timezone.utc).timestamp() * 1000)
    fig = go.Figure(go.Bar(x=s.dates, y=s.values_mm, marker_color=DEBRIS, name=s.station))
    fig.add_vline(x=event_ms, line_dash="dot", line_color=BAD, annotation_text="landslide")
    fig.update_layout(title=f"Daily rainfall — {s.station} (Paper Fig. 10a)", yaxis_title="mm")
    styled_plot(fig, height=280, key="rain_primary_bar")

    cum_dates, cum_vals = cumulative_series(s)
    roll_dates, roll_vals = rolling_sum_series(s, window_days=3)
    if cum_dates:
        fig_cum = go.Figure()
        fig_cum.add_trace(
            go.Scatter(x=cum_dates, y=cum_vals, mode="lines+markers",
                       name="Running total (mm)", line=dict(color=SCAR, width=2))
        )
        fig_cum.add_trace(
            go.Bar(x=roll_dates, y=roll_vals, name="3-day total (mm)",
                   marker_color=BODY, opacity=0.45)
        )
        fig_cum.add_vline(x=event_ms, line_dash="dot", line_color=BAD, annotation_text="landslide")
        fig_cum.update_layout(
            title=f"Running total and 3-day rainfall — {s.station}",
            yaxis_title="mm",
        )
        styled_plot(fig_cum, height=260, key="rain_cum_plot")

    if len(bundle.series) > 1:
        fig_multi = go.Figure()
        for idx, ser in enumerate(bundle.series):
            color = PLOTLY_SEQUENCE[idx % len(PLOTLY_SEQUENCE)]
            fig_multi.add_trace(
                go.Scatter(
                    x=ser.dates,
                    y=ser.values_mm,
                    mode="lines+markers",
                    name=ser.station,
                    line=dict(color=color, width=2),
                    marker=dict(size=5),
                )
            )
        fig_multi.add_vline(x=event_ms, line_dash="dot", line_color=BAD, annotation_text="landslide")
        fig_multi.update_layout(
            title=f"Multi-point rainfall comparison ({len(bundle.series)} series, Paper Fig. 10b)",
            yaxis_title="mm",
        )
        styled_plot(fig_multi, height=320, key="rain_multi_series")

    with st.expander("Antecedent totals, station summary & rainfall peaks"):
        label("Antecedent rainfall totals (nearest series)")
        table(
            ["Window", "Total (mm)"],
            [[k, f"{v:.1f}"] for k, v in totals.items()],
            mono=(1,),
        )

        label("Retrieved series summary")
        station_rows = []
        for ser in bundle.series:
            pk = ser.peak()
            station_rows.append([
                ser.station,
                f"{ser.distance_km:.2f} km" if ser.distance_km is not None else "—",
                f"{ser.total_mm:.1f}",
                f"{ser.average_daily_mm:.1f}",
                f"{ser.wet_days_count()}",
                pk[0].strftime("%d %b %Y") if pk else "—",
                f"{pk[1]:.1f} ({rainfall_intensity_label(pk[1])})" if pk else "—",
            ])
        table(
            ["Station / Grid cell", "Distance", "Window total (mm)", "Avg/day (mm)",
             "Wet days", "Peak date", "Peak (mm)"],
            station_rows,
            mono=(1, 2, 3, 4, 6),
        )
        st.download_button(
            "Download station summary (CSV)",
            data=rainfall_summary_to_csv(bundle).encode("utf-8"),
            file_name="rainfall_summary.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download daily rainfall (CSV)",
            data=daily_rainfall_to_csv(bundle, event_date).encode("utf-8"),
            file_name="rainfall_daily.csv",
            mime="text/csv",
        )

        st.caption(
            f"Longest wet streak (1 mm+): **{longest_wet_streak(s)} day(s)** · "
            f"Longest dry streak: **{longest_dry_streak(s)} day(s)**"
        )
        for note in check_rainfall_thresholds(s, event_date):
            st.caption(note)

        avg_cmp = compare_event_to_average(s, event_date)
        st.caption(
            f"Event day vs daily average: **{avg_cmp['event_day_mm']:.1f} mm** vs "
            f"**{avg_cmp['average_daily_mm']:.2f} mm** ({avg_cmp['ratio_to_average']:.2f}x average)."
        )
        missing = find_missing_dates(s)
        if missing:
            st.caption(f"Heads up: {len(missing)} day(s) are missing inside this date range.")

        level_counts = intensity_day_counts(s)
        label("Days by rainfall level")
        table(
            ["Level", "Days"],
            [[lvl, str(cnt)] for lvl, cnt in level_counts.items()],
            mono=(1,),
        )
        with st.expander("What do these rainfall levels mean?"):
            table(
                ["Level", "Daily rain"],
                [[row["Level"], row["Daily rain"]] for row in rainfall_intensity_guide()],
            )

        peaks = find_peaks(bundle, event_date, top_n=3)
        if peaks:
            label("Top daily peaks across all stations")
            table(
                ["Station", "Date", "Rainfall (mm)", "Days from event"],
                [
                    [
                        p.station,
                        p.date.strftime("%d %b %Y"),
                        f"{p.value_mm:.1f}",
                        f"{p.days_from_event:+d} d" if p.days_from_event is not None else "—",
                    ]
                    for p in peaks[:10]
                ],
                mono=(2, 3),
            )

    for line in st.session_state.get("rainfall_findings") or []:
        st.caption(line)
