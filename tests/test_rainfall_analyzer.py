from __future__ import annotations

import io
from datetime import date

import pytest

from core.rainfall_analyzer import (
    RainfallSeries,
    antecedent_totals,
    build_date_window,
    extract_event_metadata_deterministic,
    find_peaks,
    load_rainfall_csv,
    summarise_rainfall,
)


def test_extract_event_metadata_and_date_window():
    meta = extract_event_metadata_deterministic(
        "The landslide occurred near Malin Village on 30 July 2014 after heavy rain."
    )
    assert meta.event_date == date(2014, 7, 30)
    assert meta.location == "Malin Village"

    start, end = build_date_window(date(2014, 7, 30), days=14)
    assert start == date(2014, 7, 16)
    assert end == date(2014, 8, 13)
    with pytest.raises(ValueError):
        build_date_window(date(2014, 7, 30), days=0)


def test_load_rainfall_csv_and_find_peaks():
    csv_buf = io.StringIO(
        "date,rainfall_mm,station\n"
        "2023-08-10,12.5,Gauge A\n"
        "2023-08-11,88.0,Gauge A\n"
        "2023-08-12,24.0,Gauge A\n"
        "bad-date,10.0,Gauge A\n"
    )
    bundle = load_rainfall_csv(csv_buf)
    assert bundle.available
    assert len(bundle.series) == 1
    assert any("skipped" in c for c in bundle.caveats)

    peaks = find_peaks(bundle, date(2023, 8, 12), top_n=2, min_mm=15.0)
    assert [p.value_mm for p in peaks] == [88.0, 24.0]
    assert peaks[0].days_from_event == -1
    assert find_peaks(bundle, date(2023, 8, 12), top_n=0) == []

    summary = summarise_rainfall(bundle, date(2023, 8, 12))
    assert any("BEFORE the landslide" in line for line in summary)


def test_antecedent_totals_accumulates_duplicate_dates():
    series = RainfallSeries(
        station="Gauge B",
        latitude=None,
        longitude=None,
        distance_km=None,
        dates=[date(2023, 8, 11), date(2023, 8, 11), date(2023, 8, 12)],
        values_mm=[10.0, 15.5, 20.0],
        source="csv",
    )
    totals = antecedent_totals(series, date(2023, 8, 12), windows=(1, 3))
    assert totals["Event day"] == 20.0
    assert totals["1-day antecedent (to event day)"] == 20.0
    assert totals["3-day antecedent (to event day)"] == 45.5


def test_rolling_cumulative_max_finds_wettest_3_day_window():
    from core.rainfall_analyzer import rolling_cumulative_max

    series = RainfallSeries(
        station="Gauge C",
        latitude=None,
        longitude=None,
        distance_km=None,
        dates=[date(2023, 8, 1), date(2023, 8, 2), date(2023, 8, 3), date(2023, 8, 4), date(2023, 8, 5)],
        values_mm=[5.0, 40.0, 60.0, 30.0, 2.0],
        source="csv",
    )
    end_dt, total = rolling_cumulative_max(series, window_days=3)
    assert end_dt == date(2023, 8, 4)
    assert total == pytest.approx(130.0)


def test_wet_dry_days_and_average_daily_rainfall():
    series = RainfallSeries(
        station="Gauge D",
        latitude=None,
        longitude=None,
        distance_km=None,
        dates=[date(2023, 8, 1), date(2023, 8, 2), date(2023, 8, 3), date(2023, 8, 4)],
        values_mm=[0.0, 0.5, 12.5, 27.0],
        source="csv",
    )
    assert series.wet_days_count() == 2
    assert series.dry_days_count() == 2
    assert series.average_daily_mm == pytest.approx(10.0)
    assert series.wet_days_count(threshold_mm=15.0) == 1


def test_intensity_label_event_window_and_csv_export():
    from core.rainfall_analyzer import (
        RainfallBundle,
        compute_event_window_stats,
        rainfall_intensity_label,
        rainfall_summary_to_csv,
    )

    assert rainfall_intensity_label(0.2) == "Dry"
    assert rainfall_intensity_label(5.0) == "Light"
    assert rainfall_intensity_label(20.0) == "Moderate"
    assert rainfall_intensity_label(45.0) == "Heavy"
    assert rainfall_intensity_label(80.0) == "Very heavy"
    assert rainfall_intensity_label(130.0) == "Extreme"

    series = RainfallSeries(
        station="Gauge E",
        latitude=None,
        longitude=None,
        distance_km=2.5,
        dates=[date(2023, 8, 10), date(2023, 8, 11), date(2023, 8, 12)],
        values_mm=[15.0, 50.0, 5.0],
        source="csv",
    )
    stats = compute_event_window_stats(series, date(2023, 8, 11))
    assert stats == {"before_mm": 15.0, "event_day_mm": 50.0, "after_mm": 5.0, "total_mm": 70.0}

    bundle = RainfallBundle([series], "csv", True, "ok")
    csv_text = rainfall_summary_to_csv(bundle)
    assert "station,distance_km,total_mm" in csv_text
    assert "Gauge E,2.50,70.0" in csv_text
    assert "Heavy" in csv_text

