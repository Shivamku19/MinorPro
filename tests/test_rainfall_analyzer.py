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


def test_streaks_event_share_spread_daily_csv_thresholds_and_peak_context():
    from core.rainfall_analyzer import (
        RainfallBundle,
        check_rainfall_thresholds,
        daily_rainfall_to_csv,
        event_day_share_pct,
        longest_dry_streak,
        longest_wet_streak,
        peak_day_context,
        station_spread_summary,
    )

    s1 = RainfallSeries(
        station="Gauge 1",
        latitude=None,
        longitude=None,
        distance_km=1.0,
        dates=[
            date(2023, 8, 1),
            date(2023, 8, 2),
            date(2023, 8, 3),
            date(2023, 8, 4),
            date(2023, 8, 5),
            date(2023, 8, 6),
        ],
        values_mm=[0.0, 0.2, 20.0, 80.0, 70.0, 0.0],
        source="csv",
    )
    s2 = RainfallSeries(
        station="Gauge 2",
        latitude=None,
        longitude=None,
        distance_km=5.0,
        dates=[date(2023, 8, 4)],
        values_mm=[100.0],
        source="csv",
    )

    assert longest_wet_streak(s1) == 3
    assert longest_dry_streak(s1) == 2
    assert event_day_share_pct(s1, date(2023, 8, 4)) == pytest.approx(47.0, abs=0.2)

    bundle = RainfallBundle([s1, s2], "csv", True, "ok")
    spread = station_spread_summary(bundle)
    assert spread["min_mm"] == 100.0
    assert spread["max_mm"] == pytest.approx(170.2)

    daily_lines = daily_rainfall_to_csv(bundle, date(2023, 8, 4)).strip().splitlines()
    assert daily_lines[0] == "station,date,days_from_event,rainfall_mm,intensity"
    assert len(daily_lines) == 8

    notes = check_rainfall_thresholds(s1, date(2023, 8, 4))
    assert any("65 mm" in n for n in notes)

    ctx = peak_day_context(s1, date(2023, 8, 5))
    assert ctx is not None
    assert ctx["date"] == "2023-08-04"
    assert ctx["days_from_event"] == -1
    assert ctx["three_day_total_mm"] == pytest.approx(100.2)



def test_cumulative_rolling_changes_and_levels():
    from core.rainfall_analyzer import (
        cumulative_series,
        daily_change_mm,
        intensity_day_counts,
        rainfall_intensity_guide,
        rolling_sum_series,
    )

    series = RainfallSeries(
        station="Gauge F",
        latitude=None,
        longitude=None,
        distance_km=None,
        dates=[date(2023, 8, 1), date(2023, 8, 2), date(2023, 8, 3), date(2023, 8, 4)],
        values_mm=[0.0, 10.0, 40.0, 20.0],
        source="csv",
    )
    assert series.median_daily_mm == pytest.approx(15.0)
    assert series.max_daily_mm == pytest.approx(40.0)
    assert series.date_range == (date(2023, 8, 1), date(2023, 8, 4))

    _, cum_vals = cumulative_series(series)
    assert cum_vals == [0.0, 10.0, 50.0, 70.0]

    _, roll_vals = rolling_sum_series(series, window_days=2)
    assert roll_vals == [0.0, 10.0, 50.0, 60.0]

    with pytest.raises(ValueError):
        rolling_sum_series(series, window_days=0)

    changes = daily_change_mm(series)
    assert changes == [
        (date(2023, 8, 2), 10.0),
        (date(2023, 8, 3), 30.0),
        (date(2023, 8, 4), -20.0),
    ]

    counts = intensity_day_counts(series)
    assert counts["Dry"] == 1
    assert counts["Moderate"] == 2
    assert counts["Heavy"] == 1
    assert len(rainfall_intensity_guide()) == 6


def test_missing_dates_filter_event_ratio_and_template():
    from core.rainfall_analyzer import (
        build_rainfall_csv_template,
        compare_event_to_average,
        filter_series_by_date,
        find_missing_dates,
    )

    series = RainfallSeries(
        station="Gauge G",
        latitude=None,
        longitude=None,
        distance_km=None,
        dates=[date(2023, 8, 1), date(2023, 8, 3), date(2023, 8, 4)],
        values_mm=[10.0, 50.0, 30.0],
        source="csv",
    )
    assert find_missing_dates(series) == [date(2023, 8, 2)]

    trimmed = filter_series_by_date(series, date(2023, 8, 2), date(2023, 8, 3))
    assert trimmed.dates == [date(2023, 8, 3)]
    assert trimmed.values_mm == [50.0]

    cmp_info = compare_event_to_average(series, date(2023, 8, 3))
    assert cmp_info["event_day_mm"] == 50.0
    assert cmp_info["average_daily_mm"] == pytest.approx(30.0)
    assert cmp_info["ratio_to_average"] == pytest.approx(1.67, abs=0.01)

    template = build_rainfall_csv_template(date(2024, 6, 10))
    lines = template.strip().splitlines()
    assert lines[0] == "date,rainfall_mm,station"
    assert "2024-06-10,71.5,Station A" in lines
