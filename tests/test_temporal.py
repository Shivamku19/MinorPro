from __future__ import annotations

from datetime import date

from core.temporal import (
    format_day_offset,
    infer_event_date,
    parse_clock,
    parse_date,
    parse_relative_days,
    parse_temporal,
)


def test_parse_clock_handles_meridiem_and_dayparts():
    assert parse_clock("at 8:45 p.m. near the slope") == 20 * 60 + 45
    assert parse_clock("around 12:15 a.m.") == 15
    assert parse_clock("at 12 pm") == 12 * 60
    assert parse_clock("early morning inspection") == 6 * 60
    assert parse_clock("two weeks (a fortnight) earlier") is None
    assert parse_clock("invalid 25:99 time") is None


def test_parse_date_supports_multiple_formats():
    assert parse_date("23 July 1994") == date(1994, 7, 23)
    assert parse_date("July 23, 1994") == date(1994, 7, 23)
    assert parse_date("1994-07-23") == date(1994, 7, 23)
    assert parse_date("31 February 1994") is None


def test_parse_temporal_combines_absolute_and_relative():
    event = date(1994, 7, 23)
    ref = parse_temporal("a few days before 23 July 1994", event_date=event)
    assert ref.confidence == "absolute+relative"
    assert ref.effective_day_offset(event) == -4.0

    rel = parse_temporal("immediately before the landslide", event_date=event)
    assert rel.confidence == "relative"
    assert rel.day_offset == -0.01

    clock_only = parse_temporal("loud rumble at 9:30 p.m.", event_date=event)
    assert clock_only.confidence == "clock-only"
    assert clock_only.effective_day_offset(event) == 0.0


def test_infer_event_date_and_format_day_offset():
    texts = [
        "Recorded on 22 July 1994.",
        "Failure occurred on 23 July 1994.",
        "Rescue on 23 July 1994 morning.",
    ]
    event = infer_event_date(texts)
    assert event == date(1994, 7, 23)
    assert format_day_offset(-1.0, event) == "22 July 1994"
    assert format_day_offset(-0.01, event) == "Immediately before the failure"
    assert format_day_offset(None, event) == "Timing not stated"
    assert parse_relative_days("the next day") == 1


def test_extra_dayparts_and_formatting_helpers():
    from core.temporal import format_minute_of_day, relative_day_label

    assert parse_clock("cracks seen at dawn") == 5 * 60 + 30
    assert parse_clock("heard noise near dusk") == 18 * 60 + 30
    assert format_minute_of_day(5 * 60 + 5) == "05:05"
    assert format_minute_of_day(None) == "Unknown"
    assert format_minute_of_day(24 * 60) == "Unknown"
    assert relative_day_label(0) == "Event day"
    assert relative_day_label(-1) == "1 day before"
    assert relative_day_label(-3) == "3 days before"
    assert relative_day_label(1) == "1 day after"
    assert relative_day_label(4) == "4 days after"
