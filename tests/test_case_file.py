"""Tests for case details, checklist, and save/load helpers."""
from __future__ import annotations

import json

import pytest

from core.case_file import (
    CaseMeta,
    build_case_checklist,
    case_to_dict,
    checklist_progress,
    export_case_json,
    format_case_summary_line,
    load_case_json,
    validate_case_name,
)


def test_validate_case_name_cleans_spaces_and_length():
    assert validate_case_name("   ") == "Untitled case"
    assert validate_case_name("  Malin   2014  ") == "Malin 2014"
    assert len(validate_case_name("a" * 120, max_len=20)) == 20


def test_case_export_and_load_round_trip():
    meta = CaseMeta(
        case_name="Kotrupi Slide",
        location="Mandi, HP",
        investigator="Asha",
        event_date="2017-08-13",
        notes="Heavy rain before failure.",
        tags=["highway", "monsoon"],
    )
    payload = case_to_dict(meta, steps_done={"Load witness report": True})
    assert payload["case_name"] == "Kotrupi Slide"
    assert payload["tags"] == ["highway", "monsoon"]

    raw = export_case_json(meta, steps_done={"Load witness report": True}, summary_stats={"chunks": 12})
    parsed = json.loads(raw)
    assert parsed["summary_stats"]["chunks"] == 12
    assert "saved_at" in parsed

    loaded, steps = load_case_json(raw)
    assert loaded.case_name == "Kotrupi Slide"
    assert loaded.investigator == "Asha"
    assert steps["Load witness report"] is True

    with pytest.raises(ValueError):
        load_case_json("[1, 2, 3]")


def test_checklist_and_summary_line():
    items = build_case_checklist(has_doc=True, has_summary=True, has_rainfall=True)
    done, total, pct = checklist_progress(items)
    assert done == 3
    assert total == 7
    assert pct == 43
    assert checklist_progress([]) == (0, 0, 0)

    line = format_case_summary_line(
        CaseMeta(case_name="Malin Case", location="Pune", event_date="2014-07-30", investigator="Ravi")
    )
    assert line == "Malin Case · Pune · 2014-07-30 · by Ravi"
