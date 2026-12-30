"""Tests for consolidated PDF report generation (Module D)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.evaluation import EvaluationReport, MetricResult, aggregate_evaluations
from core.geometry_calculator import compute_geometry
from core.monte_carlo import simulate_parametric
from core.reference_detection import ReferenceObject
from core.report_generator import (
    ReportBundle,
    build_investigation_json,
    build_report,
    monte_carlo_panel_png,
    similarity_chart_png,
)


def test_similarity_and_monte_carlo_panel_pngs():
    v = ReferenceObject(
        role="vertical", name="building", bbox=(0, 0, 10, 100),
        dimension_m=30.0, dimension_low=28.0, dimension_high=32.0, confidence=9.0,
    )
    h = ReferenceObject(
        role="horizontal", name="court", bbox=(0, 0, 200, 10),
        dimension_m=28.0, dimension_low=27.0, dimension_high=29.0, confidence=9.0,
    )
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(10, 10, 310, 210), debris_bbox=(20, 100, 320, 250),
        debris_area_px=12_000, n_samples=500, seed=1,
    )
    panel = monte_carlo_panel_png(mc)
    assert panel is not None and panel.startswith(b"\x89PNG")

    sim = similarity_chart_png(np.array([0.8, 0.6, 0.3]), ["C1", "C2", "C3"], top_k=2)
    assert sim is not None and sim.startswith(b"\x89PNG")


def test_build_report_with_paper_sections(tmp_path: Path):
    v = ReferenceObject(
        role="vertical", name="building", bbox=(0, 0, 10, 100),
        dimension_m=30.0, dimension_low=28.0, dimension_high=32.0, confidence=9.0,
    )
    h = ReferenceObject(
        role="horizontal", name="court", bbox=(0, 0, 200, 10),
        dimension_m=28.0, dimension_low=27.0, dimension_high=29.0, confidence=9.0,
    )
    geom = compute_geometry(
        scar_bbox=(10, 10, 310, 210), debris_bbox=(20, 100, 320, 250),
        debris_area_px=12_000, s_v=0.3, s_h=0.14,
    )
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(10, 10, 310, 210), debris_bbox=(20, 100, 320, 250),
        debris_area_px=12_000, n_samples=500, seed=1,
    )
    agg = aggregate_evaluations(
        [EvaluationReport(rouge=[MetricResult("ROUGE-1 F1", 0.35, True)])],
        "RAG (deterministic)",
    )
    bundle = ReportBundle(
        all_scores=np.array([0.7, 0.5, 0.2]),
        chunk_labels=["W1·p1", "W2·p1", "W3·p2"],
        multi_evaluation=[agg],
        references=[v, h],
        geometry=geom,
        monte_carlo=mc,
        oversight_flags=["Debris confidence below 0.60 (Paper §5.3)."],
    )
    out = build_report(bundle, tmp_path / "report.pdf")
    assert out.exists() and out.read_bytes().startswith(b"%PDF")


def test_build_investigation_json_exports_valid_json():
    import json

    bundle = ReportBundle(
        title="Malin Case",
        summary_markdown="Witnesses heard a loud rumble.",
        oversight_flags=["Check scale reference."],
    )
    raw = build_investigation_json(bundle)
    parsed = json.loads(raw)
    assert parsed["title"] == "Malin Case"
    assert parsed["witness"]["summary"] == "Witnesses heard a loud rumble."
    assert parsed["oversight_flags"] == ["Check scale reference."]


def test_report_completeness_score():
    from core.report_generator import report_completeness_score

    empty_bundle = ReportBundle()
    assert report_completeness_score(empty_bundle) == (0, 4)

    partial = ReportBundle(summary_markdown="Some timeline.")
    assert report_completeness_score(partial) == (1, 4)


def test_build_investigation_markdown_includes_sections():
    from core.report_generator import build_investigation_markdown

    bundle = ReportBundle(
        title="Kotrupi Case",
        summary_markdown="Heavy rain was followed by slope failure.",
        rainfall_findings=["Peak rain occurred 1 day before the event."],
        oversight_flags=["Verify scale box."],
    )
    md = build_investigation_markdown(bundle)
    assert "# Kotrupi Case" in md
    assert "## Witness Timeline" in md
    assert "## Rainfall Findings" in md
    assert "## Oversight Flags" in md


def test_plain_text_missing_sections_and_zip_export():
    import io
    import zipfile
    from core.report_generator import (
        build_export_zip,
        build_investigation_text,
        missing_report_sections,
    )

    empty = ReportBundle()
    assert missing_report_sections(empty) == [
        "Witness timeline",
        "Landslide geometry",
        "Uncertainty range",
        "Rainfall data",
    ]

    bundle = ReportBundle(
        title="Malin Summary",
        event_location="Malin, Pune",
        summary_markdown="Heavy rain fell overnight.",
        rainfall_findings=["Peak rain was 77.8 mm."],
        oversight_flags=["Check scale bar."],
    )
    txt = build_investigation_text(bundle)
    assert "MALIN SUMMARY" in txt
    assert "Location: Malin, Pune" in txt
    assert "THINGS TO DOUBLE-CHECK" in txt

    raw_zip = build_export_zip(bundle)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        names = set(zf.namelist())
        assert {"investigation.json", "investigation.md", "investigation.txt"} <= names
        assert "MALIN SUMMARY" in zf.read("investigation.txt").decode("utf-8")

