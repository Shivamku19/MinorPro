"""Unit tests for the Monte Carlo uncertainty estimation."""
from __future__ import annotations

import numpy as np
import pytest

from core.geometry_calculator import GeometryError, compute_geometry
from core.monte_carlo import reject_outliers, simulate_from_ensemble, simulate_parametric
from core.reference_detection import (
    ReferenceObject,
    reference_oversight_warnings,
    select_median_reference,
)


def make_ref(role, dim, low, high, bbox):
    return ReferenceObject(
        role=role, name=f"test {role}", bbox=bbox,
        dimension_m=dim, dimension_low=low, dimension_high=high, confidence=9.0,
    )


# --------------------------------------------------------------------------- #
# Outlier rejection (paper: mean +/- 3 SD)
# --------------------------------------------------------------------------- #
def test_reject_outliers_removes_extreme_value():
    values = np.array([10.0] * 30 + [1000.0])
    kept, rejected = reject_outliers(values, n_sigma=3.0)
    assert 1000.0 in rejected
    assert len(kept) == 30


def test_reject_outliers_keeps_everything_when_tight():
    values = np.array([9.9, 10.0, 10.1, 10.0, 9.95, 10.05])
    kept, rejected = reject_outliers(values, n_sigma=3.0)
    assert rejected.size == 0
    assert kept.size == values.size


def test_reject_outliers_handles_constant_and_tiny_inputs():
    assert reject_outliers(np.array([5.0, 5.0, 5.0, 5.0]))[1].size == 0
    assert reject_outliers(np.array([1.0, 2.0]))[0].size == 2


# --------------------------------------------------------------------------- #
# Parametric mode
# --------------------------------------------------------------------------- #
def test_parametric_median_matches_the_deterministic_calculation():
    """With zero box tolerance and symmetric bounds, the median must land on
    the single-point deterministic answer."""
    v = make_ref("vertical", 63.0, 60.0, 66.0, (100, 50, 160, 650))      # s_v = 0.105
    h = make_ref("horizontal", 28.0, 27.0, 29.0, (200, 800, 600, 860))   # s_h = 0.07

    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(300, 100, 700, 400), debris_bbox=(320, 250, 760, 460),
        debris_area_px=50_000, perspective="ground", deposition_angle_deg=25.0,
        n_samples=20_000, bbox_tolerance_px=0.0, seed=7,
    )
    reference = compute_geometry(
        scar_bbox=(300, 100, 700, 400), debris_bbox=(320, 250, 760, 460),
        debris_area_px=50_000, s_v=0.105, s_h=0.07,
        perspective="ground", deposition_angle_deg=25.0,
    )
    assert mc.mode == "parametric"
    assert mc.debris_volume.median == pytest.approx(reference.debris_volume_m3, rel=0.03)
    assert mc.scar_height.median == pytest.approx(reference.scar_height_m, rel=0.03)
    assert mc.scar_width.median == pytest.approx(reference.scar_width_m, rel=0.03)


def test_parametric_is_reproducible_with_a_fixed_seed():
    v = make_ref("vertical", 2.0, 1.8, 2.2, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    kwargs = dict(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 150, 400, 320), debris_area_px=5_000,
        n_samples=3_000, bbox_tolerance_px=6.0, seed=123,
    )
    a = simulate_parametric(**kwargs)
    b = simulate_parametric(**kwargs)
    assert a.debris_volume.median == pytest.approx(b.debris_volume.median)


def test_confidence_interval_is_ordered_and_brackets_the_median():
    v = make_ref("vertical", 2.0, 1.5, 2.5, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 3.5, 5.5, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 150, 400, 320), debris_area_px=5_000,
        n_samples=8_000, bbox_tolerance_px=8.0, seed=5,
    )
    lo, hi = mc.debris_volume.ci(0.90)
    assert lo < mc.debris_volume.median < hi
    assert lo > 0


def test_wider_dimension_bounds_widen_the_interval():
    def run(low, high):
        v = make_ref("vertical", 2.0, low, high, (0, 0, 10, 100))
        h = make_ref("horizontal", 4.5, 4.4, 4.6, (0, 0, 200, 10))
        mc = simulate_parametric(
            vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
            debris_bbox=(0, 150, 400, 320), debris_area_px=5_000,
            n_samples=8_000, seed=11,
        )
        lo, hi = mc.debris_volume.ci(0.90)
        return hi - lo

    assert run(1.2, 2.8) > run(1.9, 2.1)


def test_invalid_samples_are_rejected_not_silently_used():
    """A debris box entirely below the scar yields F_d <= 0 for every sample."""
    v = make_ref("vertical", 2.0, 2.0, 2.0, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.5, 4.5, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 400, 400, 500),
        debris_area_px=5_000, n_samples=500, seed=3,
    )
    assert mc.n_valid == 0
    assert mc.n_rejected_invalid == 500


def test_all_volume_samples_are_non_negative_and_finite():
    v = make_ref("vertical", 3.0, 1.0, 9.0, (0, 0, 10, 100))
    h = make_ref("horizontal", 12.0, 6.0, 18.0, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 100, 400, 320), debris_area_px=20_000,
        n_samples=6_000, bbox_tolerance_px=12.0, seed=99,
    )
    s = mc.debris_volume.samples
    assert s.size > 0
    assert np.all(np.isfinite(s))
    assert np.all(s >= 0)


# --------------------------------------------------------------------------- #
# Ensemble mode
# --------------------------------------------------------------------------- #
def test_ensemble_mode_uses_the_supplied_responses():
    verticals = [
        make_ref("vertical", h, h, h, (0, 0, 10, 100))
        for h in (60.0, 62.0, 63.0, 64.0, 66.0)
    ]
    horizontals = [
        make_ref("horizontal", L, L, L, (0, 0, 400, 10))
        for L in (27.0, 28.0, 28.0, 29.0)
    ]
    mc = simulate_from_ensemble(
        verticals, horizontals,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=10_000, perspective="ground", n_samples=5_000, seed=42,
    )
    assert mc.mode == "ensemble"
    assert mc.n_valid > 0
    # s_v pool is 60/100 .. 66/100
    assert 0.60 <= mc.s_v.median <= 0.66
    assert mc.s_h.median == pytest.approx(28.0 / 400, rel=0.05)
    assert "genuine ensemble" in " ".join(mc.notes)


def test_ensemble_mode_requires_both_axes():
    v = [make_ref("vertical", 2.0, 2.0, 2.0, (0, 0, 10, 100))]
    with pytest.raises(GeometryError):
        simulate_from_ensemble(
            v, [], scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
            debris_area_px=1_000,
        )


def test_summary_table_shape():
    v = make_ref("vertical", 2.0, 1.9, 2.1, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.4, 4.6, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 150, 400, 320), debris_area_px=5_000, n_samples=2_000,
    )
    rows = mc.summary_table()
    assert len(rows) == 6
    assert {"Quantity", "Unit", "Median", "Mean", "SD"} <= set(rows[0])


def test_select_median_reference_picks_median_and_skips_disabled():
    # Heights over 100 px -> pixel scales: 0.60, 0.62, 0.63, 0.64, and disabled 5.00
    refs = [
        make_ref("vertical", 60.0, 58.0, 62.0, (0, 0, 10, 100)),
        make_ref("vertical", 64.0, 62.0, 66.0, (0, 0, 10, 100)),
        make_ref("vertical", 62.0, 60.0, 64.0, (0, 0, 10, 100)),
        make_ref("vertical", 63.0, 61.0, 65.0, (0, 0, 10, 100)),
    ]
    disabled_outlier = make_ref("vertical", 500.0, 490.0, 510.0, (0, 0, 10, 100))
    disabled_outlier.enabled = False
    chosen = select_median_reference([disabled_outlier] + refs)
    assert chosen is not None
    assert chosen.dimension_m in (62.0, 63.0)


def test_ensemble_mode_ignores_disabled_references():
    v1 = make_ref("vertical", 60.0, 60.0, 60.0, (0, 0, 10, 100))
    v_bad = make_ref("vertical", 900.0, 900.0, 900.0, (0, 0, 10, 100))
    v_bad.enabled = False
    h1 = make_ref("horizontal", 28.0, 28.0, 28.0, (0, 0, 400, 10))
    mc = simulate_from_ensemble(
        [v1, v_bad], [h1],
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=10_000, n_samples=500, seed=1,
    )
    assert mc.s_v.median == pytest.approx(0.60)


def test_reference_oversight_warnings_detects_counting_and_text():
    building = ReferenceObject(
        role="vertical", name="residential building", bbox=(0, 0, 10, 100),
        dimension_m=63.0, dimension_low=60.0, dimension_high=66.0, confidence=9.0,
        reasoning="Counted 21 storeys x 3.0 m",
    )
    marking = ReferenceObject(
        role="horizontal", name="road marking text SLOW", bbox=(0, 0, 100, 10),
        dimension_m=2.0, dimension_low=1.8, dimension_high=2.2, confidence=8.0,
        reasoning="Text on road surface",
    )
    car = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    assert reference_oversight_warnings(building)
    assert reference_oversight_warnings(marking)
    assert not reference_oversight_warnings(car)


def test_monte_carlo_tracks_hs_and_ws_outliers():
    v = make_ref("vertical", 2.0, 1.8, 2.2, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=5_000, n_samples=2_000, bbox_tolerance_px=6.0, seed=7,
    )
    assert hasattr(mc, "n_rejected_hs_outliers")
    assert hasattr(mc, "n_rejected_ws_outliers")
    assert mc.n_rejected_hs_outliers >= 0
    assert mc.n_rejected_ws_outliers >= 0


def test_manual_library_for_separates_vertical_and_horizontal():
    from core.reference_detection import (
        MANUAL_HORIZONTAL_LIBRARY,
        MANUAL_VERTICAL_LIBRARY,
        manual_library_for,
    )

    v_lib = manual_library_for("vertical")
    h_lib = manual_library_for("horizontal")

    assert set(MANUAL_VERTICAL_LIBRARY) <= set(v_lib)
    assert set(MANUAL_HORIZONTAL_LIBRARY) <= set(h_lib)
    assert not (set(MANUAL_VERTICAL_LIBRARY) & set(h_lib))
    assert not (set(MANUAL_HORIZONTAL_LIBRARY) & set(v_lib))
    assert "car (vertical)" in v_lib and "car (horizontal)" in h_lib
    assert v_lib["car (vertical)"][0] != h_lib["car (horizontal)"][0]


def test_reference_object_to_row_reports_width_height_and_extent():
    v = make_ref("vertical", 3.0, 2.8, 3.3, (10, 20, 50, 220))
    h = make_ref("horizontal", 6.0, 5.5, 6.5, (100, 300, 400, 360))
    vr = v.to_row()
    hr = h.to_row()
    assert vr["Width (px)"] == 40.0 and vr["Height (px)"] == 200.0 and vr["Pixel extent"] == 200.0
    assert hr["Width (px)"] == 300.0 and hr["Height (px)"] == 60.0 and hr["Pixel extent"] == 300.0


def test_monte_carlo_to_csv_exports_header_and_rows():
    v = make_ref("vertical", 2.0, 1.8, 2.2, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=5_000, n_samples=25, seed=3,
    )
    lines = mc.to_csv().strip().splitlines()
    assert lines[0].startswith("sample,scar_height_m,")
    assert len(lines) == mc.n_valid + 1


def test_distribution_cv_iqr_and_percentile():
    from core.monte_carlo import Distribution

    dist = Distribution("Test", "m", np.array([10.0, 20.0, 30.0, 40.0, 50.0]))
    assert dist.percentile(50.0) == pytest.approx(30.0)
    assert dist.iqr == pytest.approx(20.0)
    assert dist.coefficient_of_variation == pytest.approx(dist.std / 30.0)
    with pytest.raises(ValueError):
        dist.percentile(120.0)


def test_monte_carlo_to_summary_csv_has_six_rows():
    v = make_ref("vertical", 2.0, 1.9, 2.1, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.4, 4.6, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=5_000, n_samples=100, seed=7,
    )
    lines = mc.to_summary_csv().strip().splitlines()
    assert lines[0].startswith("Quantity,Unit,Median,Mean,SD,")
    assert len(lines) == 7


def test_distribution_skewness_probability_percentiles_and_ci_width():
    from core.monte_carlo import Distribution

    dist = Distribution("Test", "m3", np.array([10.0, 12.0, 15.0, 20.0, 50.0]))
    assert dist.skewness > 0
    assert dist.probability_above(15.0) == pytest.approx(0.4)
    pct_rows = dist.percentile_table((25.0, 50.0, 75.0))
    assert [r["Percentile"] for r in pct_rows] == ["P25", "P50", "P75"]
    assert dist.relative_ci_width_pct(0.90) > 0


def test_monte_carlo_json_export_and_compare_runs():
    import json
    from core.monte_carlo import compare_runs

    v1 = make_ref("vertical", 2.0, 1.8, 2.2, (0, 0, 10, 100))
    v2 = make_ref("vertical", 3.0, 2.7, 3.3, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    mc1 = simulate_parametric(
        vertical_ref=v1, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=5_000, n_samples=400, seed=7,
    )
    mc2 = simulate_parametric(
        vertical_ref=v2, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=5_000, n_samples=400, seed=7,
    )

    payload = json.loads(mc1.to_json())
    assert payload["mode"] == "parametric"
    assert len(payload["summary"]) == 6

    diff = compare_runs(mc1, mc2)
    assert diff["median_b_m3"] > diff["median_a_m3"]
    assert diff["median_diff_pct"] > 0



def test_monte_carlo_range_bins_percentiles_csv_and_text_helpers():
    from core.monte_carlo import (
        Distribution,
        mc_plain_text_summary,
        sample_count_warning,
        uncertainty_confidence_label,
        volume_range_summary,
    )

    d = Distribution("Volume", "m3", np.array([10.0, 20.0, 20.0, 22.0, 30.0, 40.0]))
    assert d.probability_between(15.0, 25.0) == pytest.approx(0.5)
    edges, counts = d.histogram_bins(bins=4)
    assert len(edges) == 5 and sum(counts) == 6
    assert np.isfinite(d.mode_estimate(bins=4))

    v = make_ref("vertical", 2.0, 1.8, 2.2, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=5_000, n_samples=300, seed=5,
    )
    assert mc.rejection_rate_pct >= 0.0
    csv_lines = mc.percentiles_to_csv().strip().splitlines()
    assert csv_lines[0] == "Quantity,Unit,P5,P25,P50,P75,P95"
    assert len(csv_lines) == 7

    assert uncertainty_confidence_label(20.0) == "Narrow range"
    assert uncertainty_confidence_label(50.0) == "Moderate range"
    assert uncertainty_confidence_label(100.0) == "Wide range"
    assert uncertainty_confidence_label(180.0) == "Very wide range"
    assert sample_count_warning(0) is not None
    assert sample_count_warning(100, min_recommended=500) is not None
    assert sample_count_warning(600, min_recommended=500) is None
    assert "Most likely around" in volume_range_summary(mc)
    assert "Spread label:" in mc_plain_text_summary(mc)
