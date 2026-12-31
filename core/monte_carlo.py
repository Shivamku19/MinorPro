"""Monte Carlo uncertainty estimation for landslide geometry (paper Section 3.2.2).

The paper runs each LLM sub-prompt 30 times at temperature 1, discards outliers
beyond mean +/- 3 SD, then performs Monte Carlo simulation by random sampling of
s_v, s_h and H_d,ave from the ensemble of responses. The median is reported as
the best estimate, with a 90% confidence interval.

Two sampling modes are provided, and the UI always states which one ran:

* ``ensemble``  - resamples from a genuine ensemble of LLM responses
  (API Mode). Only used when real responses exist.
* ``parametric`` - samples the reference dimensions from the stated
  low/high bounds and perturbs the bounding boxes by a configurable
  pixel tolerance (Local Mode / manual input). This is a labelled
  measurement-uncertainty analysis, NOT the paper's LLM ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.geometry_calculator import (
    BBox,
    GeometryError,
    correction_factor,
    debris_movement_fraction,
)


# --------------------------------------------------------------------------- #
# Outlier rejection
# --------------------------------------------------------------------------- #
def reject_outliers(values: np.ndarray, n_sigma: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Drop samples outside mean +/- n_sigma SD (the paper's criterion).

    Returns ``(kept, rejected)``.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 4:
        return finite, values[~np.isfinite(values)]
    mean, sd = float(finite.mean()), float(finite.std())
    if sd == 0:
        return finite, np.array([])
    mask = np.abs(finite - mean) <= n_sigma * sd
    return finite[mask], finite[~mask]


# --------------------------------------------------------------------------- #
@dataclass
class Distribution:
    name: str
    unit: str
    samples: np.ndarray = field(repr=False)

    @property
    def median(self) -> float:
        return float(np.median(self.samples)) if self.samples.size else float("nan")

    @property
    def mean(self) -> float:
        return float(np.mean(self.samples)) if self.samples.size else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.samples)) if self.samples.size else float("nan")

    @property
    def coefficient_of_variation(self) -> float:
        """Relative spread (SD / mean), or NaN when undefined."""
        mean = self.mean
        if not self.samples.size or not np.isfinite(mean) or mean == 0:
            return float("nan")
        return float(self.std / abs(mean))

    @property
    def iqr(self) -> float:
        """Interquartile range (75th minus 25th percentile)."""
        if not self.samples.size:
            return float("nan")
        q25, q75 = np.percentile(self.samples, [25.0, 75.0])
        return float(q75 - q25)

    @property
    def skewness(self) -> float:
        """Sample skewness showing if the values lean left or right."""
        if self.samples.size < 3:
            return float("nan")
        sd = self.std
        if not np.isfinite(sd) or sd == 0:
            return 0.0
        centred = (self.samples - self.mean) / sd
        return float(np.mean(centred ** 3))

    def percentile(self, q: float) -> float:
        """Return the q-th percentile (0..100) of the samples."""
        if not self.samples.size:
            return float("nan")
        if not 0.0 <= q <= 100.0:
            raise ValueError("Percentile must be between 0 and 100.")
        return float(np.percentile(self.samples, q))

    def probability_above(self, threshold: float) -> float:
        """Return the share of samples (0 to 1) strictly above ``threshold``."""
        if not self.samples.size:
            return float("nan")
        return float(np.mean(self.samples > threshold))

    def probability_between(self, low: float, high: float) -> float:
        """Return the share of samples (0 to 1) between ``low`` and ``high``."""
        if not self.samples.size:
            return float("nan")
        if high < low:
            low, high = high, low
        return float(np.mean((self.samples >= low) & (self.samples <= high)))

    def histogram_bins(self, bins: int = 12) -> tuple[list[float], list[int]]:
        """Return rounded bin edges and sample counts for charts or exports."""
        if not self.samples.size or bins < 1:
            return [], []
        counts, edges = np.histogram(self.samples, bins=bins)
        return [round(float(e), 3) for e in edges], [int(c) for c in counts]

    def mode_estimate(self, bins: int = 20) -> float:
        """Estimate the most common value from the tallest histogram bar."""
        edges, counts = self.histogram_bins(bins=bins)
        if not counts:
            return float("nan")
        idx = int(np.argmax(counts))
        return float((edges[idx] + edges[idx + 1]) / 2.0)

    def percentile_table(
        self, points: tuple[float, ...] = (5.0, 25.0, 50.0, 75.0, 95.0)
    ) -> list[dict[str, float | str]]:
        """Build a short table of common percentile values."""
        rows: list[dict[str, float | str]] = []
        for q in points:
            val = self.percentile(q)
            rows.append({
                "Percentile": f"P{q:g}",
                "Value": round(val, 3) if np.isfinite(val) else float("nan"),
                "Unit": self.unit,
            })
        return rows

    def relative_ci_width_pct(self, level: float = 0.90) -> float:
        """Show how wide the confidence interval is as a percent of the median."""
        med = self.median
        if not self.samples.size or not np.isfinite(med) or med == 0:
            return float("nan")
        lo, hi = self.ci(level)
        return float((hi - lo) / abs(med) * 100.0)

    def ci(self, level: float = 0.90) -> tuple[float, float]:
        if not self.samples.size:
            return (float("nan"), float("nan"))
        lo = (1 - level) / 2 * 100
        return (
            float(np.percentile(self.samples, lo)),
            float(np.percentile(self.samples, 100 - lo)),
        )

    def summary_row(self, level: float = 0.90) -> dict:
        lo, hi = self.ci(level)
        return {
            "Quantity": self.name,
            "Unit": self.unit,
            "Median": round(self.median, 3),
            "Mean": round(self.mean, 3),
            "SD": round(self.std, 3),
            f"{int(level * 100)}% CI low": round(lo, 3),
            f"{int(level * 100)}% CI high": round(hi, 3),
        }


@dataclass
class MonteCarloResult:
    mode: str                       # "ensemble" | "parametric"
    n_requested: int
    n_valid: int
    n_rejected_invalid: int
    n_rejected_outlier: int
    scar_height: Distribution
    scar_width: Distribution
    debris_height_avg: Distribution
    debris_volume: Distribution
    s_v: Distribution
    s_h: Distribution
    ci_level: float = 0.90
    notes: list[str] = field(default_factory=list)
    n_rejected_hs_outliers: int = 0
    n_rejected_ws_outliers: int = 0

    @property
    def rejection_rate_pct(self) -> float:
        """Percent of requested samples removed as invalid or outliers."""
        if self.n_requested <= 0:
            return 0.0
        dropped = self.n_rejected_invalid + self.n_rejected_outlier
        return round(100.0 * dropped / self.n_requested, 1)

    def summary_table(self) -> list[dict]:
        return [
            d.summary_row(self.ci_level)
            for d in (
                self.scar_height, self.scar_width, self.debris_height_avg,
                self.debris_volume, self.s_v, self.s_h,
            )
        ]

    def to_csv(self) -> str:
        """Export simulated samples as a CSV string."""
        import csv
        import io

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "sample", "scar_height_m", "scar_width_m",
            "debris_height_avg_m", "debris_volume_m3", "s_v_m_px", "s_h_m_px",
        ])
        for idx, (hs, ws, hd, vol, sv, sh) in enumerate(
            zip(
                self.scar_height.samples,
                self.scar_width.samples,
                self.debris_height_avg.samples,
                self.debris_volume.samples,
                self.s_v.samples,
                self.s_h.samples,
            ),
            start=1,
        ):
            writer.writerow([idx, f"{hs:.4f}", f"{ws:.4f}", f"{hd:.4f}", f"{vol:.4f}", f"{sv:.6f}", f"{sh:.6f}"])
        return buf.getvalue()

    def to_summary_csv(self) -> str:
        """Export the compact summary statistics table as CSV."""
        import csv
        import io

        rows = self.summary_table()
        if not rows:
            return ""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue()

    def percentiles_to_csv(
        self, points: tuple[float, ...] = (5.0, 25.0, 50.0, 75.0, 95.0)
    ) -> str:
        """Export percentiles for every simulated quantity as CSV."""
        import csv
        import io

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Quantity", "Unit", *[f"P{p:g}" for p in points]])
        for dist in (
            self.scar_height, self.scar_width, self.debris_height_avg,
            self.debris_volume, self.s_v, self.s_h,
        ):
            vals = [
                f"{dist.percentile(p):.3f}" if np.isfinite(dist.percentile(p)) else ""
                for p in points
            ]
            writer.writerow([dist.name, dist.unit, *vals])
        return buf.getvalue()

    def to_json(self) -> str:
        """Export simulation settings and summary stats as JSON."""
        import json

        payload = {
            "mode": self.mode,
            "n_requested": self.n_requested,
            "n_valid": self.n_valid,
            "n_rejected_invalid": self.n_rejected_invalid,
            "n_rejected_outlier": self.n_rejected_outlier,
            "ci_level": self.ci_level,
            "summary": self.summary_table(),
            "notes": list(self.notes),
        }
        return json.dumps(payload, indent=2)


# --------------------------------------------------------------------------- #
# Core simulation
# --------------------------------------------------------------------------- #
def _simulate(
    *,
    sv_samples: np.ndarray,
    sh_samples: np.ndarray,
    scar_bboxes: np.ndarray,
    debris_bboxes: np.ndarray | None,
    debris_area_px: int,
    alpha: float,
    mode: str,
    n_requested: int,
    notes: list[str],
    ci_level: float,
    reject_sigma: float,
) -> MonteCarloResult:
    sv_arr = np.asarray(sv_samples, dtype=float)
    sh_arr = np.asarray(sh_samples, dtype=float)
    scar_arr = np.asarray(scar_bboxes, dtype=float)

    n = len(sv_arr)
    if n == 0:
        empty = np.array([], dtype=float)
        return MonteCarloResult(
            mode=mode,
            n_requested=n_requested,
            n_valid=0,
            n_rejected_invalid=0,
            n_rejected_outlier=0,
            scar_height=Distribution("Scar height H_s", "m", empty),
            scar_width=Distribution("Scar width W_s", "m", empty),
            debris_height_avg=Distribution("Average debris height H_d,ave", "m", empty),
            debris_volume=Distribution("Debris volume V_d", "m3", empty),
            s_v=Distribution("Vertical pixel scale s_v", "m/px", empty),
            s_h=Distribution("Horizontal pixel scale s_h", "m/px", empty),
            ci_level=ci_level,
            notes=notes,
        )

    sx1 = scar_arr[:, 0]
    sy1 = scar_arr[:, 1]
    sx2 = scar_arr[:, 2]
    sy2 = scar_arr[:, 3]

    valid = (
        np.isfinite(sv_arr) & np.isfinite(sh_arr)
        & (sv_arr > 0) & (sh_arr > 0)
        & (sy2 > sy1) & (sx2 > sx1)
    )

    h_s = np.where(valid, (sy2 - sy1) * sv_arr, 0.0)
    w_s = np.where(valid, (sx2 - sx1) * sh_arr, 0.0)

    if debris_bboxes is None:
        fraction = np.zeros(n, dtype=float)
    else:
        debris_arr = np.asarray(debris_bboxes, dtype=float)
        y1d = debris_arr[:, 1]
        denom = np.where(valid, sy2 - sy1, 1.0)
        raw_frac = np.where(valid, (sy2 - y1d) / denom, 0.0)
        fraction = np.clip(raw_frac, 0.0, 1.0)
        valid &= fraction > 0

    h_avg = 0.5 * fraction * h_s
    volume = debris_area_px * sv_arr * sh_arr * h_avg * alpha
    valid &= np.isfinite(volume) & (volume >= 0)

    invalid = int(n - np.count_nonzero(valid))
    heights_arr = h_s[valid]
    widths_arr = w_s[valid]
    h_avgs_arr = h_avg[valid]
    volumes_arr = volume[valid]
    sv_keep_arr = sv_arr[valid]
    sh_keep_arr = sh_arr[valid]

    kept_vol, rejected_vol = reject_outliers(volumes_arr, reject_sigma)
    _, hs_rej = reject_outliers(heights_arr, reject_sigma)
    _, ws_rej = reject_outliers(widths_arr, reject_sigma)

    # Keep the other quantities aligned with the volume samples that survived.
    if volumes_arr.size and rejected_vol.size:
        keep_mask = np.isin(volumes_arr, kept_vol)
    else:
        keep_mask = np.ones(volumes_arr.shape, dtype=bool)

    def arr(values: np.ndarray) -> np.ndarray:
        return values[keep_mask] if values.size == keep_mask.size else values

    return MonteCarloResult(
        mode=mode,
        n_requested=n_requested,
        n_valid=int(keep_mask.sum()),
        n_rejected_invalid=invalid,
        n_rejected_outlier=int(rejected_vol.size),
        scar_height=Distribution("Scar height H_s", "m", arr(heights_arr)),
        scar_width=Distribution("Scar width W_s", "m", arr(widths_arr)),
        debris_height_avg=Distribution("Average debris height H_d,ave", "m", arr(h_avgs_arr)),
        debris_volume=Distribution("Debris volume V_d", "m3", arr(volumes_arr)),
        s_v=Distribution("Vertical pixel scale s_v", "m/px", arr(sv_keep_arr)),
        s_h=Distribution("Horizontal pixel scale s_h", "m/px", arr(sh_keep_arr)),
        ci_level=ci_level,
        notes=notes,
        n_rejected_hs_outliers=int(hs_rej.size),
        n_rejected_ws_outliers=int(ws_rej.size),
    )


# --------------------------------------------------------------------------- #
# Mode 1: resample a genuine LLM ensemble (paper's method)
# --------------------------------------------------------------------------- #
def simulate_from_ensemble(
    vertical_refs: list,
    horizontal_refs: list,
    *,
    scar_bbox: BBox,
    debris_bbox: BBox | None,
    debris_area_px: int,
    perspective: str = "ground",
    deposition_angle_deg: float = 25.0,
    n_samples: int = 10000,
    ci_level: float = 0.90,
    reject_sigma: float = 3.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Monte Carlo over an ensemble of real LLM reference-object responses."""
    vertical_active = [r for r in vertical_refs if getattr(r, "enabled", True)]
    horizontal_active = [r for r in horizontal_refs if getattr(r, "enabled", True)]
    if not vertical_active or not horizontal_active:
        raise GeometryError(
            "Monte Carlo over the LLM ensemble needs at least one enabled vertical and one "
            "enabled horizontal reference response."
        )

    rng = np.random.default_rng(seed)
    sv_pool = np.array([r.pixel_scale for r in vertical_active if r.pixel_scale], dtype=float)
    sh_pool = np.array([r.pixel_scale for r in horizontal_active if r.pixel_scale], dtype=float)
    if sv_pool.size == 0 or sh_pool.size == 0:
        raise GeometryError("No usable pixel scales in the ensemble.")

    sv_pool, sv_out = reject_outliers(sv_pool, reject_sigma)
    sh_pool, sh_out = reject_outliers(sh_pool, reject_sigma)

    notes = [
        f"Resampled from a genuine ensemble of {len(vertical_active)} vertical and "
        f"{len(horizontal_active)} horizontal LLM responses.",
    ]
    if sv_out.size or sh_out.size:
        notes.append(
            f"Rejected {sv_out.size} vertical and {sh_out.size} horizontal ensemble "
            f"outliers beyond mean +/- {reject_sigma:g} SD."
        )

    sv = rng.choice(sv_pool, size=n_samples, replace=True)
    sh = rng.choice(sh_pool, size=n_samples, replace=True)
    scar = np.tile(np.asarray(scar_bbox, dtype=float), (n_samples, 1))
    debris = (
        np.tile(np.asarray(debris_bbox, dtype=float), (n_samples, 1))
        if debris_bbox is not None else None
    )
    alpha = correction_factor(perspective, deposition_angle_deg)

    return _simulate(
        sv_samples=sv, sh_samples=sh, scar_bboxes=scar, debris_bboxes=debris,
        debris_area_px=debris_area_px, alpha=alpha, mode="ensemble",
        n_requested=n_samples, notes=notes, ci_level=ci_level, reject_sigma=reject_sigma,
    )


# --------------------------------------------------------------------------- #
# Mode 2: parametric measurement-uncertainty analysis
# --------------------------------------------------------------------------- #
def _triangular(rng, low: float, mode: float, high: float, n: int) -> np.ndarray:
    """Triangular sampling; degenerates to a constant when low == high."""
    low, high = float(low), float(high)
    mode = float(min(max(mode, low), high))
    if high <= low:
        return np.full(n, mode, dtype=float)
    return rng.triangular(low, mode, high, n)


def simulate_parametric(
    *,
    vertical_ref,
    horizontal_ref,
    scar_bbox: BBox,
    debris_bbox: BBox | None,
    debris_area_px: int,
    perspective: str = "ground",
    deposition_angle_deg: float = 25.0,
    n_samples: int = 10000,
    bbox_tolerance_px: float = 0.0,
    ci_level: float = 0.90,
    reject_sigma: float = 3.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Propagate stated dimension ranges and box tolerance through the equations.

    This is an honest measurement-uncertainty analysis. It is NOT the paper's
    30-response LLM ensemble, and the result is labelled ``mode="parametric"``.
    """
    rng = np.random.default_rng(seed)

    hv = _triangular(
        rng, vertical_ref.dimension_low, vertical_ref.dimension_m,
        vertical_ref.dimension_high, n_samples,
    )
    lh = _triangular(
        rng, horizontal_ref.dimension_low, horizontal_ref.dimension_m,
        horizontal_ref.dimension_high, n_samples,
    )

    def jitter(value: float) -> np.ndarray:
        if bbox_tolerance_px <= 0:
            return np.full(n_samples, value, dtype=float)
        return value + rng.normal(0.0, bbox_tolerance_px / 2.0, n_samples)

    vx1, vy1, vx2, vy2 = vertical_ref.bbox
    hx1, hy1, hx2, hy2 = horizontal_ref.bbox
    v_extent = jitter(vy2) - jitter(vy1)
    h_extent = jitter(hx2) - jitter(hx1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sv = np.where(v_extent > 0, hv / v_extent, np.nan)
        sh = np.where(h_extent > 0, lh / h_extent, np.nan)

    scar = np.column_stack([jitter(v) for v in scar_bbox])
    debris = (
        np.column_stack([jitter(v) for v in debris_bbox]) if debris_bbox is not None else None
    )
    alpha = correction_factor(perspective, deposition_angle_deg)

    notes = [
        "Monte Carlo analysis over the stated measurement ranges.",
        f"Vertical reference '{vertical_ref.name}': {vertical_ref.dimension_low:g}-"
        f"{vertical_ref.dimension_high:g} m (mode {vertical_ref.dimension_m:g} m).",
        f"Horizontal reference '{horizontal_ref.name}': {horizontal_ref.dimension_low:g}-"
        f"{horizontal_ref.dimension_high:g} m (mode {horizontal_ref.dimension_m:g} m).",
    ]
    if bbox_tolerance_px > 0:
        notes.append(
            f"Bounding-box edges perturbed with SD {bbox_tolerance_px / 2:g} px "
            f"(tolerance {bbox_tolerance_px:g} px)."
        )

    return _simulate(
        sv_samples=sv, sh_samples=sh, scar_bboxes=scar, debris_bboxes=debris,
        debris_area_px=debris_area_px, alpha=alpha, mode="parametric",
        n_requested=n_samples, notes=notes, ci_level=ci_level, reject_sigma=reject_sigma,
    )


def compare_runs(run_a: MonteCarloResult, run_b: MonteCarloResult) -> dict[str, float]:
    """Compare median debris volume and interval width between two Monte Carlo runs."""
    med_a = run_a.debris_volume.median
    med_b = run_b.debris_volume.median
    lo_a, hi_a = run_a.debris_volume.ci(run_a.ci_level)
    lo_b, hi_b = run_b.debris_volume.ci(run_b.ci_level)
    diff = med_b - med_a
    pct = (diff / med_a * 100.0) if np.isfinite(med_a) and med_a != 0 else float("nan")
    return {
        "median_a_m3": round(med_a, 1),
        "median_b_m3": round(med_b, 1),
        "median_diff_m3": round(diff, 1),
        "median_diff_pct": round(pct, 1) if np.isfinite(pct) else float("nan"),
        "ci_width_a_m3": round(hi_a - lo_a, 1),
        "ci_width_b_m3": round(hi_b - lo_b, 1),
    }


def uncertainty_confidence_label(relative_ci_pct: float) -> str:
    """Turn relative confidence interval width into a simple label."""
    if not np.isfinite(relative_ci_pct):
        return "Not available"
    if relative_ci_pct <= 35.0:
        return "Narrow range"
    if relative_ci_pct <= 70.0:
        return "Moderate range"
    if relative_ci_pct <= 120.0:
        return "Wide range"
    return "Very wide range"


def sample_count_warning(n_valid: int, min_recommended: int = 500) -> str | None:
    """Warn if too few valid simulation samples survived filtering."""
    if n_valid <= 0:
        return "No valid samples were kept. Check your scar and debris boxes."
    if n_valid < min_recommended:
        return (
            f"Only {n_valid} valid samples survived (below {min_recommended}). "
            "Try more samples or check the reference boxes."
        )
    return None


def volume_range_summary(mc: MonteCarloResult) -> str:
    """Return one simple sentence describing the likely debris volume range."""
    if mc.n_valid <= 0:
        return "No valid volume range could be computed."
    med = mc.debris_volume.median
    lo, hi = mc.debris_volume.ci(mc.ci_level)
    pct = int(mc.ci_level * 100)
    return f"Most likely around {med:,.0f} m³, with a {pct}% range from {lo:,.0f} to {hi:,.0f} m³."


def mc_plain_text_summary(mc: MonteCarloResult) -> str:
    """Build a short copy-pasteable text block of simulation findings."""
    rel = mc.debris_volume.relative_ci_width_pct(mc.ci_level)
    lines = [
        f"Mode: {mc.mode}",
        f"Valid samples: {mc.n_valid:,} of {mc.n_requested:,} ({mc.rejection_rate_pct:.1f}% dropped)",
        volume_range_summary(mc),
        f"Spread label: {uncertainty_confidence_label(rel)}",
    ]
    return "\n".join(lines) + "\n"
