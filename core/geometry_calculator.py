"""Landslide geometry from pixel measurements (paper Sections 3.2.2, Fig. 6).

Equations implemented, exactly as published:

    s_v      = H_v / (y2v - y1v)                      vertical pixel scale   [m/px]
    s_h      = L_h / (x2h - x1h)                      horizontal pixel scale [m/px]
    H_s      = (y2s - y1s) * s_v                      scar height            [m]
    W_s      = (x2s - x1s) * s_h                      scar width             [m]
    F_d      = (y2s - y1d) / (y2s - y1s)              debris movement fraction [-]
    H_d,max  = F_d * H_s                              maximum debris height  [m]
    H_d,ave  = 0.5 * H_d,max                          average debris height  [m]
    V_d      = A_pixel * s_v * s_h * H_d,ave * alpha  debris volume          [m^3]

    alpha    = 1 / sin(alpha_debris)   for a ground-level photograph
    alpha    = 1                       for a photograph taken above ground

with alpha_debris = 25 degrees (residual friction angle of landslide debris,
after Sun et al., 2005, as adopted by the paper).

Every function validates its inputs and records a warning rather than silently
emitting a physically impossible number.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2


class GeometryError(ValueError):
    """Raised when inputs cannot yield a meaningful geometry."""


# --------------------------------------------------------------------------- #
# Pixel scales
# --------------------------------------------------------------------------- #
def vertical_pixel_scale(height_m: float, bbox: BBox) -> float:
    """s_v = H_v / (y2v - y1v)."""
    _, y1, _, y2 = bbox
    extent = y2 - y1
    if extent <= 0:
        raise GeometryError("Vertical reference bounding box has zero or negative height.")
    if height_m <= 0:
        raise GeometryError("Vertical reference height must be positive.")
    return height_m / extent


def horizontal_pixel_scale(length_m: float, bbox: BBox) -> float:
    """s_h = L_h / (x2h - x1h)."""
    x1, _, x2, _ = bbox
    extent = x2 - x1
    if extent <= 0:
        raise GeometryError("Horizontal reference bounding box has zero or negative width.")
    if length_m <= 0:
        raise GeometryError("Horizontal reference length must be positive.")
    return length_m / extent


# --------------------------------------------------------------------------- #
# Correction factor
# --------------------------------------------------------------------------- #
def correction_factor(perspective: str, deposition_angle_deg: float = 25.0) -> float:
    """alpha = 1/sin(alpha_debris) at ground level, else 1.

    ``perspective`` is ``"ground"`` or ``"above"``.
    """
    if perspective not in {"ground", "above"}:
        raise GeometryError("perspective must be 'ground' or 'above'")
    if perspective == "above":
        return 1.0
    if not 0 < deposition_angle_deg < 90:
        raise GeometryError("Debris deposition angle must lie strictly between 0 and 90 degrees.")
    return 1.0 / math.sin(math.radians(deposition_angle_deg))


# --------------------------------------------------------------------------- #
# Debris movement fraction
# --------------------------------------------------------------------------- #
def debris_movement_fraction(scar_bbox: BBox, debris_bbox: BBox) -> tuple[float, list[str]]:
    """F_d = (y2s - y1d) / (y2s - y1s), clamped to the physical range (0, 1]."""
    _, y1s, _, y2s = scar_bbox
    _, y1d, _, _ = debris_bbox
    denominator = y2s - y1s
    if denominator <= 0:
        raise GeometryError("Scar bounding box has zero or negative height.")

    raw = (y2s - y1d) / denominator
    warnings: list[str] = []
    value = raw
    if raw > 1.0:
        warnings.append(
            f"F_d computed as {raw:.3f} (> 1): the debris bounding box starts above the top of "
            "the scar. Clamped to 1.0; check the segmentation masks."
        )
        value = 1.0
    elif raw <= 0.0:
        warnings.append(
            f"F_d computed as {raw:.3f} (<= 0): the debris bounding box lies entirely below the "
            "scar. The debris height cannot be derived from this geometry."
        )
        value = 0.0
    return value, warnings


# --------------------------------------------------------------------------- #
# Full geometry
# --------------------------------------------------------------------------- #
@dataclass
class GeometryResult:
    """Every intermediate quantity, so the UI can show the full working."""

    s_v: float
    s_h: float
    scar_height_m: float
    scar_width_m: float
    debris_fraction: float
    debris_height_max_m: float
    debris_height_avg_m: float
    debris_area_px: int
    debris_area_m2: float
    alpha: float
    perspective: str
    deposition_angle_deg: float
    debris_volume_m3: float
    scar_bbox: BBox | None = None
    debris_bbox: BBox | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def scar_area_m2(self) -> float:
        """Approximate bounding-box area of the scar in square metres."""
        return self.scar_height_m * self.scar_width_m

    @property
    def scar_aspect_ratio(self) -> float:
        """Height-to-width ratio of the scar, or 0 if width is zero."""
        return self.scar_height_m / self.scar_width_m if self.scar_width_m > 0 else 0.0

    @property
    def debris_to_scar_ratio(self) -> float:
        """Ratio of debris planar area to scar bounding-box area."""
        area = self.scar_area_m2
        return self.debris_area_m2 / area if area > 0 else 0.0

    @property
    def scar_perimeter_m(self) -> float:
        """Approximate perimeter of the scar bounding box in metres."""
        return 2.0 * (self.scar_height_m + self.scar_width_m)

    @property
    def debris_footprint_hectares(self) -> float:
        """Debris planar area converted from square metres to hectares."""
        return self.debris_area_m2 / 10_000.0

    def to_dict(self) -> dict:
        """Return a JSON-ready dictionary of all computed geometry fields."""
        return {
            "s_v_m_per_px": round(self.s_v, 6),
            "s_h_m_per_px": round(self.s_h, 6),
            "scar_height_m": round(self.scar_height_m, 3),
            "scar_width_m": round(self.scar_width_m, 3),
            "scar_area_m2": round(self.scar_area_m2, 2),
            "scar_aspect_ratio": round(self.scar_aspect_ratio, 3),
            "debris_fraction": round(self.debris_fraction, 4),
            "debris_height_max_m": round(self.debris_height_max_m, 3),
            "debris_height_avg_m": round(self.debris_height_avg_m, 3),
            "debris_area_px": self.debris_area_px,
            "debris_area_m2": round(self.debris_area_m2, 2),
            "alpha": round(self.alpha, 5),
            "perspective": self.perspective,
            "deposition_angle_deg": self.deposition_angle_deg,
            "debris_volume_m3": round(self.debris_volume_m3, 2),
            "size_class": classify_landslide_size(self.debris_volume_m3),
            "estimated_mass_tonnes": round(estimated_mass_tonnes(self.debris_volume_m3), 1),
            "warnings": list(self.warnings),
        }

    def steps(self) -> list[dict]:
        """Ordered calculation trace for display in the report."""
        sb = self.scar_bbox or (0, 0, 0, 0)
        db = self.debris_bbox or (0, 0, 0, 0)
        return [
            {"Step": "Vertical pixel scale", "Symbol": "s_v",
             "Formula": "H_v / (y2v - y1v)",
             "Value": f"{self.s_v:.5f} m/px"},
            {"Step": "Horizontal pixel scale", "Symbol": "s_h",
             "Formula": "L_h / (x2h - x1h)",
             "Value": f"{self.s_h:.5f} m/px"},
            {"Step": "Scar height", "Symbol": "H_s",
             "Formula": f"({sb[3]:.1f} - {sb[1]:.1f}) x {self.s_v:.5f}",
             "Value": f"{self.scar_height_m:.2f} m"},
            {"Step": "Scar width", "Symbol": "W_s",
             "Formula": f"({sb[2]:.1f} - {sb[0]:.1f}) x {self.s_h:.5f}",
             "Value": f"{self.scar_width_m:.2f} m"},
            {"Step": "Debris movement fraction", "Symbol": "F_d",
             "Formula": f"({sb[3]:.1f} - {db[1]:.1f}) / ({sb[3]:.1f} - {sb[1]:.1f})",
             "Value": f"{self.debris_fraction:.3f}"},
            {"Step": "Maximum debris height", "Symbol": "H_d,max",
             "Formula": f"{self.debris_fraction:.3f} x {self.scar_height_m:.2f}",
             "Value": f"{self.debris_height_max_m:.2f} m"},
            {"Step": "Average debris height", "Symbol": "H_d,ave",
             "Formula": f"0.5 x {self.debris_height_max_m:.2f}",
             "Value": f"{self.debris_height_avg_m:.2f} m"},
            {"Step": "Debris planar area", "Symbol": "A_pixel x s_v x s_h",
             "Formula": f"{self.debris_area_px:,} px x {self.s_v:.5f} x {self.s_h:.5f}",
             "Value": f"{self.debris_area_m2:.1f} m2"},
            {"Step": "Correction factor", "Symbol": "alpha",
             "Formula": (f"1 / sin({self.deposition_angle_deg:g} deg)"
                         if self.perspective == "ground" else "1 (photo taken above ground)"),
             "Value": f"{self.alpha:.4f}"},
            {"Step": "Debris volume", "Symbol": "V_d",
             "Formula": "A_pixel x s_v x s_h x H_d,ave x alpha",
             "Value": f"{self.debris_volume_m3:,.1f} m3"},
        ]

    def steps_to_csv(self) -> str:
        """Export the ordered calculation steps as a CSV string."""
        import csv
        import io

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["Step", "Symbol", "Formula", "Value"])
        writer.writeheader()
        writer.writerows(self.steps())
        return buf.getvalue()


def compute_geometry(
    *,
    scar_bbox: BBox | None,
    debris_bbox: BBox | None,
    debris_area_px: int,
    s_v: float,
    s_h: float,
    perspective: str = "ground",
    deposition_angle_deg: float = 25.0,
) -> GeometryResult:
    """Run the full geometry chain from pixel scales and segmentation boxes."""
    if s_v <= 0 or s_h <= 0:
        raise GeometryError("Pixel scales must be positive.")
    if scar_bbox is None:
        raise GeometryError(
            "No landslide scar was segmented, so the scar height and the debris height "
            "cannot be derived."
        )

    warnings: list[str] = []
    x1s, y1s, x2s, y2s = scar_bbox
    scar_height = (y2s - y1s) * s_v
    scar_width = (x2s - x1s) * s_h
    if scar_height <= 0 or scar_width <= 0:
        raise GeometryError("Scar bounding box is degenerate.")

    if debris_bbox is None:
        warnings.append(
            "No landslide debris was segmented. Debris height and volume are not reported."
        )
        alpha = correction_factor(perspective, deposition_angle_deg)
        return GeometryResult(
            s_v=s_v, s_h=s_h, scar_height_m=scar_height, scar_width_m=scar_width,
            debris_fraction=0.0, debris_height_max_m=0.0, debris_height_avg_m=0.0,
            debris_area_px=0, debris_area_m2=0.0, alpha=alpha, perspective=perspective,
            deposition_angle_deg=deposition_angle_deg, debris_volume_m3=0.0,
            scar_bbox=scar_bbox, debris_bbox=None, warnings=warnings,
        )

    fraction, frac_warnings = debris_movement_fraction(scar_bbox, debris_bbox)
    warnings.extend(frac_warnings)

    h_max = fraction * scar_height
    h_avg = 0.5 * h_max

    if debris_area_px <= 0:
        warnings.append("The debris mask has zero pixel area, so the volume evaluates to zero.")
    area_m2 = debris_area_px * s_v * s_h

    alpha = correction_factor(perspective, deposition_angle_deg)
    volume = area_m2 * h_avg * alpha

    if volume < 0:
        raise GeometryError("Computed a negative debris volume; inputs are inconsistent.")

    return GeometryResult(
        s_v=s_v, s_h=s_h,
        scar_height_m=scar_height, scar_width_m=scar_width,
        debris_fraction=fraction,
        debris_height_max_m=h_max, debris_height_avg_m=h_avg,
        debris_area_px=int(debris_area_px), debris_area_m2=area_m2,
        alpha=alpha, perspective=perspective,
        deposition_angle_deg=deposition_angle_deg,
        debris_volume_m3=volume,
        scar_bbox=scar_bbox, debris_bbox=debris_bbox,
        warnings=warnings,
    )


def classify_landslide_size(volume_m3: float) -> str:
    """Rough size bucket based on estimated debris volume in cubic metres."""
    if volume_m3 <= 0:
        return "Not estimated"
    if volume_m3 < 50:
        return "Very small"
    if volume_m3 < 500:
        return "Small"
    if volume_m3 < 5_000:
        return "Medium"
    if volume_m3 < 50_000:
        return "Large"
    return "Very large"


def estimated_mass_tonnes(volume_m3: float, density_t_m3: float = 1.8) -> float:
    """Estimate debris mass in metric tonnes assuming bulk soil density."""
    if volume_m3 < 0 or density_t_m3 <= 0:
        raise GeometryError("Volume cannot be negative and density must be positive.")
    return volume_m3 * density_t_m3


def correction_sensitivity_note(deposition_angle_deg: float = 25.0) -> str:
    """Explain how much ground-level angle correction scales the volume."""
    alpha = correction_factor("ground", deposition_angle_deg)
    return (
        f"Ground-level photos multiply planar volume by {alpha:.2f}x "
        f"(at {deposition_angle_deg:g} deg slope angle) compared with overhead photos."
    )


def volume_conversions(volume_m3: float, truck_m3: float = 10.0) -> dict[str, float]:
    """Convert debris volume into cubic yards and rough dump truck loads."""
    if volume_m3 < 0 or truck_m3 <= 0:
        raise GeometryError("Volume cannot be negative and truck size must be positive.")
    return {
        "cubic_metres": round(volume_m3, 2),
        "cubic_yards": round(volume_m3 * 1.30795, 2),
        "truck_loads": round(volume_m3 / truck_m3, 1),
    }


def compare_perspectives(geom: GeometryResult) -> dict[str, float]:
    """Show the debris volume estimate for both overhead and ground-level photos."""
    overhead_vol = geom.debris_area_m2 * geom.debris_height_avg_m
    ground_alpha = correction_factor("ground", geom.deposition_angle_deg)
    ground_vol = overhead_vol * ground_alpha
    return {
        "overhead_m3": round(overhead_vol, 2),
        "ground_m3": round(ground_vol, 2),
        "multiplier": round(ground_alpha, 4),
    }


def angle_sensitivity_table(
    geom: GeometryResult,
    angles: tuple[float, ...] = (15.0, 20.0, 25.0, 30.0, 35.0, 45.0),
) -> list[dict[str, float]]:
    """Show how the ground-level debris volume changes across different slope angles."""
    base_volume = geom.debris_area_m2 * geom.debris_height_avg_m
    rows: list[dict[str, float]] = []
    for angle in angles:
        alpha = correction_factor("ground", angle)
        rows.append({
            "angle_deg": float(angle),
            "alpha": round(alpha, 4),
            "volume_m3": round(base_volume * alpha, 1),
        })
    return rows


SOIL_DENSITIES_T_M3: dict[str, float] = {
    "Mixed wet soil (default)": 1.8,
    "Loose dry sand": 1.5,
    "Wet clay": 1.9,
    "Gravel and soil": 2.0,
    "Rock and boulder debris": 2.3,
}


def density_for_material(material: str) -> float:
    """Return a typical bulk density (t/m3) for the chosen landslide material."""
    return SOIL_DENSITIES_T_M3.get(material, 1.8)


def estimate_excavator_hours(volume_m3: float, rate_m3_per_hour: float = 45.0) -> float:
    """Rough cleanup time in excavator hours for a given debris volume."""
    if volume_m3 < 0 or rate_m3_per_hour <= 0:
        raise GeometryError("Volume cannot be negative and cleanup rate must be positive.")
    return round(volume_m3 / rate_m3_per_hour, 1)


def format_volume_short(volume_m3: float) -> str:
    """Format debris volume into a short readable string."""
    if volume_m3 >= 1_000_000:
        return f"{volume_m3 / 1_000_000:.2f}M m³"
    if volume_m3 >= 10_000:
        return f"{volume_m3 / 1_000:.1f}k m³"
    return f"{volume_m3:,.0f} m³"


def scale_ratio_warning(s_v: float, s_h: float, max_ratio: float = 2.5) -> str | None:
    """Warn if vertical and horizontal pixel scales look very far apart."""
    if s_v <= 0 or s_h <= 0:
        return "Pixel scales should both be positive numbers."
    ratio = max(s_v / s_h, s_h / s_v)
    if ratio > max_ratio:
        return (
            f"Vertical and horizontal scales differ by {ratio:.1f}x. "
            "Check your reference boxes or camera angle before trusting the volume."
        )
    return None


def estimate_error_for_scale_change(volume_m3: float, pct: float = 10.0) -> dict[str, float]:
    """Show how much volume moves if both pixel scales change by +/- ``pct`` percent."""
    if volume_m3 < 0:
        raise GeometryError("Volume cannot be negative.")
    factor_lo = max(0.0, 1.0 - pct / 100.0) ** 3
    factor_hi = (1.0 + pct / 100.0) ** 3
    return {
        "pct": float(pct),
        "low_m3": round(volume_m3 * factor_lo, 1),
        "high_m3": round(volume_m3 * factor_hi, 1),
    }


def geometry_summary_bullets(geom: GeometryResult) -> list[str]:
    """Return short plain-language takeaways from a computed geometry result."""
    size = classify_landslide_size(geom.debris_volume_m3)
    conv = volume_conversions(geom.debris_volume_m3)
    bullets = [
        f"Rough size category: {size} ({geom.debris_volume_m3:,.0f} m³).",
        f"The scar is about {geom.scar_height_m:.1f} m tall by {geom.scar_width_m:.1f} m wide.",
        f"Average debris depth is around {geom.debris_height_avg_m:.2f} m.",
        f"Hauling this volume would take roughly {conv['truck_loads']:,.0f} dump truck loads (10 m³ each).",
    ]
    return bullets


def angle_table_to_csv(
    geom: GeometryResult,
    angles: tuple[float, ...] = (15.0, 20.0, 25.0, 30.0, 35.0, 45.0),
) -> str:
    """Export the slope-angle sensitivity table as a CSV string."""
    import csv
    import io

    rows = angle_sensitivity_table(geom, angles=angles)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["angle_deg", "alpha", "volume_m3"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
