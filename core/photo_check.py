"""Photo gate for Module B: reject photographs that are not of a landslide.

Two signals, both from models already used by the app:

* the fine-tuned landslide segmenter (scar / debris detections), and
* the COCO-pretrained YOLOv8 detector (is a person filling the frame?).

A photo is rejected when the landslide model finds nothing, or when people
cover a large part of the frame and no landslide scar is found (portraits,
selfies, street and crowd scenes).
"""
from __future__ import annotations

from dataclasses import dataclass

PERSON_AREA_FRACTION = 0.15   # people together covering >= 15 % of the image


@dataclass
class PhotoCheck:
    ok: bool
    title: str = ""
    message: str = ""


def person_fraction(coco_candidates, width: int, height: int) -> float:
    """Fraction of the image covered by detected people (boxes summed, capped at 1)."""
    if width <= 0 or height <= 0:
        return 0.0
    area = float(width * height)
    total = 0.0
    for c in coco_candidates:
        if c.class_name != "person":
            continue
        x1, y1, x2, y2 = c.bbox
        cx1 = max(0.0, min(float(x1), float(width)))
        cy1 = max(0.0, min(float(y1), float(height)))
        cx2 = max(0.0, min(float(x2), float(width)))
        cy2 = max(0.0, min(float(y2), float(height)))
        total += max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1) / area
    return min(total, 1.0)


def check_photo(seg, coco_candidates) -> PhotoCheck:
    """Decide whether a segmented photograph looks like a landslide."""
    has_scar = any("scar" in d.class_name.lower() for d in seg.detections)
    frac = person_fraction(coco_candidates, seg.image_width, seg.image_height)

    if frac >= PERSON_AREA_FRACTION and not has_scar:
        return PhotoCheck(
            False, "This is a photo of people",
            "This looks like a photo of people, not a landslide. "
            "Upload a photo of the landslide site showing the slope or debris.")
    if not seg.detections:
        return PhotoCheck(
            False, "Not a landslide photo",
            "No landslide scar or debris was found in this image. "
            "Upload a photo of the landslide site, or try a lower confidence threshold.")
    return PhotoCheck(True)


def image_resolution_warning(width: int, height: int, min_side: int = 400) -> str | None:
    """Return a short warning if the uploaded photo is very small."""
    if width <= 0 or height <= 0:
        return "Image size looks invalid."
    if min(width, height) < min_side:
        return (
            f"This photo is small ({width} x {height} px). "
            "A sharper photo makes reference boxes and volume estimates easier to trust."
        )
    return None


def image_aspect_label(width: int, height: int) -> str:
    """Label a photo as landscape, portrait, or square."""
    if width <= 0 or height <= 0:
        return "Unknown"
    ratio = width / height
    if ratio > 1.15:
        return "Landscape"
    if ratio < 0.87:
        return "Portrait"
    return "Square"


def photo_file_size_warning(size_bytes: int, min_kb: int = 15, max_mb: int = 20) -> str | None:
    """Warn if an uploaded photo file looks unusually tiny or very large."""
    if size_bytes < min_kb * 1024:
        return f"This photo file is very small ({size_bytes / 1024:.1f} KB) and may be blurry."
    if size_bytes > max_mb * 1024 * 1024:
        return f"This photo file is large ({size_bytes / (1024 * 1024):.1f} MB) and may take longer."
    return None
