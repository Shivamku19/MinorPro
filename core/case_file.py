"""Simple case details, checklist, and save/load helpers."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CaseMeta:
    """Basic details a user can fill in for an investigation."""

    case_name: str = ""
    location: str = ""
    investigator: str = ""
    event_date: str = ""
    notes: str = ""
    tags: list[str] = field(default_factory=list)


def validate_case_name(name: str, max_len: int = 80) -> str:
    """Clean up a case name by trimming spaces and limiting its length."""
    cleaned = " ".join((name or "").split())
    if not cleaned:
        return "Untitled case"
    return cleaned[:max_len].strip()


def case_to_dict(meta: CaseMeta, *, steps_done: dict[str, bool] | None = None) -> dict:
    """Turn case details and step progress into a plain dictionary."""
    return {
        "case_name": validate_case_name(meta.case_name),
        "location": (meta.location or "").strip(),
        "investigator": (meta.investigator or "").strip(),
        "event_date": (meta.event_date or "").strip(),
        "notes": (meta.notes or "").strip(),
        "tags": [t.strip() for t in (meta.tags or []) if t.strip()],
        "steps_done": dict(steps_done or {}),
    }


def export_case_json(
    meta: CaseMeta,
    *,
    steps_done: dict[str, bool] | None = None,
    summary_stats: dict | None = None,
) -> str:
    """Save case details and quick step numbers as readable JSON."""
    import json
    from datetime import datetime

    payload = case_to_dict(meta, steps_done=steps_done)
    payload["saved_at"] = datetime.now().isoformat(timespec="seconds")
    if summary_stats:
        payload["summary_stats"] = dict(summary_stats)
    return json.dumps(payload, indent=2, default=str)


def load_case_json(raw_json: str) -> tuple[CaseMeta, dict[str, bool]]:
    """Read a saved case JSON string back into CaseMeta and step flags."""
    import json

    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError("Saved case file must be a JSON object.")
    tags_raw = data.get("tags") or []
    tags = [str(t).strip() for t in tags_raw if str(t).strip()] if isinstance(tags_raw, list) else []
    meta = CaseMeta(
        case_name=str(data.get("case_name", "")),
        location=str(data.get("location", "")),
        investigator=str(data.get("investigator", "")),
        event_date=str(data.get("event_date", "")),
        notes=str(data.get("notes", "")),
        tags=tags,
    )
    steps_raw = data.get("steps_done") or {}
    steps = {str(k): bool(v) for k, v in steps_raw.items()} if isinstance(steps_raw, dict) else {}
    return meta, steps


def build_case_checklist(
    *,
    has_doc: bool = False,
    has_summary: bool = False,
    has_image: bool = False,
    has_geometry: bool = False,
    has_mc: bool = False,
    has_rainfall: bool = False,
    has_report: bool = False,
) -> list[tuple[str, bool, str]]:
    """Return a simple list of (label, done, hint) items for one investigation."""
    return [
        ("Load witness report", has_doc, "Upload or pick a sample PDF in Step 1."),
        ("Build witness timeline", has_summary, "Ask a question and write the timeline in Step 1."),
        ("Segment site photo", has_image, "Upload or pick a landslide photo in Step 2."),
        ("Measure landslide size", has_geometry, "Set both reference objects and press Compute."),
        ("Check volume range", has_mc, "Run the uncertainty check in Step 2."),
        ("Load rainfall data", has_rainfall, "Use a sample, live ERA5, or CSV in Step 3."),
        ("Create final PDF", has_report, "Press Create PDF in Step 4 to save your report."),
    ]


def checklist_progress(items: list[tuple[str, bool, str]]) -> tuple[int, int, int]:
    """Return (done_count, total_count, percent) for a checklist."""
    total = len(items)
    if total == 0:
        return 0, 0, 0
    done = sum(1 for _, ok, _ in items if ok)
    return done, total, int(round(100.0 * done / total))


def format_case_summary_line(meta: CaseMeta) -> str:
    """Turn case details into one short line for the top of the app."""
    parts = [validate_case_name(meta.case_name)]
    if (meta.location or "").strip():
        parts.append(meta.location.strip())
    if (meta.event_date or "").strip():
        parts.append(meta.event_date.strip())
    if (meta.investigator or "").strip():
        parts.append(f"by {meta.investigator.strip()}")
    return " · ".join(parts)
