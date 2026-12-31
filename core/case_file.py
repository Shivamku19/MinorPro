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
