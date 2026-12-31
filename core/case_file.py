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
