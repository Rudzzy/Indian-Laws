"""Act-specific parser overrides keyed by doc_id (Decision Prompt D5)."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ActOverride:
    """Optional per-Act adjustments when standard India Code PDF regexes need help."""

    skip_front_matter_until_chapter_or_section: bool = True
    stop_at_schedule: bool = True
    section_pattern: Optional[str] = None
    arrangement_end_pattern: Optional[str] = None
    notes: str = ""


OVERRIDES: dict[str, ActOverride] = {}
