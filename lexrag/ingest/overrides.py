"""Act-specific parser overrides keyed by doc_id (Decision Prompt D5)."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ActOverride:
    """Optional per-Act adjustments when standard India Code PDF regexes need help."""

    skip_front_matter_until_chapter_or_section: bool = True
    stop_at_schedule: bool = False
    section_pattern: Optional[str] = None
    arrangement_end_pattern: Optional[str] = None
    notes: str = ""


OVERRIDES: dict[str, ActOverride] = {
    "contract_1872": ActOverride(
        arrangement_end_pattern=r"^(?:Preamble|It is hereby enacted)",
        notes=(
            "Indian Contract Act, 1872 uses 'Preamble—WHEREAS...' / 'It is hereby enacted as follows:—' "
            "after ARRANGEMENT OF SECTIONS rather than 'BE it enacted'."
        ),
    ),
    "it_2000": ActOverride(
        section_pattern=r"^\s*(?:\d+\[)?(\d+[A-Z]{0,2})\.\s+(.+)$",
        notes=(
            "Information Technology Act, 2000 prefixes amended/inserted sections with footnote "
            "superscripts like '2[15.', '3[43A.', '4[82.', '2[84A.'."
        ),
    ),
}
