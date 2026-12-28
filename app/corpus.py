"""Turn ClinicalTrials.gov XML into Trial objects.

The files are outside data: they are parsed, never executed, and read straight from
the zip archives without extracting them to disk.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path

from app.schema import Sex, Trial

_YEARS_PER_UNIT = {
    "year": 1.0,
    "month": 1 / 12,
    "week": 7 / 365.25,
    "day": 1 / 365.25,
    "hour": 1 / (365.25 * 24),
    "minute": 1 / (365.25 * 24 * 60),
}


def parse_age(text: str) -> float | None:
    """'18 Years' -> 18.0, '6 Months' -> 0.5, 'N/A' or empty -> None."""
    pattern = r"(\d+)\s+(year|month|week|day|hour|minute)s?"
    match = re.fullmatch(pattern, text.strip(), re.IGNORECASE)
    if match is None:
        return None
    return int(match[1]) * _YEARS_PER_UNIT[match[2].lower()]


def parse_sex(text: str) -> Sex:
    value = text.strip().lower()
    if value == "female":
        return "female"
    if value == "male":
        return "male"
    return "all"


def _text(root: ET.Element, path: str) -> str:
    """Text at `path` with runs of spaces and newlines collapsed; '' if missing."""
    return " ".join((root.findtext(path) or "").split())


def _all_text(root: ET.Element, path: str) -> tuple[str, ...]:
    values = (" ".join((node.text or "").split()) for node in root.findall(path))
    return tuple(value for value in values if value)


def clean_block(text: str) -> str:
    """Tidy a multi-line block without joining lines.

    Removes indentation, carriage returns and repeated spaces. Runs of blank lines
    become one blank line, which keeps sections apart.
    """
    lines = (" ".join(line.split()) for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_trial(xml: bytes) -> Trial:
    root = ET.fromstring(xml)
    return Trial(
        nct_id=_text(root, "id_info/nct_id"),
        title=_text(root, "brief_title") or _text(root, "official_title"),
        summary=_text(root, "brief_summary/textblock"),
        conditions=_all_text(root, "condition"),
        interventions=_all_text(root, "intervention/intervention_name"),
        # Line breaks are kept, but one rule can wrap over several lines.
        criteria=clean_block(root.findtext("eligibility/criteria/textblock") or ""),
        sex=parse_sex(_text(root, "eligibility/gender")),
        min_age_years=parse_age(_text(root, "eligibility/minimum_age")),
        max_age_years=parse_age(_text(root, "eligibility/maximum_age")),
        status=_text(root, "overall_status"),
    )


def iter_trials(zip_path: Path) -> Iterator[Trial]:
    """Yield trials one at a time, so the whole corpus never sits in memory at once."""
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if name.endswith(".xml"):
                yield parse_trial(archive.read(name))
