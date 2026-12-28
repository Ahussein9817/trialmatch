"""Separate a trial's inclusion rules from its exclusion rules, using the headings."""

import re

# A heading starts a line: "Inclusion Criteria:", "2. Exclusion Criteria",
# "STUDY EXCLUSION CRITERIA - ...", "Key Inclusion:".
# It needs the word "criteria" or a colon, so an ordinary rule such as
# "Inclusion of women is allowed" is not mistaken for one.
_HEADING = re.compile(
    r"^[\W\d]*(?:[A-Za-z]+[ /]){0,3}?(inclusion|exclusion)s?"
    r"(?:\s*:|\s+criteria\b[^:\n]{0,60}?(?::|\s-|$))",
    re.IGNORECASE,
)


def split_criteria(criteria: str) -> tuple[str, str]:
    """Return (inclusion text, exclusion text).

    Text before the first heading counts as inclusion. With no headings at all,
    everything counts as inclusion, so nothing is silently thrown away.
    """
    inclusion: list[str] = []
    exclusion: list[str] = []
    current = inclusion
    for line in criteria.splitlines():
        heading = _HEADING.match(line)
        if heading:
            current = inclusion if heading[1].lower() == "inclusion" else exclusion
        current.append(line)
    return "\n".join(inclusion).strip(), "\n".join(exclusion).strip()
