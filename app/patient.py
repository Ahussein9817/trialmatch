"""Read age and sex from a free-text patient note with text patterns.

This is a deliberately simple reader. When it is unsure it returns None, and an
unknown value never removes a trial.
"""

import re
from typing import Literal

PatientSex = Literal["female", "male"]

_AGE = re.compile(
    r"\b(\d{1,3})[\s-]*"
    r"(?:(year|month|week|day)s?[\s-]*old|y/?o\b|(year)(?=\s+(?:man|woman)\b))",
    re.IGNORECASE,
)
# "48 M" or "74M" at the very start of a note.
_AGE_SEX = re.compile(r"^\s*(?:A\s+)?(\d{1,3})\s*([MF])\b")
# "22yo F", "62 yo M".
_LETTER_SEX = re.compile(r"(?:\d\s*y/?o|old)\s+([MF])\b")
_WORD_SEX = re.compile(r"\b(woman|female|girl|lady|man|male|boy|gentleman)\b", re.IGNORECASE)
_PER_YEAR = {"year": 1.0, "month": 12.0, "week": 365.25 / 7, "day": 365.25}
_FEMALE = {"woman", "female", "girl", "lady", "f"}


def patient_age_years(note: str) -> float | None:
    start = _AGE_SEX.match(note)
    if start:
        return float(start[1])
    match = _AGE.search(note)
    if match is None:
        return None
    unit = (match[2] or match[3] or "year").lower()
    return int(match[1]) / _PER_YEAR[unit]


def patient_sex(note: str) -> PatientSex | None:
    short = _AGE_SEX.match(note) or _LETTER_SEX.search(note)
    word = short[short.lastindex or 1] if short else None
    if word is None:
        # Only the opening sentence: later ones often mention a mother or a partner.
        found = _WORD_SEX.search(re.split(r"(?<=[.!?])\s", note, maxsplit=1)[0])
        word = found[1] if found else None
    if word is not None:
        return "female" if word.lower() in _FEMALE else "male"
    # No noun there: go by the pronouns, if only one kind appears.
    she = re.search(r"\b(?:she|her)\b", note, re.IGNORECASE)
    he = re.search(r"\b(?:he|his|him)\b", note, re.IGNORECASE)
    if bool(she) == bool(he):
        return None
    return "female" if she else "male"
