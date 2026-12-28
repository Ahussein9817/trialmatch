import pytest

from app.criteria import split_criteria


@pytest.mark.parametrize(
    "heading",
    [
        "Exclusion Criteria:",
        "2. Exclusion Criteria",
        "STUDY EXCLUSION CRITERIA - Candidates are excluded if",
        "Key Exclusion:",
    ],
)
def test_exclusion_headings_are_recognised(heading: str) -> None:
    inclusion, exclusion = split_criteria(f"Inclusion Criteria:\nadults\n{heading}\nsmokers")
    assert inclusion == "Inclusion Criteria:\nadults"
    assert exclusion == f"{heading}\nsmokers"


def test_repeated_headings_alternate() -> None:
    text = "Inclusion:\na\nExclusion:\nb\nInclusion:\nc"
    assert split_criteria(text) == ("Inclusion:\na\nInclusion:\nc", "Exclusion:\nb")


def test_ordinary_rule_is_not_a_heading() -> None:
    assert split_criteria("Inclusion of women is allowed") == ("Inclusion of women is allowed", "")


def test_no_heading_keeps_everything() -> None:
    assert split_criteria("Adults only\nNo prior surgery") == ("Adults only\nNo prior surgery", "")
