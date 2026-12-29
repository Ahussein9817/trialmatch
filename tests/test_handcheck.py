import pytest

from evals.handcheck import group, read_answers


def test_group_depends_on_section() -> None:
    assert group("disqualifier", "met") == group("requirement", "not_met") == "deciding"
    assert group("requirement", "met") == group("disqualifier", "not_met") == "passing"


def test_reads_filled_answers_and_skips_blanks() -> None:
    sheet = "## Rule 1\nx\nYour answer: MET\n\n## Rule 2\ny\nYour answer: \n"
    assert read_answers(sheet) == {1: "met"}
    with pytest.raises(ValueError):
        read_answers("## Rule 1\nYour answer: yes\n")
