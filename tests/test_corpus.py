import zipfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.corpus import clean_block, iter_trials, parse_age, parse_trial

# Made-up trial for testing. Not real data.
XML = b"""<clinical_study>
  <id_info><nct_id>NCT00000001</nct_id></id_info>
  <brief_title>Made-up asthma study</brief_title>
  <brief_summary><textblock>
      A   test summary.
  </textblock></brief_summary>
  <overall_status>Recruiting</overall_status>
  <condition>Asthma</condition>
  <intervention><intervention_name>Placebo</intervention_name></intervention>
  <eligibility>
    <criteria><textblock>
Inclusion: adults
Exclusion: smokers
    </textblock></criteria>
    <gender>Female</gender>
    <minimum_age>18 Years</minimum_age>
    <maximum_age>N/A</maximum_age>
  </eligibility>
</clinical_study>"""


def test_parse_trial() -> None:
    trial = parse_trial(XML)
    assert trial.nct_id == "NCT00000001"
    assert trial.summary == "A test summary."
    assert trial.conditions == ("Asthma",)
    assert trial.criteria.splitlines() == ["Inclusion: adults", "Exclusion: smokers"]
    assert trial.sex == "female"
    assert trial.min_age_years == 18
    assert trial.max_age_years is None
    assert "Asthma" in trial.search_text()


@pytest.mark.parametrize(
    ("text", "years"),
    [("6 Months", 0.5), ("1 Year", 1.0), ("N/A", None), ("", None)],
)
def test_parse_age(text: str, years: float | None) -> None:
    assert parse_age(text) == years


def test_missing_id_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_trial(b"<clinical_study><brief_title>x</brief_title></clinical_study>")


def test_iter_trials_reads_zip(tmp_path: Path) -> None:
    path = tmp_path / "corpus.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a/NCT00000001.xml", XML)
        archive.writestr("a/readme.txt", "ignored")
    assert [trial.nct_id for trial in iter_trials(path)] == ["NCT00000001"]


def test_clean_block_tidies_without_joining_lines() -> None:
    raw = "\n      First  rule\r\n      wraps here\r\n\r\n\r\n\r\n      -  Second rule\r\n    "
    assert clean_block(raw) == "First rule\nwraps here\n\n- Second rule"
