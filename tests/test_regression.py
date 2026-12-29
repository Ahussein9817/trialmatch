"""Fails if a code change makes the search rank a tiny made-up set worse.

It runs the real keyword search, merge and filter. Meaning search is left empty, so no
model or data download is needed. The full scores come from python -m evals.run.
"""

from app.retrieval import Retriever
from app.schema import Sex, Trial


def trial(number: int, title: str, rules: str, sex: Sex = "all", low: float | None = None) -> Trial:
    return Trial(
        nct_id=f"NCT{number:08d}",
        title=title,
        summary="",
        conditions=(title,),
        interventions=(),
        criteria=rules,
        sex=sex,
        min_age_years=low,
        max_age_years=None,
        status="",
    )


TRIALS = [
    trial(1, "Glioma radiation study", "Inclusion Criteria:\n- Confirmed glioma"),
    trial(2, "Glioma in the elderly", "Inclusion Criteria:\n- Confirmed glioma", low=70),
    trial(3, "Asthma inhaler study", "Inclusion Criteria:\n- Asthma"),
    trial(4, "Asthma in women", "Inclusion Criteria:\n- Asthma", sex="female"),
    trial(5, "Knee surgery recovery", "Exclusion Criteria:\n- Glioma\n- Asthma"),
    trial(6, "Diabetes diet study", "Inclusion Criteria:\n- Diabetes"),
]

# note -> the one trial that should come back
CASES = {
    "45 M with glioma": ["NCT00000001"],  # not the 70+ trial, not the one excluding glioma
    "30 M with asthma": ["NCT00000003"],  # not the women-only trial
}


def test_search_has_not_got_worse() -> None:
    retriever = Retriever(TRIALS, meaning_search=lambda note: [])
    for note, expected in CASES.items():
        assert retriever.search(note, 10) == expected, note
