import pytest

from app.filters import can_join
from app.patient import patient_age_years, patient_sex
from app.schema import Trial


@pytest.mark.parametrize(
    ("note", "age", "sex"),
    [
        ("Patient is a 45-year-old man with pain", 45, "male"),
        ("48 M with a h/o HTN", 48, "male"),
        ("74M hx of CAD", 74, "male"),
        ("Pt is a 22yo F with a 5 yr history", 22, "female"),
        ("55yo woman on dialysis", 55, "female"),
        ("Fernandez is a 41 year man", 41, "male"),
        ("A 5 months old male infant", 5 / 12, "male"),
        ("70 y/o with COPD. She uses oxygen.", 70, "female"),
        ("Patient with a 5 yr history of pain", None, None),
    ],
)
def test_reads_age_and_sex(note: str, age: float | None, sex: str | None) -> None:
    assert patient_age_years(note) == age
    assert patient_sex(note) == sex


def test_filter_only_removes_on_a_clear_mismatch() -> None:
    trial = Trial(
        nct_id="NCT00000001", title="t", sex="female", min_age_years=18, max_age_years=65
    )
    assert can_join(trial, 45, "female")
    assert can_join(trial, None, None)
    assert can_join(trial, 65.5, "female")
    assert not can_join(trial, 45, "male")
    assert not can_join(trial, 12, "female")
    assert not can_join(trial, 66, "female")


def test_a_relative_does_not_set_the_patients_sex() -> None:
    note = (
        "A 15-week-old infant is seen. He was born to a 39-year-old woman "
        "who had no prenatal care."
    )
    assert patient_sex(note) == "male"
