"""Remove trials the patient cannot join because of stated age or sex limits."""

from app.patient import PatientSex
from app.schema import Trial


def can_join(trial: Trial, age: float | None, sex: PatientSex | None) -> bool:
    """False only when a stated limit clearly rules the patient out."""
    if sex is not None and trial.sex != "all" and trial.sex != sex:
        return False
    if age is None:
        return True
    if trial.min_age_years is not None and age < trial.min_age_years:
        return False
    # "Maximum 65 Years" includes someone aged 65 and some months.
    return trial.max_age_years is None or int(age) <= trial.max_age_years
