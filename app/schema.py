"""What one clinical trial looks like inside this project."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Sex = Literal["all", "female", "male"]


class Trial(BaseModel):
    model_config = ConfigDict(frozen=True)

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    title: str
    summary: str = ""
    conditions: tuple[str, ...] = ()
    interventions: tuple[str, ...] = ()
    criteria: str = ""
    sex: Sex = "all"
    # None means the trial states no limit. It does not mean zero.
    min_age_years: float | None = None
    max_age_years: float | None = None
    status: str = ""

    def search_text(self) -> str:
        """The text that keyword and embedding search look at."""
        parts = [self.title, *self.conditions, *self.interventions, self.summary, self.criteria]
        return "\n".join(part for part in parts if part)
