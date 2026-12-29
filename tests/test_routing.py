from typing import Any

from app.eligibility import TrialAnswers
from app.llm import CHEAP, STRONG, BadReply
from app.routing import review_queue, route

CRITERIA = """Inclusion Criteria:
- Age 18 or older
- Confirmed glioma"""


def replies(*answers: tuple[str, str]) -> TrialAnswers:
    return TrialAnswers.model_validate(
        {
            "rules": [
                {"quote": q, "direction": "requirement", "answer": a, "reason": "r"}
                for q, a in answers
            ]
        }
    )


class FakeModel:
    def __init__(self, cheap: TrialAnswers, strong: TrialAnswers | None) -> None:
        self.by_name = {CHEAP: cheap, STRONG: strong}
        self.asked: list[str] = []

    def ask(self, name: str, *_: Any) -> TrialAnswers:
        self.asked.append(name)
        reply = self.by_name[name]
        if reply is None:
            raise BadReply("refusal")
        return reply


def test_solid_exclusion_stays_cheap() -> None:
    cheap = replies(("Age 18 or older", "not_met"), ("Confirmed glioma", "not_met"))
    model = FakeModel(cheap, None)
    assert route(model, "note", CRITERIA).verdict == "excluded"  # type: ignore[arg-type]
    assert model.asked == [CHEAP]


def test_one_rule_exclusion_is_rechecked() -> None:
    cheap = replies(("Age 18 or older", "not_met"), ("Confirmed glioma", "met"))
    strong = replies(("Age 18 or older", "unknown"), ("Confirmed glioma", "met"))
    check = route(FakeModel(cheap, strong), "note", CRITERIA)  # type: ignore[arg-type]
    assert (check.verdict, check.model) == ("uncertain", STRONG)


def test_failed_recheck_becomes_uncertain() -> None:
    cheap = replies(("Age 18 or older", "met"), ("Confirmed glioma", "met"))
    check = route(FakeModel(cheap, None), "note", CRITERIA)  # type: ignore[arg-type]
    assert check.verdict == "uncertain"


def test_models_reading_opposite_directions_go_to_review() -> None:
    cheap = replies(("Age 18 or older", "met"), ("Confirmed glioma", "not_met"))
    strong = replies(("Age 18 or older", "met"), ("Confirmed glioma", "met"))
    strong.rules[1].direction = "disqualifier"  # would exclude on its own
    check = route(FakeModel(cheap, strong), "note", CRITERIA)  # type: ignore[arg-type]
    assert check.verdict == "uncertain"
    assert review_queue(check.rules) == ["Confirmed glioma"]
