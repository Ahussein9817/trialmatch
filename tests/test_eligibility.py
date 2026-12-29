from app.eligibility import RuleAnswer, check_quotes, overall

CRITERIA = """Inclusion Criteria:
- Age 18 or older
- Confirmed glioma
Exclusion Criteria:
- Pregnant or
  breastfeeding"""


def answer(quote: str, value: str) -> RuleAnswer:
    return RuleAnswer.model_validate({"quote": quote, "answer": value, "reason": "r"})


def verdict(*answers: RuleAnswer) -> str:
    return overall(check_quotes(answers, CRITERIA), CRITERIA)


def test_quote_may_differ_in_spacing_and_case() -> None:
    (rule,) = check_quotes([answer("pregnant or breastfeeding", "not_met")], CRITERIA)
    assert (rule.section, rule.answer) == ("exclusion", "not_met")


def test_invented_or_empty_quote_becomes_unknown() -> None:
    for quote in ("No prior chemotherapy", "", "  "):
        (rule,) = check_quotes([answer(quote, "met")], CRITERIA)
        assert (rule.section, rule.answer) == (None, "unknown")


def test_all_rules_passed_is_eligible() -> None:
    assert (
        verdict(
            answer("Age 18 or older", "met"),
            answer("Confirmed glioma", "met"),
            answer("Pregnant or breastfeeding", "not_met"),
        )
        == "eligible"
    )


def test_one_unknown_is_uncertain() -> None:
    assert (
        verdict(
            answer("Age 18 or older", "met"),
            answer("Confirmed glioma", "unknown"),
            answer("Pregnant or breastfeeding", "not_met"),
        )
        == "uncertain"
    )


def test_met_exclusion_or_failed_inclusion_excludes() -> None:
    assert verdict(answer("Pregnant or breastfeeding", "met")) == "excluded"
    assert verdict(answer("Confirmed glioma", "not_met")) == "excluded"


def test_skipping_the_exclusion_rules_is_not_eligible() -> None:
    assert verdict(answer("Age 18 or older", "met")) == "uncertain"
    assert verdict() == "uncertain"


def test_invented_exclusion_cannot_exclude() -> None:
    assert verdict(answer("Smoker", "met")) == "uncertain"
