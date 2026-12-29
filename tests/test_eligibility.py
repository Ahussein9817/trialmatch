from app.eligibility import RuleAnswer, check_quotes, effect, mark_disputed, overall, rule_key

CRITERIA = """Inclusion Criteria:
- Age 18 or older
- Confirmed glioma
Exclusion Criteria:
- Pregnant or
  breastfeeding"""


def answer(quote: str, value: str, direction: str | None = None) -> RuleAnswer:
    if direction is None:
        direction = "disqualifier" if quote.startswith(("Pregnant", "Smoker")) else "requirement"
    return RuleAnswer.model_validate(
        {"quote": quote, "direction": direction, "answer": value, "reason": "r"}
    )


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


# Rules 7 and 23 of the hand-check: requirements that a trial lists under Exclusion.
FLIPPED = """Inclusion Criteria:
- Confirmed glioma
Exclusion Criteria:
- Must be able to receive an MRI
- Patients may not have previously been treated with >1 course of radiotherapy."""
MRI = "Must be able to receive an MRI"
COURSES = "Patients may not have previously been treated with >1 course of radiotherapy."


def flipped(quote: str, value: str, direction: str = "requirement") -> str:
    rules = check_quotes(
        [answer("Confirmed glioma", "met"), answer(MRI, "met"), answer(COURSES, "met"),
         answer(quote, value, direction)],
        FLIPPED,
    )
    return overall(rules, FLIPPED)


def test_rule_7_meeting_a_requirement_under_exclusion_passes() -> None:
    (rule,) = check_quotes([answer(MRI, "met", "requirement")], FLIPPED)
    assert (rule.section, effect(rule)) == ("exclusion", "pass")
    assert flipped(MRI, "met") == "eligible"
    assert flipped(MRI, "not_met") == "excluded"


def test_rule_23_negated_requirement_under_exclusion() -> None:
    assert flipped(COURSES, "met") == "eligible"
    assert flipped(COURSES, "not_met") == "excluded"
    (rule,) = check_quotes([answer(COURSES, "unknown", "requirement")], FLIPPED)
    assert effect(rule) == "open"


def test_ambiguous_direction_never_decides() -> None:
    for value in ("met", "not_met", "unknown"):
        (rule,) = check_quotes([answer(MRI, value, "ambiguous")], FLIPPED)
        assert effect(rule) == "review"
    rules = check_quotes([answer("Confirmed glioma", "met"), answer(MRI, "met")], FLIPPED)
    assert overall(mark_disputed(rules, {rule_key(MRI)}), FLIPPED) == "uncertain"


def test_a_bullet_or_number_does_not_change_which_rule_it_is() -> None:
    assert rule_key("- Must be able") == rule_key("2) Must be able") == rule_key("must be able")
    assert rule_key("2 prior regimens") == "2 prior regimens"


def test_a_permission_neither_passes_nor_blocks() -> None:
    for value in ("met", "not_met", "unknown"):
        (rule,) = check_quotes([answer(MRI, value, "permission")], FLIPPED)
        assert effect(rule) == "none"
    assert flipped(MRI, "unknown", "permission") == "eligible"
    only = check_quotes([answer(MRI, "unknown", "permission")], FLIPPED)
    assert overall(only, FLIPPED) == "uncertain"
