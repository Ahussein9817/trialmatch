"""The cheap model checks every trial. The strong model rechecks the fragile verdicts."""

from collections.abc import Sequence
from dataclasses import dataclass

from app.eligibility import (
    SYSTEM_PROMPT,
    CheckedRule,
    Overall,
    TrialAnswers,
    check_quotes,
    effect,
    mark_disputed,
    overall,
    rule_key,
    user_prompt,
)
from app.llm import CHEAP, STRONG, BadReply, Model


@dataclass(frozen=True)
class Check:
    verdict: Overall
    rules: list[CheckedRule]
    model: str  # whose verdict this is


def deciding_rules(rules: Sequence[CheckedRule]) -> int:
    """How many rules, on their own, would exclude the patient."""
    return sum(effect(rule) == "fail" for rule in rules)


def review_queue(rules: Sequence[CheckedRule]) -> list[str]:
    """Quotes whose direction a person has to decide."""
    return [rule.quote for rule in rules if effect(rule) == "review"]


def disputed_quotes(first: Sequence[CheckedRule], second: Sequence[CheckedRule]) -> set[str]:
    """Rules the cheap model could not direct, or where the two models read opposite ways."""
    earlier = {rule_key(rule.quote): rule.direction for rule in first}
    found = {quote for quote, direction in earlier.items() if direction == "ambiguous"}
    return found | {
        rule_key(rule.quote)
        for rule in second
        if earlier.get(rule_key(rule.quote), rule.direction) != rule.direction
    }


def needs_second_look(rules: Sequence[CheckedRule], verdict: Overall) -> bool:
    """One wrong answer could flip the verdict, or a quote was not in the trial."""
    return (
        verdict == "eligible"
        or (verdict == "excluded" and deciding_rules(rules) == 1)
        or any(rule.section is None for rule in rules)
    )


def check_with(model: Model, name: str, note: str, criteria: str) -> Check:
    answers = model.ask(name, SYSTEM_PROMPT, user_prompt(note, criteria), TrialAnswers).rules
    rules = check_quotes(answers, criteria)
    return Check(overall(rules, criteria), rules, name)


def route(model: Model, note: str, criteria: str) -> Check:
    first = check_with(model, CHEAP, note, criteria)
    if not needs_second_look(first.rules, first.verdict):
        return first
    try:
        second = check_with(model, STRONG, note, criteria)
    except (BadReply, ValueError):
        # No second opinion, so do not stand behind the fragile first one.
        return Check("uncertain", first.rules, first.model)
    rules = mark_disputed(second.rules, disputed_quotes(first.rules, second.rules))
    return Check(overall(rules, criteria), rules, STRONG)
