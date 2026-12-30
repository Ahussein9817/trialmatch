from typing import Any

from demo.build import patient_trials, trial_entry


def result(verdict: str, answer: str) -> dict[str, Any]:
    rule = {
        "quote": "Age over 18",
        "direction": "requirement",
        "answer": answer,
        "reason": "r",
        "section": "inclusion",
    }
    return {"verdict": verdict, "rules": [rule]}


def test_unfinished_check_is_uncertain_with_no_rules() -> None:
    card = trial_entry("NCT00000001", "T", "eligible", None)
    assert card["verdict"] == "uncertain"
    assert card["rules"] == []


def test_unknown_answer_is_shown_as_open_not_passed() -> None:
    card = trial_entry("NCT00000001", "T", "eligible", result("uncertain", "unknown"))
    assert card["rules"][0]["effect"] == "open"


def test_trials_are_ordered_by_verdict_then_search_rank() -> None:
    ids = ["NCT00000001", "NCT00000002", "NCT00000003"]
    cards = patient_trials(
        ids,
        dict.fromkeys(ids, "T"),
        {ids[0]: 2, ids[1]: 0},
        {ids[0]: result("excluded", "not_met"), ids[1]: result("eligible", "met")},
    )
    assert [c["nct_id"] for c in cards] == [ids[1], ids[2], ids[0]]
    assert [c["search_rank"] for c in cards] == [2, 3, 1]
    assert [c["expert"] for c in cards] == ["not relevant", "not judged", "eligible"]
