from app.fusion import reciprocal_rank_fusion


def test_trial_found_by_both_lists_wins() -> None:
    assert reciprocal_rank_fusion([["a", "b"], ["c", "b"]])[0] == "b"


def test_every_trial_is_kept_and_ties_are_stable() -> None:
    assert reciprocal_rank_fusion([["b"], ["a"]]) == ["a", "b"]
