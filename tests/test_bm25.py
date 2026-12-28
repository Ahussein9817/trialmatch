from app.bm25 import BM25Index
from evals.run import score

IDS = ["a", "b", "c"]
TEXTS = ["asthma inhaler study in adults", "knee surgery recovery", "diabetes insulin trial"]


def test_search_ranks_matching_trial_first() -> None:
    assert BM25Index(IDS, TEXTS).search("adult with asthma using an inhaler", 3)[0] == "a"


def test_search_returns_nothing_when_no_word_matches() -> None:
    assert BM25Index(IDS, TEXTS).search("zebra", 3) == []


def test_score_on_a_perfect_ranking() -> None:
    metrics = score({"1": ["a", "c"]}, {"1": {"a": 2, "c": 0}})
    assert metrics["ndcg@10"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["unjudged@10"] == 0.0
