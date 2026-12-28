import math
from pathlib import Path

import pytest

from evals.metrics import (
    judged_only,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unjudged_at_k,
)
from evals.trec_files import load_qrels, load_topics

# a and d are eligible, b is excluded, c is not relevant, x is unjudged.
GRADES = {"a": 2, "b": 1, "c": 0, "d": 2}
RANKING = ["b", "x", "a", "c"]


def test_recall_counts_only_eligible() -> None:
    assert recall_at_k(RANKING, GRADES, 3) == 0.5
    assert recall_at_k(RANKING, GRADES, 1) == 0.0
    assert recall_at_k(RANKING, {"c": 0}, 3) is None


def test_precision_counts_only_eligible() -> None:
    assert precision_at_k(RANKING, GRADES, 3) == pytest.approx(1 / 3)
    assert precision_at_k(["a"], GRADES, 10) == 0.1


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RANKING, GRADES) == pytest.approx(1 / 3)
    assert reciprocal_rank(["c"], GRADES) == 0.0


def test_ndcg_matches_hand_calculation() -> None:
    ours = 1 / math.log2(2) + 2 / math.log2(4)  # b at position 1, a at position 3
    best = 2 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)  # a, d, b
    assert ndcg_at_k(RANKING, GRADES, 3) == pytest.approx(ours / best)
    assert ndcg_at_k(["a", "d", "b"], GRADES, 3) == pytest.approx(1.0)


def test_ndcg_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        ndcg_at_k(["a", "a"], GRADES, 2)


def test_unjudged_handling() -> None:
    assert unjudged_at_k(RANKING, GRADES, 3) == 1
    assert judged_only(RANKING, GRADES) == ["b", "a", "c"]


def test_load_topics_and_qrels(tmp_path: Path) -> None:
    topics = tmp_path / "topics.xml"
    topics.write_text('<topics><topic number="1">\n A made-up\n patient. </topic></topics>')
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("1 0 NCT00000001 2\n1 0 NCT00000002 0\n")
    assert load_topics(topics) == {"1": "A made-up patient."}
    assert load_qrels(qrels) == {"1": {"NCT00000001": 2, "NCT00000002": 0}}
