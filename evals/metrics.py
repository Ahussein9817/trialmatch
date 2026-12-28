"""Ranking metrics for one patient topic.

`ranking` is our list of trial ids, best first. `grades` is the judged trials for
that topic. A trial missing from `grades` is unjudged: nobody looked at it.
"""

import math
from collections.abc import Mapping, Sequence

ELIGIBLE = 2


def judged_only(ranking: Sequence[str], grades: Mapping[str, int]) -> list[str]:
    """Drop unjudged trials before scoring."""
    return [nct_id for nct_id in ranking if nct_id in grades]


def unjudged_at_k(ranking: Sequence[str], grades: Mapping[str, int], k: int) -> int:
    """How many of the top k have no judgment. Report this beside every score."""
    return sum(nct_id not in grades for nct_id in ranking[:k])


def recall_at_k(ranking: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """Share of all eligible trials that appear in the top k. None if there are none."""
    eligible = {nct_id for nct_id, grade in grades.items() if grade == ELIGIBLE}
    if not eligible:
        return None
    return len(eligible & set(ranking[:k])) / len(eligible)


def precision_at_k(ranking: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    """Share of the top k slots that hold an eligible trial. Unfilled slots count as misses."""
    return sum(grades.get(nct_id) == ELIGIBLE for nct_id in ranking[:k]) / k


def reciprocal_rank(ranking: Sequence[str], grades: Mapping[str, int]) -> float:
    """1 / position of the first eligible trial; 0 if none is found. MRR is its average."""
    for position, nct_id in enumerate(ranking, start=1):
        if grades.get(nct_id) == ELIGIBLE:
            return 1 / position
    return 0.0


def _dcg(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))


def ndcg_at_k(ranking: Sequence[str], grades: Mapping[str, int], k: int) -> float | None:
    """How close our top k is to the best possible top k (1.0 is perfect).

    The gain is the grade itself (linear): eligible 2, excluded 1, otherwise 0.
    """
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking lists a trial twice")
    ideal = _dcg(sorted(grades.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return _dcg([grades.get(nct_id, 0) for nct_id in ranking[:k]]) / ideal
