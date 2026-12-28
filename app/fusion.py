"""Merge several ranked lists into one."""

from collections.abc import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Each list gives a trial 1 / (k + position) points; the totals are sorted.

    Only positions are used, so lists with very different score scales can be mixed.
    k = 60 is the usual default; it stops one first place from dominating.
    """
    points: dict[str, float] = {}
    for ranking in rankings:
        for position, trial_id in enumerate(ranking, start=1):
            points[trial_id] = points.get(trial_id, 0.0) + 1 / (k + position)
    # Ties are broken by id, so the result is the same on every run.
    return sorted(points, key=lambda trial_id: (-points[trial_id], trial_id))
