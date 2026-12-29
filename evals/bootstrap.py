"""How much could the scores move by luck? python -m evals.bootstrap [2022]

With only 75 patients, a different set of patients would give different averages.
We imitate that: draw 75 patients at random with repeats, average, and do it many
times. The middle 95% of those averages is the confidence interval.
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from evals.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evals.trec_files import Qrels, load_qrels

RANKINGS = Path("data/rankings_2021.json")  # used by the development scripts
RESAMPLES = 10_000


def per_patient(rankings: dict[str, list[str]], qrels: Qrels) -> dict[str, list[float]]:
    """One value per patient for each metric, always in the same patient order."""
    names = ("ndcg@10", "precision@10", "recall@100", "mrr")
    values: dict[str, list[float]] = {name: [] for name in names}
    for topic in sorted(rankings):
        ranking, grades = rankings[topic], qrels[topic]
        ndcg, recall = ndcg_at_k(ranking, grades, 10), recall_at_k(ranking, grades, 100)
        if ndcg is None or recall is None:
            raise ValueError(f"patient {topic} has no eligible or excluded trials")
        values["ndcg@10"].append(ndcg)
        values["precision@10"].append(precision_at_k(ranking, grades, 10))
        values["recall@100"].append(recall)
        values["mrr"].append(reciprocal_rank(ranking, grades))
    return values


def interval(values: Sequence[float], seed: int = 0) -> tuple[float, float]:
    """95% interval for the average of these values."""
    data = np.asarray(values)
    picks = np.random.default_rng(seed).integers(0, len(data), size=(RESAMPLES, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def difference(new: Sequence[float], old: Sequence[float]) -> tuple[float, float, float]:
    """Average gain and its interval, comparing each patient with themselves."""
    gains = [a - b for a, b in zip(new, old, strict=True)]
    return (sum(gains) / len(gains), *interval(gains))


STEPS = [
    ("bm25_no_exclusions", "bm25"),
    ("dense", "bm25"),
    ("fusion_no_exclusions", "bm25_no_exclusions"),
    ("fusion_filtered", "fusion_no_exclusions"),
    ("fusion_filtered", "bm25"),
]


def main() -> None:
    year = sys.argv[1] if len(sys.argv) > 1 else "2021"
    qrels = load_qrels(Path(f"data/raw/qrels{year}.txt"))
    runs = {
        name: per_patient(rankings, qrels)
        for name, rankings in json.loads(Path(f"data/rankings_{year}.json").read_text()).items()
    }
    gains = {
        f"{new} - {old}": {
            m: [round(x, 4) for x in difference(runs[new][m], runs[old][m])] for m in runs[new]
        }
        for new, old in STEPS
    }
    report = {
        "resamples": RESAMPLES,
        "intervals": {
            name: {m: [round(x, 4) for x in interval(v)] for m, v in values.items()}
            for name, values in runs.items()
        },
        "gains": gains,
    }
    Path(f"results/bootstrap_{year}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("gain [95% interval]")
    for step, metrics in gains.items():
        print(step)
        for metric, (gain, low, high) in metrics.items():
            mark = "" if low > 0 or high < 0 else "  <- could be luck"
            print(f"  {metric:13s} {gain:+.3f} [{low:+.3f}, {high:+.3f}]{mark}")
    print("intervals, fusion_filtered:", [interval(v) for v in runs["fusion_filtered"].values()])


if __name__ == "__main__":
    main()
