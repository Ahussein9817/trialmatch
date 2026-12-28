"""Score retrieval on the development topics: python -m evals.run"""

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from app.bm25 import BM25Index
from app.corpus import iter_trials
from evals.metrics import (
    judged_only,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unjudged_at_k,
)
from evals.trec_files import Qrels, load_qrels, load_topics

RAW = Path("data/raw")
DEPTH = 1000


def mean(values: Sequence[float | None]) -> float:
    """Average, skipping topics where the metric is undefined."""
    known = [value for value in values if value is not None]
    return sum(known) / len(known)


def score(rankings: Mapping[str, list[str]], qrels: Qrels) -> dict[str, float]:
    topics = sorted(rankings)
    pairs = [(rankings[t], qrels[t]) for t in topics]
    judged = [(judged_only(r, g), g) for r, g in pairs]
    return {
        "ndcg@10": mean([ndcg_at_k(r, g, 10) for r, g in pairs]),
        "precision@10": mean([precision_at_k(r, g, 10) for r, g in pairs]),
        "recall@10": mean([recall_at_k(r, g, 10) for r, g in pairs]),
        "recall@100": mean([recall_at_k(r, g, 100) for r, g in pairs]),
        "mrr": mean([reciprocal_rank(r, g) for r, g in pairs]),
        "unjudged@10": mean([float(unjudged_at_k(r, g, 10)) for r, g in pairs]),
        "ndcg@10_judged_only": mean([ndcg_at_k(r, g, 10) for r, g in judged]),
        "precision@10_judged_only": mean([precision_at_k(r, g, 10) for r, g in judged]),
        "recall@100_judged_only": mean([recall_at_k(r, g, 100) for r, g in judged]),
    }


def main() -> None:
    started = time.perf_counter()
    ids: list[str] = []
    texts: list[str] = []
    for path in sorted(RAW.glob("ClinicalTrials.2021-04-27.part*.zip")):
        for trial in iter_trials(path):
            ids.append(trial.nct_id)
            texts.append(trial.search_text())
        print(f"read {path.name}: {len(ids)} trials so far", flush=True)

    index = BM25Index(ids, texts)
    topics = load_topics(RAW / "topics2021.xml")
    qrels = load_qrels(RAW / "qrels2021.txt")
    rankings = {t: index.search(text, DEPTH) for t, text in topics.items() if t in qrels}

    judged_ids = {nct_id for grades in qrels.values() for nct_id in grades}
    report = {
        "run": "bm25",
        "topics_file": "topics2021.xml",
        "trials": len(ids),
        "topics": len(topics),
        "topics_scored": len(rankings),
        "judged_pairs": sum(len(grades) for grades in qrels.values()),
        "judged_trials_missing_from_corpus": len(judged_ids - set(ids)),
        "seconds": round(time.perf_counter() - started, 1),
        "metrics": {name: round(value, 4) for name, value in score(rankings, qrels).items()},
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/bm25_2021.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
