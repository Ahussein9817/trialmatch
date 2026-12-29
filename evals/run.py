"""Score retrieval: python -m evals.run (2021, development) or --year 2022 (final test)"""

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from app.bm25 import BM25Index
from app.corpus import iter_trials
from app.dense import DenseIndex, Embedder
from app.filters import can_join
from app.fusion import reciprocal_rank_fusion
from app.patient import patient_age_years, patient_sex
from app.retrieval import without_exclusions
from app.schema import Trial
from evals.metrics import (
    judged_only,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unjudged_at_k,
)
from evals.track import log_report
from evals.trec_files import Qrels, load_qrels, load_topics

RAW = Path("data/raw")
DEPTH = 1000
EMBEDDINGS = Path("data/embeddings")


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


def compare(
    new: Mapping[str, list[str]], old: Mapping[str, list[str]], qrels: Qrels
) -> dict[str, int]:
    """For how many patients did recall@100 go up, down or stay the same?"""
    counts = {"better": 0, "worse": 0, "same": 0}
    for topic in new:
        after = recall_at_k(new[topic], qrels[topic], 100)
        before = recall_at_k(old[topic], qrels[topic], 100)
        if after is None or before is None:
            continue
        counts["better" if after > before else "worse" if after < before else "same"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", choices=("2021", "2022"), default="2021")
    year = parser.parse_args().year
    started = time.perf_counter()
    ids: list[str] = []
    texts: list[str] = []
    control_texts: list[str] = []
    limits: dict[str, Trial] = {}
    for path in sorted(RAW.glob("ClinicalTrials.2021-04-27.part*.zip")):
        for trial in iter_trials(path):
            ids.append(trial.nct_id)
            texts.append(trial.search_text())
            control_texts.append(without_exclusions(trial))
            # Keep only what the filter needs, to save memory.
            limits[trial.nct_id] = trial.model_copy(
                update={"summary": "", "criteria": "", "conditions": (), "interventions": ()}
            )
        print(f"read {path.name}: {len(ids)} trials so far", flush=True)

    topics = load_topics(RAW / f"topics{year}.xml")
    qrels = load_qrels(RAW / f"qrels{year}.txt")
    queries = {t: text for t, text in topics.items() if t in qrels}

    runs: dict[str, dict[str, list[str]]] = {}
    for name, documents in (("bm25", texts), ("bm25_no_exclusions", control_texts)):
        index = BM25Index(ids, documents)
        runs[name] = {t: index.search(text, DEPTH) for t, text in queries.items()}
        del index
        print(f"searched {name}", flush=True)

    dense = DenseIndex(EMBEDDINGS)
    if sorted(dense.ids) != sorted(ids):
        raise SystemExit("saved embeddings do not cover the corpus; run scripts.embed_corpus")
    vectors = Embedder().queries(list(queries.values()))
    runs["dense"] = {t: dense.search(v, DEPTH) for t, v in zip(queries, vectors, strict=True)}
    runs["fusion"] = {
        t: reciprocal_rank_fusion([runs["bm25"][t], runs["dense"][t]])[:DEPTH] for t in queries
    }

    runs["fusion_no_exclusions"] = {
        t: reciprocal_rank_fusion([runs["bm25_no_exclusions"][t], runs["dense"][t]])[:DEPTH]
        for t in queries
    }

    allowed: dict[str, set[str]] = {}
    for t, text in queries.items():
        age, sex = patient_age_years(text), patient_sex(text)
        allowed[t] = {nct_id for nct_id, trial in limits.items() if can_join(trial, age, sex)}
    runs["fusion_filtered"] = {
        t: [
            nct_id
            for nct_id in reciprocal_rank_fusion(
                [runs["bm25_no_exclusions"][t], runs["dense"][t]]
            )
            if nct_id in allowed[t]
        ][:DEPTH]
        for t in queries
    }
    # Safety check on the filter: which judged trials would it throw away, by grade?
    removed = {
        str(grade): sum(
            nct_id not in allowed[t]
            for t in queries
            for nct_id, given in qrels[t].items()
            if given == grade
        )
        / sum(given == grade for t in queries for given in qrels[t].values())
        for grade in (2, 1, 0)
    }

    judged_ids = {nct_id for grades in qrels.values() for nct_id in grades}
    report = {
        "topics_file": f"topics{year}.xml",
        "trials": len(ids),
        "topics": len(topics),
        "topics_scored": len(queries),
        "judged_pairs": sum(len(grades) for grades in qrels.values()),
        "judged_trials_missing_from_corpus": len(judged_ids - set(ids)),
        "embeddings": json.loads((EMBEDDINGS / "meta.json").read_text()),
        "seconds": round(time.perf_counter() - started, 1),
        "metrics": {
            name: {metric: round(value, 4) for metric, value in score(ranking, qrels).items()}
            for name, ranking in runs.items()
        },
        "patients_vs_bm25_recall@100": {
            name: compare(runs[name], runs["bm25"], qrels)
            for name in ("dense", "fusion", "fusion_no_exclusions", "fusion_filtered")
        },
        "filtered_vs_unfiltered_recall@100": compare(
            runs["fusion_filtered"], runs["fusion_no_exclusions"], qrels
        ),
        "share_of_judged_trials_removed_by_filter": {
            grade: round(value, 4) for grade, value in removed.items()
        },
    }
    # Saved so later steps can reuse them without searching again.
    Path(f"data/rankings_{year}.json").write_text(json.dumps(runs))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/retrieval_{year}.json").write_text(json.dumps(report, indent=2) + "\n")
    log_report(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
