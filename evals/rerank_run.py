"""Rerank the top 100 of the best search and score it: python -m evals.rerank_run bge

Run evals.run first, which saves the rankings this starts from.
"""

import json
import sys
import time
import zipfile
from pathlib import Path

from app.corpus import parse_trial
from app.dense import embedding_text
from app.fusion import reciprocal_rank_fusion
from app.rerank import MODELS, Reranker
from evals.bootstrap import RANKINGS, difference, per_patient
from evals.run import RAW, score
from evals.track import log_report
from evals.trec_files import load_qrels, load_topics

BASE = "fusion_filtered"
TOP = 100


def load_texts(wanted: set[str]) -> dict[str, str]:
    """The model's text for just the trials that need reranking."""
    texts: dict[str, str] = {}
    for path in sorted(RAW.glob("ClinicalTrials.2021-04-27.part*.zip")):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                trial_id = Path(name).stem
                if trial_id in wanted:
                    texts[trial_id] = embedding_text(parse_trial(archive.read(name)))
    return texts


def main() -> None:
    choice = sys.argv[1] if len(sys.argv) > 1 else "minilm"
    if choice not in MODELS:
        raise SystemExit(f"choose one of: {', '.join(MODELS)}")
    rankings = json.loads(RANKINGS.read_text())
    before: dict[str, list[str]] = rankings[BASE]
    topics = load_topics(RAW / "topics2021.xml")
    qrels = load_qrels(RAW / "qrels2021.txt")
    texts = load_texts({trial_id for ids in before.values() for trial_id in ids[:TOP]})

    reranker = Reranker(choice)
    after: dict[str, list[str]] = {}
    started = time.perf_counter()
    for topic, ids in before.items():
        head = ids[:TOP]
        after[topic] = reranker.order(topics[topic], head, [texts[i] for i in head]) + ids[TOP:]
    seconds = (time.perf_counter() - started) / len(before)
    # Keep both opinions: merge the search order with the reranker's order.
    blended = {
        t: reciprocal_rank_fusion([ids[:TOP], after[t][:TOP]]) + ids[TOP:]
        for t, ids in before.items()
    }

    old, new = per_patient(before, qrels), per_patient(after, qrels)
    mixed = per_patient(blended, qrels)
    report = {
        "topics_file": "topics2021.xml",
        "trials": 375_580,
        "embeddings": json.loads(Path("data/embeddings/meta.json").read_text()),
        "reranker": reranker.name,
        "reranked_per_patient": TOP,
        "seconds_per_patient": round(seconds, 2),
        "metrics": {
            f"reranked_{choice}": {k: round(v, 4) for k, v in score(after, qrels).items()},
            f"blended_{choice}": {k: round(v, 4) for k, v in score(blended, qrels).items()},
        },
        f"gain_over_{BASE}": {
            name: {m: [round(x, 4) for x in difference(values[m], old[m])] for m in values}
            for name, values in (("reranked", new), ("blended", mixed))
        },
    }
    added = {f"reranked_{choice}": after, f"blended_{choice}": blended}
    RANKINGS.write_text(json.dumps(rankings | added))
    Path(f"results/rerank_{choice}_2021.json").write_text(json.dumps(report, indent=2) + "\n")
    log_report(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
