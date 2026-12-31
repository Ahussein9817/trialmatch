"""How close is Qdrant to exact search? python -m scripts.compare_vectordb

Uses the 2021 development patients only. Needs a running Qdrant loaded by app.vectordb and
the keyword rankings saved by python -m evals.run.
"""

import json
import time
from pathlib import Path
from statistics import median

from qdrant_client import QdrantClient, models

from app.corpus import iter_trials
from app.dense import DenseIndex, Embedder
from app.filters import can_join
from app.fusion import reciprocal_rank_fusion
from app.patient import patient_age_years, patient_sex
from app.vectordb import COLLECTION, meaning_search
from evals.run import DEPTH, EMBEDDINGS, RAW, score
from evals.trec_files import load_qrels, load_topics

# Qdrant examines at least as many candidates as it returns, so DEPTH is the lowest setting.
SETTINGS = (1000, 2000, 4000)


def main() -> None:
    topics = load_topics(RAW / "topics2021.xml")
    qrels = load_qrels(RAW / "qrels2021.txt")
    queries = {t: text for t, text in topics.items() if t in qrels}
    saved = json.loads(Path("data/rankings_2021.json").read_text())

    limits = {
        trial.nct_id: trial.model_copy(
            update={"summary": "", "criteria": "", "conditions": (), "interventions": ()}
        )
        for path in sorted(RAW.glob("ClinicalTrials.2021-04-27.part*.zip"))
        for trial in iter_trials(path)
    }

    def full_search(meaning: dict[str, list[str]]) -> dict[str, list[str]]:
        """The system's ranking: keyword and meaning search fused, then age and sex filter."""
        out = {}
        for t, note in queries.items():
            merged = reciprocal_rank_fusion([saved["bm25_no_exclusions"][t], meaning[t]])
            age, sex = patient_age_years(note), patient_sex(note)
            out[t] = [i for i in merged if can_join(limits[i], age, sex)][:DEPTH]
        return out

    dense = DenseIndex(EMBEDDINGS)
    embedder = Embedder()
    vectors = dict(zip(queries, embedder.queries(list(queries.values())), strict=True))
    client = QdrantClient(url="http://127.0.0.1:6333", timeout=300)

    def timed(search):
        ranking, seconds = {}, []
        for t, vector in vectors.items():
            started = time.perf_counter()
            ranking[t] = search(vector)
            seconds.append(time.perf_counter() - started)
        return ranking, round(median(seconds) * 1000, 1)

    def overlap(a: dict[str, list[str]], b: dict[str, list[str]], k: int) -> float:
        return round(sum(len(set(a[t][:k]) & set(b[t][:k])) / k for t in a) / len(a), 4)

    def quality(meaning: dict[str, list[str]]) -> dict[str, dict[str, float]]:
        runs = {"meaning_only": meaning, "full_system": full_search(meaning)}
        return {
            name: {m: round(v, 4) for m, v in score(run, qrels).items()}
            for name, run in runs.items()
        }

    exact, exact_ms = timed(lambda v: dense.search(v, DEPTH))
    report = {
        "topics": len(queries),
        "vectors": len(dense.ids),
        "exact_numpy": {"median_ms": exact_ms, "quality": quality(exact)},
        "qdrant": [],
    }
    for ef in SETTINGS:
        search = meaning_search(client, embedder, DEPTH, ef)
        # Quality goes through the LangChain retriever, the path the app would use.
        ranking = {t: search(note) for t, note in queries.items()}

        def raw(vector, ef=ef):
            found = client.query_points(
                COLLECTION,
                query=vector.tolist(),
                limit=DEPTH,
                with_payload=True,
                search_params=models.SearchParams(hnsw_ef=ef),
            )
            return [point.payload["nct_id"] for point in found.points]

        _, ms = timed(raw)
        report["qdrant"].append(
            {
                "hnsw_ef": ef,
                "median_ms": ms,
                "same_as_exact": {f"top_{k}": overlap(ranking, exact, k) for k in (10, 100, 1000)},
                "quality": quality(ranking),
            }
        )
        print(f"done ef={ef}", flush=True)

    Path("results/vectordb_2021.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
