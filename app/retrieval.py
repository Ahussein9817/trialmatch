"""The best search from the evaluation, packaged to answer one note at a time."""

import os
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

from app.bm25 import BM25Index
from app.corpus import parse_trial
from app.criteria import split_criteria
from app.dense import DenseIndex, Embedder
from app.filters import can_join
from app.fusion import reciprocal_rank_fusion
from app.patient import patient_age_years, patient_sex
from app.schema import Trial

DEPTH = 1000


def without_exclusions(trial: Trial) -> str:
    inclusion, _ = split_criteria(trial.criteria)
    return trial.model_copy(update={"criteria": inclusion}).search_text()


class Retriever:
    """Keyword and meaning search, merged, then filtered by age and sex."""

    def __init__(
        self, trials: Iterable[Trial], meaning_search: Callable[[str], list[str]]
    ) -> None:
        ids: list[str] = []
        texts: list[str] = []
        self.limits: dict[str, Trial] = {}
        for trial in trials:
            ids.append(trial.nct_id)
            texts.append(without_exclusions(trial))
            # Keep only what the filter needs, to save memory.
            self.limits[trial.nct_id] = trial.model_copy(
                update={"summary": "", "criteria": "", "conditions": (), "interventions": ()}
            )
        self.words = BM25Index(ids, texts)
        self.meaning_search = meaning_search

    def search(self, note: str, k: int) -> list[str]:
        merged = reciprocal_rank_fusion(
            [self.words.search(note, DEPTH), self.meaning_search(note)]
        )
        age, sex = patient_age_years(note), patient_sex(note)
        return [i for i in merged if can_join(self.limits[i], age, sex)][:k]


class Corpus:
    """Reads any one trial from the zip files when asked."""

    def __init__(self, folder: Path) -> None:
        self.where: dict[str, tuple[zipfile.ZipFile, str]] = {}
        for path in sorted(folder.glob("ClinicalTrials.2021-04-27.part*.zip")):
            archive = zipfile.ZipFile(path)
            for name in archive.namelist():
                if name.endswith(".xml"):
                    self.where[Path(name).stem] = (archive, name)
        if not self.where:
            raise FileNotFoundError(f"no trial archives in {folder}")

    def get(self, nct_id: str) -> Trial:
        archive, name = self.where[nct_id]
        return parse_trial(archive.read(name))


def load(raw: Path, embeddings: Path) -> tuple[Retriever, Corpus]:
    """Takes a few minutes: the keyword index is built from every trial."""
    corpus = Corpus(raw)
    dense, embedder = DenseIndex(embeddings), Embedder()
    if sorted(dense.ids) != sorted(corpus.where):
        raise ValueError("saved embeddings do not cover the corpus; run scripts.embed_corpus")

    def exact_search(note: str) -> list[str]:
        return dense.search(embedder.queries([note])[0], DEPTH)

    meaning_search: Callable[[str], list[str]] = exact_search
    if url := os.environ.get("QDRANT_URL"):
        # Imported here so the default setup does not need the vectordb extra.
        from app import vectordb

        client = vectordb.connect(url)
        vectordb.load_vectors(client, dense)
        meaning_search = vectordb.meaning_search(client, embedder, DEPTH)

    return Retriever((corpus.get(i) for i in corpus.where), meaning_search), corpus
