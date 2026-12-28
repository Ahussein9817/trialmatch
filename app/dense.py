"""Meaning-based search: turn text into numbers and compare the numbers."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from app.criteria import split_criteria
from app.schema import Trial

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Fixed version, so a later model update cannot silently change our scores.
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
# The model's authors advise this prefix on searches, but not on the documents.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def embedding_text(trial: Trial) -> str:
    """What the model reads. It stops after 512 tokens, so the order matters.

    Exclusion rules are left out: an embedding barely registers "not", so a trial
    excluding smokers would look like a match for a smoker.
    """
    inclusion, _ = split_criteria(trial.criteria)
    parts = [trial.title, ", ".join(trial.conditions), inclusion, trial.summary]
    return "\n".join(part for part in parts if part)


class Embedder:
    def __init__(self) -> None:
        self.model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)

    def documents(self, texts: Sequence[str]) -> Any:
        """One row of numbers per text, each row scaled to length 1."""
        return self.model.encode(
            list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )

    def queries(self, texts: Sequence[str]) -> Any:
        return self.documents([QUERY_PREFIX + text for text in texts])


class DenseIndex:
    """All saved trial vectors in one table, searched by comparing against every row."""

    def __init__(self, folder: Path) -> None:
        pieces = [np.load(path) for path in sorted(folder.glob("piece-*.npz"))]
        self.ids: list[str] = [str(i) for piece in pieces for i in piece["ids"]]
        self.vectors = np.concatenate([piece["vectors"] for piece in pieces])

    def search(self, query_vector: Any, k: int) -> list[str]:
        """Trial ids of the k closest rows, closest first."""
        similarity = self.vectors @ query_vector
        best = np.argsort(-similarity, kind="stable")[:k]
        return [self.ids[i] for i in best]
