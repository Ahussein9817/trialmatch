from typing import Any

import numpy as np
import pytest

pytest.importorskip("langchain_qdrant")

from qdrant_client import QdrantClient  # noqa: E402

from app.vectordb import load_vectors, meaning_search  # noqa: E402

IDS = ["NCT1", "NCT2", "NCT3"]
VECTORS = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)


class SavedVectors:
    ids = IDS
    vectors = VECTORS


class FixedEmbedder:
    """Stands in for the real model: every text points the same way."""

    def documents(self, texts: list[str]) -> Any:
        return np.array([[0.0, 1.0]] * len(texts), dtype=np.float32)

    queries = documents


def test_returns_closest_trials_first() -> None:
    client = QdrantClient(":memory:")
    load_vectors(client, SavedVectors())  # type: ignore[arg-type]
    search = meaning_search(client, FixedEmbedder(), k=2)  # type: ignore[arg-type]
    assert search("any note") == ["NCT2", "NCT3"]


def test_loading_twice_does_not_duplicate() -> None:
    client = QdrantClient(":memory:")
    load_vectors(client, SavedVectors())  # type: ignore[arg-type]
    load_vectors(client, SavedVectors())  # type: ignore[arg-type]
    assert client.count("trials").count == len(IDS)
