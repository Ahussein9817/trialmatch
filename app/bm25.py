"""Keyword search: the BM25 baseline every later stage has to beat."""

from collections.abc import Sequence

import bm25s


class BM25Index:
    def __init__(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        if len(ids) != len(texts):
            raise ValueError("need exactly one text per id")
        self._ids = list(ids)
        self._bm25 = bm25s.BM25()
        self._bm25.index(self._tokenize(list(texts)), show_progress=False)

    @staticmethod
    def _tokenize(texts: list[str]) -> object:
        # Lowercases, splits into words and drops common English words like "the".
        return bm25s.tokenize(texts, stopwords="en", show_progress=False)

    def search(self, query: str, k: int) -> list[str]:
        """Trial ids for the k best matches, best first."""
        found, scores = self._bm25.retrieve(
            self._tokenize([query]), k=min(k, len(self._ids)), show_progress=False
        )
        # A score of 0 means no word matched, so it is not a result.
        return [self._ids[i] for i, score in zip(found[0], scores[0], strict=True) if score > 0]
