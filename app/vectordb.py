"""Meaning search in Qdrant, called through LangChain's retriever interface.

Optional: the default is the exact NumPy search in app.dense. This loads the same saved
vectors into Qdrant, so nothing is embedded again. Qdrant's index is approximate;
scripts/compare_vectordb.py measures how close it comes to the exact search.
"""

import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.dense import DenseIndex, Embedder

COLLECTION = "trials"
# How many candidates the index examines per search. Higher is closer to exact and slower.
EF = 2000


class TrialEmbeddings(Embeddings):
    """The project's embedding model in the shape LangChain expects."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        rows: list[list[float]] = self.embedder.documents(texts).tolist()
        return rows

    def embed_query(self, text: str) -> list[float]:
        row: list[float] = self.embedder.queries([text])[0].tolist()
        return row


def load_vectors(client: QdrantClient, dense: DenseIndex, collection: str = COLLECTION) -> None:
    """Copy the saved vectors into a new collection and wait until it is indexed.

    A full collection is reused, so delete it after embedding the corpus again.
    """
    if client.collection_exists(collection):
        if client.count(collection, exact=True).count == len(dense.ids):
            return
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config=models.VectorParams(
            size=dense.vectors.shape[1], distance=models.Distance.COSINE
        ),
    )
    client.upload_collection(
        collection,
        vectors=dense.vectors,
        payload=[{"nct_id": i} for i in dense.ids],
        ids=list(range(len(dense.ids))),
        batch_size=512,
        wait=True,
    )
    while client.get_collection(collection).status != models.CollectionStatus.GREEN:
        time.sleep(2)


def connect(url: str) -> QdrantClient:
    return QdrantClient(url=url, timeout=300)


def meaning_search(
    client: QdrantClient,
    embedder: Embedder,
    k: int,
    ef: int = EF,
    collection: str = COLLECTION,
) -> Callable[[str], list[str]]:
    """A search function with the same shape as the NumPy one: note in, trial ids out."""
    store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=TrialEmbeddings(embedder),
        content_payload_key="nct_id",
    )
    retriever = store.as_retriever(
        search_kwargs={"k": k, "search_params": models.SearchParams(hnsw_ef=ef)}
    )
    return lambda note: [document.page_content for document in retriever.invoke(note)]


def main() -> None:
    """python -m app.vectordb http://127.0.0.1:6333"""
    import sys

    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:6333"
    started = time.perf_counter()
    client = connect(url)
    load_vectors(client, DenseIndex(Path("data/embeddings")))
    print(f"{client.count(COLLECTION, exact=True).count} vectors ready "
          f"in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
