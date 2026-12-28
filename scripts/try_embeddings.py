"""Compare keyword and meaning search on made-up sentences: python -m scripts.try_embeddings"""

from app.bm25 import BM25Index
from app.dense import Embedder

QUERY = "Man who recently had a heart attack"
TEXTS = [
    "Rehabilitation after myocardial infarction",
    "Recovery program after knee surgery",
    "A study of heart rate in healthy runners",
    "Insulin dosing in type 2 diabetes",
]


def main() -> None:
    embedder = Embedder()
    vectors = embedder.documents(TEXTS)
    query = embedder.queries([QUERY])[0]
    # Rows have length 1, so a dot product is the cosine similarity.
    similarity = vectors @ query
    keyword_hits = BM25Index(TEXTS, TEXTS).search(QUERY, len(TEXTS))

    print(f"query: {QUERY}")
    print(f"each text became {vectors.shape[1]} numbers, on {embedder.model.device}")
    for score, text in sorted(zip(similarity, TEXTS, strict=True), reverse=True):
        keyword = "hit " if text in keyword_hits else "miss"
        print(f"  meaning {score:.3f}  keyword {keyword}  {text}")


if __name__ == "__main__":
    main()
