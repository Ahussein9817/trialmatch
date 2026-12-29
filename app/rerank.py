"""Reorder a short list by reading the patient note and each trial together."""

from collections.abc import Sequence

from sentence_transformers import CrossEncoder

# short name -> (model, fixed version)
MODELS = {
    "minilm": ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "bge": ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),
}


class Reranker:
    def __init__(self, choice: str) -> None:
        self.name, revision = MODELS[choice]
        self.model = CrossEncoder(self.name, revision=revision, max_length=512)

    def order(self, note: str, ids: Sequence[str], texts: Sequence[str]) -> list[str]:
        """The same trial ids, best fit first."""
        scores = self.model.predict(
            [(note, text) for text in texts], batch_size=32, show_progress_bar=False
        )
        ranked = sorted(zip(ids, scores, strict=True), key=lambda pair: -float(pair[1]))
        return [trial_id for trial_id, _ in ranked]
