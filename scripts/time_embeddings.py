"""Time the model on a random sample of trials: python -m scripts.time_embeddings"""

import random
import time
import zipfile
from pathlib import Path

from app.corpus import parse_trial
from app.dense import Embedder, embedding_text

SAMPLE = 1000
CORPUS = 375_580


def main() -> None:
    archives = [zipfile.ZipFile(p) for p in sorted(Path("data/raw").glob("*.zip"))]
    names = [(a, n) for a in archives for n in a.namelist() if n.endswith(".xml")]
    trials = [parse_trial(a.read(n)) for a, n in random.Random(0).sample(names, SAMPLE)]
    texts = [embedding_text(trial) for trial in trials]

    embedder = Embedder()
    limit = embedder.model.max_seq_length
    tokenizer = embedder.model.tokenizer
    lengths = sorted(len(tokenizer(text, verbose=False)["input_ids"]) for text in texts)
    # How often do the entry rules start after the cut-off, so the model never sees them?
    hidden = sum(
        len(tokenizer(text[: text.find(trial.criteria)], verbose=False)["input_ids"]) >= limit
        for trial, text in zip(trials, texts, strict=True)
        if trial.criteria
    )

    embedder.documents(texts[:64])  # warm-up, so the timing excludes one-off setup
    started = time.perf_counter()
    embedder.documents(texts)
    seconds = time.perf_counter() - started

    print(f"token limit {limit}; median trial {lengths[SAMPLE // 2]} tokens")
    print(f"trials cut off: {sum(n > limit for n in lengths) / SAMPLE:.0%}")
    print(f"trials whose rules are never seen: {hidden / SAMPLE:.0%}")
    print(f"{SAMPLE} trials took {seconds:.1f}s; all {CORPUS:,} would take about "
          f"{seconds * CORPUS / SAMPLE / 60:.0f} minutes")


if __name__ == "__main__":
    main()
