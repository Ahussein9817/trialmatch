"""Embed every trial once, saving in pieces: python -m scripts.embed_corpus

Rerunning skips the pieces that are already saved.
"""

import json
import time
from itertools import batched
from pathlib import Path

import numpy as np

from app.corpus import iter_trials
from app.dense import MODEL_NAME, MODEL_REVISION, Embedder, embedding_text
from app.schema import Trial

OUT = Path("data/embeddings")
PIECE = 10_000


def corpus() -> list[Path]:
    return sorted(Path("data/raw").glob("ClinicalTrials.2021-04-27.part*.zip"))


def save(path: Path, embedder: Embedder, trials: tuple[Trial, ...]) -> None:
    vectors = embedder.documents([embedding_text(trial) for trial in trials])
    # Write under a temporary name first, so a half-written piece is never reused.
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, ids=np.array([t.nct_id for t in trials]), vectors=vectors)
    temporary.rename(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "text": "title,conditions,inclusion,summary",
    }
    meta_path = OUT / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit("saved pieces used other settings; delete data/embeddings first")
    meta_path.write_text(json.dumps(meta) + "\n")

    embedder = Embedder()
    started = time.perf_counter()
    trials = (trial for path in corpus() for trial in iter_trials(path))
    total = 0
    for number, piece in enumerate(batched(trials, PIECE)):
        path = OUT / f"piece-{number:03d}.npz"
        if not path.exists():
            save(path, embedder, piece)
        total += len(piece)
        print(f"{total} trials, {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    print("done")


if __name__ == "__main__":
    main()
