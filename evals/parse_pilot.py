"""Parse a few patient notes.

python -m evals.parse_pilot          shows the plan, spends nothing
python -m evals.parse_pilot --run    calls the model (costs money)
"""

import argparse
import json
from pathlib import Path

from app.llm import CHEAP, MAX_TOKENS, Model
from app.parse_patient import MAX_TURNS, parse_patient
from app.spend import Cache, Ledger, cost
from evals.eligibility_pilot import CAP
from evals.run import RAW
from evals.trec_files import load_topics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--patients", type=int, default=3)
    args = parser.parse_args()

    topics = load_topics(RAW / "topics2021.xml")
    patients = sorted(topics, key=int)[: args.patients]
    ledger = Ledger(Path("data/spend.jsonl"), CAP)
    # Worst case: every turn allowed, each replying at full length and resending the rest.
    worst = len(patients) * sum(
        cost(CHEAP, turn * MAX_TOKENS + 4_000, MAX_TOKENS) for turn in range(MAX_TURNS)
    )
    print(f"{len(patients)} notes with {CHEAP}; at most ${worst:.2f}; spent ${ledger.spent():.2f}")
    if not args.run:
        return

    model = Model(ledger, Cache(Path("cache/llm")))
    profiles = {p: parse_patient(model, topics[p]).model_dump() for p in patients}
    Path("data/patient_profiles_pilot.json").write_text(json.dumps(profiles, indent=2))
    for patient, profile in profiles.items():
        print(
            f"patient {patient}: {len(profile['facts'])} facts, "
            f"{profile['rejected']} refused, complete={profile['complete']}"
        )
    print(f"spent in total: ${ledger.spent():.4f}")


if __name__ == "__main__":
    main()
