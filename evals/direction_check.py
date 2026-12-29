"""Does each model read rule direction correctly? python -m evals.direction_check --cap 1.79

Run this (it costs a little) before trusting eligibility results after a prompt change.
"""

import argparse
import sys
from pathlib import Path

from app.eligibility import SYSTEM_PROMPT, TrialAnswers, plain, user_prompt
from app.llm import CHEAP, STRONG, Model
from app.retrieval import Corpus
from app.spend import Cache, Ledger
from evals.run import RAW
from evals.trec_files import load_topics

# Made-up rules, several deliberately under the "wrong" heading.
MADE_UP = """Inclusion Criteria:
- No known HIV infection
- Histologically confirmed melanoma
Exclusion Criteria:
- Must be able to swallow tablets
- Patients may not have had more than one prior surgery
- Pregnant women
- Concurrent corticosteroids allowed
- Prior chemotherapy allowed if completed at least 4 weeks ago
- Prior treatment with an immune checkpoint inhibitor"""
MADE_UP_EXPECTED = {
    "No known HIV infection": "requirement",
    "Histologically confirmed melanoma": "requirement",
    "Must be able to swallow tablets": "requirement",
    "Patients may not have had more than one prior surgery": "requirement",
    "Pregnant women": "disqualifier",
    "Concurrent corticosteroids allowed": "permission",
    "Prior chemotherapy allowed if completed at least 4 weeks ago": "requirement",
    "Prior treatment with an immune checkpoint inhibitor": "disqualifier",
}
# Rules 7 and 23 of the hand-check, inside their real trial.
REAL_TRIAL, REAL_PATIENT = "NCT01466686", "1"
REAL_EXPECTED = {
    "Must be able to receive an MRI": "requirement",
    "may not have previously been treated with >1 course": "requirement",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=float, required=True, help="stop at this total spend")
    args = parser.parse_args()
    model = Model(Ledger(Path("data/spend.jsonl"), args.cap), Cache(Path("cache/llm")))
    note = load_topics(RAW / "topics2021.xml")[REAL_PATIENT]
    cases = [
        ("made-up", "Patient is a 50-year-old man with melanoma.", MADE_UP, MADE_UP_EXPECTED),
        ("real", note, Corpus(RAW).get(REAL_TRIAL).criteria, REAL_EXPECTED),
    ]
    wrong = 0
    for name in (CHEAP, STRONG):
        for label, patient_note, criteria, expected in cases:
            prompt = user_prompt(patient_note, criteria)
            rules = model.ask(name, SYSTEM_PROMPT, prompt, TrialAnswers).rules
            for part, direction in expected.items():
                got = [r.direction for r in rules if plain(part) in plain(r.quote)]
                ok = got == [direction]
                wrong += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {name} {label}: {part!r} -> {got}")
    print(f"{wrong} wrong; spent in total ${model.ledger.spent():.4f}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
