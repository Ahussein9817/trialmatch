"""Turn the saved 2022 eligibility results into the data file the demo page reads.

python -m demo.build

Makes no model calls and costs nothing. Needs the TREC files and data/ from the evaluation.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.corpus import iter_trials
from app.eligibility import CheckedRule, effect
from app.graph import ORDER, explain
from evals.run import RAW
from evals.trec_files import load_qrels, load_topics

RESULTS = Path("data/eligibility_2022_routed.json")
RANKINGS = Path("data/rankings_2022.json")
OUTPUT = Path("demo/data.json")
TOP = 10


def trial_entry(
    nct_id: str, title: str, expert: str, result: Mapping[str, Any] | None
) -> dict[str, Any]:
    """One trial card. A check that did not finish is uncertain, never eligible."""
    card: dict[str, Any] = {"nct_id": nct_id, "title": title, "expert": expert}
    if result is None:
        return card | {"verdict": "uncertain", "summary": "could not be checked", "rules": []}
    rules = [CheckedRule.model_validate(rule) for rule in result["rules"]]
    return card | {
        "verdict": result["verdict"],
        "summary": explain(result["verdict"], rules)["summary"],
        "rules": [
            {"quote": r.quote, "reason": r.reason, "section": r.section, "effect": effect(r)}
            for r in rules
        ],
    }


def patient_trials(
    ranked: Sequence[str],
    titles: Mapping[str, str],
    grades: Mapping[str, int],
    results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The top trials in the order the service returns them: by verdict, then search rank."""
    names = {2: "eligible", 1: "excluded", 0: "not relevant"}
    cards = []
    for rank, nct_id in enumerate(ranked[:TOP], start=1):
        expert = names[grades[nct_id]] if nct_id in grades else "not judged"
        card = trial_entry(nct_id, titles[nct_id], expert, results.get(nct_id))
        cards.append(card | {"search_rank": rank})
    return sorted(cards, key=lambda card: ORDER[card["verdict"]])


def main() -> None:
    saved = json.loads(RESULTS.read_text())
    by_patient: dict[str, dict[str, Any]] = {}
    for result in saved:
        by_patient.setdefault(result["patient"], {})[result["trial"]] = result

    rankings = json.loads(RANKINGS.read_text())["fusion_filtered"]
    topics = load_topics(RAW / "topics2022.xml")
    qrels = load_qrels(RAW / "qrels2022.txt")
    patients = sorted(by_patient, key=int)
    wanted = {nct_id for p in patients for nct_id in rankings[p][:TOP]}
    titles = {
        trial.nct_id: trial.title
        for path in sorted(RAW.glob("ClinicalTrials.2021-04-27.part*.zip"))
        for trial in iter_trials(path)
        if trial.nct_id in wanted
    }

    data = {
        "patients": [
            {
                "id": p,
                "note": " ".join(topics[p].split()),
                "trials": patient_trials(rankings[p], titles, qrels[p], by_patient[p]),
            }
            for p in patients
        ]
    }
    OUTPUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"{len(patients)} patients, {sum(len(p['trials']) for p in data['patients'])} trials")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
