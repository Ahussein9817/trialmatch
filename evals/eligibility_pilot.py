"""Check the top 10 trials for a few patients.

python -m evals.eligibility_pilot          shows the plan, spends nothing
python -m evals.eligibility_pilot --run    calls the model (costs money)
--year 2022 is the final test; --patients 20 takes the first 20 by number.
Add --strong to use the stronger, dearer model, or --route to use both.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from app.corpus import iter_trials
from app.eligibility import SYSTEM_PROMPT, user_prompt
from app.llm import CHEAP, MAX_TOKENS, STRONG, BadReply, Model
from app.routing import check_with, review_queue, route
from app.spend import Cache, Ledger, cost
from evals.run import RAW
from evals.trec_files import load_qrels, load_topics

BASE = "fusion_filtered"
TOP = 10
CAP = 20.00
GRADES = {2: "eligible", 1: "excluded", 0: "not relevant", None: "not judged"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--patients", type=int, default=3)
    parser.add_argument("--cap", type=float, default=CAP, help="stop at this total spend")
    parser.add_argument("--year", choices=("2021", "2022"), default="2021")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--strong", action="store_true")
    which.add_argument("--route", action="store_true")
    args = parser.parse_args()
    name = STRONG if args.strong else CHEAP
    label = "routed" if args.route else name
    # Routing may call both models on every trial, so its worst case counts both.
    used = [CHEAP, STRONG] if args.route else [name]

    rankings = json.loads(Path(f"data/rankings_{args.year}.json").read_text())[BASE]
    topics = load_topics(RAW / f"topics{args.year}.xml")
    qrels = load_qrels(RAW / f"qrels{args.year}.txt")
    patients = sorted(rankings, key=int)[: args.patients]
    wanted = {trial for p in patients for trial in rankings[p][:TOP]}
    criteria = {
        trial.nct_id: trial.criteria
        for path in sorted(RAW.glob("ClinicalTrials.2021-04-27.part*.zip"))
        for trial in iter_trials(path)
        if trial.nct_id in wanted
    }

    jobs = [(p, trial) for p in patients for trial in rankings[p][:TOP]]
    prompts = [user_prompt(topics[p], criteria[trial]) for p, trial in jobs]
    ledger = Ledger(Path("data/spend.jsonl"), min(args.cap, CAP))
    worst = sum(
        cost(m, len(SYSTEM_PROMPT + text) // 2, MAX_TOKENS) for text in prompts for m in used
    )
    print(f"{len(jobs)} checks with {label}; at most ${worst:.2f}; spent ${ledger.spent():.2f}")
    if not args.run:
        return

    model = Model(ledger, Cache(Path("cache/llm")))
    results = []
    for patient, trial in jobs:
        note, text = topics[patient], criteria[trial]
        try:
            check = route(model, note, text) if args.route else check_with(model, name, note, text)
        except (BadReply, ValueError) as error:
            print(f"patient {patient} {trial}: skipped ({error})")
            continue
        results.append(
            {
                "patient": patient,
                "trial": trial,
                "verdict": check.verdict,
                "model": check.model,
                "expert": GRADES[qrels[patient].get(trial)],
                "bad_quotes": sum(rule.section is None for rule in check.rules),
                "rules": [rule.model_dump() for rule in check.rules],
                "needs_review": review_queue(check.rules),
            }
        )
    prefix = "eligibility_pilot" if args.year == "2021" else f"eligibility_{args.year}"
    Path(f"data/{prefix}_{label}.json").write_text(json.dumps(results, indent=2))
    pairs = Counter((r["verdict"], r["expert"]) for r in results)
    print("(our verdict, expert grade):", dict(pairs))
    print("verdict came from:", dict(Counter(r["model"] for r in results)))
    print("rules for human review:", sum(len(r["needs_review"]) for r in results))
    total = sum(len(r["rules"]) for r in results)
    print(f"quotes not found: {sum(r['bad_quotes'] for r in results)} of {total}")
    print(f"spent in total: ${ledger.spent():.4f}")


if __name__ == "__main__":
    main()
