"""Check the top 10 trials for a few patients.

python -m evals.eligibility_pilot          shows the plan, spends nothing
python -m evals.eligibility_pilot --run    calls the model (costs money)
Add --strong to use the stronger, dearer model.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from app.corpus import iter_trials
from app.eligibility import SYSTEM_PROMPT, TrialAnswers, check_quotes, overall, user_prompt
from app.llm import CHEAP, MAX_TOKENS, STRONG, BadReply, Model
from app.spend import Cache, Ledger, cost
from evals.bootstrap import RANKINGS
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
    parser.add_argument("--strong", action="store_true")
    args = parser.parse_args()
    name = STRONG if args.strong else CHEAP

    rankings = json.loads(RANKINGS.read_text())[BASE]
    topics = load_topics(RAW / "topics2021.xml")
    qrels = load_qrels(RAW / "qrels2021.txt")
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
    ledger = Ledger(Path("data/spend.jsonl"), CAP)
    worst = sum(cost(name, len(SYSTEM_PROMPT + text) // 2, MAX_TOKENS) for text in prompts)
    print(f"{len(jobs)} checks with {name}; at most ${worst:.2f}; spent ${ledger.spent():.2f}")
    if not args.run:
        return

    model = Model(ledger, Cache(Path("cache/llm")))
    results = []
    for (patient, trial), prompt in zip(jobs, prompts, strict=True):
        try:
            answers = model.ask(name, SYSTEM_PROMPT, prompt, TrialAnswers).rules
        except (BadReply, ValueError) as error:
            print(f"patient {patient} {trial}: skipped ({error})")
            continue
        rules = check_quotes(answers, criteria[trial])
        results.append(
            {
                "patient": patient,
                "trial": trial,
                "verdict": overall(rules, criteria[trial]),
                "expert": GRADES[qrels[patient].get(trial)],
                "bad_quotes": sum(rule.section is None for rule in rules),
                "rules": [rule.model_dump() for rule in rules],
            }
        )
    Path(f"data/eligibility_pilot_{name}.json").write_text(json.dumps(results, indent=2))
    pairs = Counter((r["verdict"], r["expert"]) for r in results)
    print("(our verdict, expert grade):", dict(pairs))
    total = sum(len(r["rules"]) for r in results)
    print(f"quotes not found: {sum(r['bad_quotes'] for r in results)} of {total}")
    print(f"spent in total: ${ledger.spent():.4f}")


if __name__ == "__main__":
    main()
