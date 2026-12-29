"""You judge rules yourself, without seeing what the model said.

python -m evals.handcheck make    writes data/handcheck/sheet.md and key.json
python -m evals.handcheck score   compares your answers with the model's
python -m evals.handcheck compare before and after a change, with your answers fixed
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from app.eligibility import rule_key
from app.retrieval import Corpus
from evals.run import RAW
from evals.trec_files import load_topics

PILOT = Path("data/eligibility_pilot_routed.json")
SHEET = Path("data/handcheck/sheet.md")
KEY = Path("data/handcheck/key.json")
# Unequal on purpose: the rules that exclude someone matter most.
WANTED = {"deciding": 12, "passing": 9, "unknown": 9}
ANSWERS = ("met", "not_met", "unknown")
BASELINE = Path("data/handcheck/baseline")  # untouched copies from before the change
REPORT = Path("results/handcheck_2021.json")


def group(direction: str, answer: str) -> str:
    if answer == "unknown":
        return "unknown"
    fails = (direction, answer) in (("disqualifier", "met"), ("requirement", "not_met"))
    return "deciding" if fails else "passing"


def pick(results: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """A fixed random sample from each group, shuffled together."""
    pools: dict[str, list[dict[str, Any]]] = {name: [] for name in WANTED}
    for result in results:
        for rule in result["rules"]:
            if rule["section"] is not None:
                item = rule | {"patient": result["patient"], "trial": result["trial"]}
                pools[group(rule["direction"], rule["answer"])].append(item)
    chance = random.Random(seed)
    chosen = [item for name, n in WANTED.items() for item in chance.sample(pools[name], n)]
    chance.shuffle(chosen)
    return chosen


def read_answers(sheet: str) -> dict[int, str]:
    """The word after 'Your answer:' for each numbered rule; blanks are left out."""
    found: dict[int, str] = {}
    for block in re.split(r"^## Rule ", sheet, flags=re.MULTILINE)[1:]:
        number = int(block.split()[0])
        match = re.search(r"^Your answer:[ \t]*(\S*)", block, flags=re.MULTILINE)
        word = match[1].lower() if match else ""
        if word and word not in ANSWERS:
            raise ValueError(f"rule {number}: write met, not_met or unknown, not {word!r}")
        if word:
            found[number] = word
    return found


def make() -> None:
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists; not overwriting your answers")
    items = pick(json.loads(PILOT.read_text()))
    topics = load_topics(RAW / "topics2021.xml")
    corpus = Corpus(RAW)
    lines = [
        "# Hand-check",
        "",
        "For each rule, read the patient note and write one word after `Your answer:`",
        "",
        "- `met`: the note shows the rule's statement is true of this patient",
        "- `not_met`: the note shows it is false",
        "- `unknown`: the note does not say",
        "",
        "For an **exclusion** rule, `met` means the patient HAS the thing that rules them out.",
        "",
        "# Patient notes",
    ]
    for patient in sorted({item["patient"] for item in items}, key=int):
        lines += ["", f"## Patient {patient}", "", topics[patient].strip()]
    lines += ["", "# Rules"]
    for number, item in enumerate(items, start=1):
        rule = " ".join(item["quote"].split())
        lines += [
            "",
            f"## Rule {number}",
            f"Patient {item['patient']} · {item['section']} rule · "
            f"trial: {corpus.get(item['trial']).title}",
            "",
            f"> {rule}",
            "",
            "Your answer: ",
        ]
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    SHEET.write_text("\n".join(lines) + "\n")
    KEY.write_text(json.dumps(items, indent=2))
    print(f"wrote {SHEET} with {len(items)} rules")


def score() -> None:
    key = json.loads(KEY.read_text())
    yours = read_answers(SHEET.read_text())
    pairs = Counter((yours[n], item["answer"]) for n, item in enumerate(key, 1) if n in yours)
    agree = sum(count for (you, model), count in pairs.items() if you == model)
    print(f"answered {len(yours)} of {len(key)}; you agree with the model on {agree}")
    for (you, model), count in sorted(pairs.items()):
        print(f"  you {you:8s} model {model:8s} {count}")
    for n, item in enumerate(key, 1):
        if n in yours and yours[n] != item["answer"]:
            print(f"rule {n} (patient {item['patient']}): you {yours[n]}, model {item['answer']}"
                  f" because: {item['reason']}")


def compare() -> None:
    """Your answers stay fixed; only the model's side changes."""
    key = json.loads((BASELINE / "key.json").read_text())
    yours = read_answers((BASELINE / "sheet.md").read_text())
    before = json.loads((BASELINE / PILOT.name).read_text())
    after = json.loads(PILOT.read_text())
    new = {(r["patient"], r["trial"]): r for r in after}
    rules: list[dict[str, Any]] = []
    for n, item in enumerate(key, 1):
        result = new.get((item["patient"], item["trial"]), {"rules": []})
        wanted = rule_key(item["quote"])
        match: dict[str, Any] = next(
            (r for r in result["rules"] if rule_key(r["quote"]) == wanted), {}
        )
        rules.append(
            {
                "rule": n,
                "patient": item["patient"],
                "quote": item["quote"],
                "you": yours.get(n),
                "before": item["answer"],
                "after": match.get("answer"),
                "direction": match.get("direction"),
                "reason_after": match.get("reason"),
            }
        )
    old = {(r["patient"], r["trial"]): r for r in before}
    disagreements = [r for r in rules if r["you"] != r["after"]]
    report = {
        "rules_judged": len(yours),
        "agree_before": sum(r["you"] == r["before"] for r in rules),
        "agree_after": sum(r["you"] == r["after"] for r in rules),
        "not_matched_after": [r["rule"] for r in rules if r["after"] is None],
        "verdicts_before": dict(Counter(f"{r['verdict']} / {r['expert']}" for r in before)),
        "verdicts_after": dict(Counter(f"{r['verdict']} / {r['expert']}" for r in after)),
        "verdict_changes": [
            {"patient": p, "trial": t, "before": old[p, t]["verdict"], "after": r["verdict"],
             "expert": r["expert"]}
            for (p, t), r in new.items()
            if old[p, t]["verdict"] != r["verdict"]
        ],
        "remaining_disagreements": disagreements,
        "human_review": [
            {"patient": r["patient"], "trial": r["trial"], "quote": quote}
            for r in after
            for quote in r["needs_review"]
        ],
        "rules": rules,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    for name in ("agree_before", "agree_after", "not_matched_after", "verdicts_before",
                 "verdicts_after", "verdict_changes", "human_review"):
        print(name, report[name])
    for r in disagreements:
        print(f"rule {r['rule']}: you {r['you']}, before {r['before']}, after {r['after']}"
              f" ({r['direction']}): {r['reason_after']}")


if __name__ == "__main__":
    commands = {"make": make, "score": score, "compare": compare}
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command not in commands:
        raise SystemExit("use: python -m evals.handcheck make|score|compare")
    commands[command]()
