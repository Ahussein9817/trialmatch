"""The steps from a patient note to an answer, joined with LangGraph.

search ─┬─ (no eligibility check: free) ──────────────> done
        └─ parse the note ─> check each trial (paid) ─> done
"""

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.eligibility import CheckedRule, effect
from app.llm import BadReply, Model
from app.parse_patient import parse_patient
from app.routing import review_queue, route
from app.schema import Trial

ORDER = {"eligible": 0, "uncertain": 1, "excluded": 2, None: 1}


def explain(verdict: str, rules: list[CheckedRule]) -> dict[str, Any]:
    """Say what a verdict means. It never changes the verdict."""
    to_confirm = [rule.quote for rule in rules if effect(rule) in ("open", "review")]
    if verdict == "excluded":
        summary = "a barrier was found"
    elif verdict == "eligible":
        summary = "meets every rule checked"
    elif to_confirm:
        summary = f"no known barrier found; {len(to_confirm)} to confirm before it counts"
    else:
        summary = "not every part of the criteria was checked"
    return {"summary": summary, "to_confirm": to_confirm}


class State(TypedDict, total=False):
    note: str
    top: int
    check: bool
    ids: list[str]
    profile: dict[str, Any] | None
    trials: list[dict[str, Any]]


def build(
    search: Callable[[str, int], list[str]],
    get_trial: Callable[[str], Trial],
    model: Model,
) -> Any:
    def find(state: State) -> State:
        ids = search(state["note"], state["top"])
        trials: list[dict[str, Any]] = [
            {"nct_id": i, "title": get_trial(i).title, "verdict": None, "model": None, "rules": []}
            for i in ids
        ]
        return {"ids": ids, "trials": trials, "profile": None}

    def parse(state: State) -> State:
        try:
            return {"profile": parse_patient(model, state["note"]).model_dump()}
        except (BadReply, ValueError):
            return {"profile": None}

    def check(state: State) -> State:
        checked = []
        for trial in state["trials"]:
            criteria = get_trial(trial["nct_id"]).criteria
            try:
                result = route(model, state["note"], criteria)
                update = {
                    "verdict": result.verdict,
                    "model": result.model,
                    "rules": [rule.model_dump() for rule in result.rules],
                    "needs_review": review_queue(result.rules),
                } | explain(result.verdict, result.rules)
            except (BadReply, ValueError):
                # fail closed
                update = {"verdict": "uncertain", "summary": "could not be checked"}
            checked.append(trial | update)
        # Best verdict first; the search order is kept within each group.
        return {"trials": sorted(checked, key=lambda t: ORDER[t["verdict"]])}

    graph = StateGraph(State)
    graph.add_node("find", find)
    graph.add_node("parse", parse)
    graph.add_node("check", check)
    graph.add_edge(START, "find")
    graph.add_conditional_edges("find", lambda s: "parse" if s["check"] else END, ["parse", END])
    graph.add_edge("parse", "check")
    graph.add_edge("check", END)
    return graph.compile()
