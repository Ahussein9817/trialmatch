import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.api import create_app
from app.eligibility import CheckedRule, TrialAnswers
from app.graph import build, explain
from app.parse_patient import Profile
from app.schema import Trial
from app.spend import Cache, Ledger

NOTE = "45 M with glioma and hypertension."


def trial(nct_id: str, rule: str) -> Trial:
    return Trial(
        nct_id=nct_id,
        title=nct_id,
        summary="",
        conditions=(),
        interventions=(),
        criteria=f"Inclusion Criteria:\n- {rule}",
        sex="all",
        min_age_years=None,
        max_age_years=None,
        status="",
    )


TRIALS = {t.nct_id: t for t in [trial("NCT00000001", "No glioma"), trial("NCT00000002", "Glioma")]}


class FakeModel:
    """Says the first trial's rule fails and the second one's holds."""

    def __init__(self, folder: Path) -> None:
        self.cache = Cache(folder)
        profile = Profile(facts=[], rejected=0, complete=True)
        self.cache.get = lambda *_: profile.model_dump_json()  # type: ignore[method-assign]
        self.calls = 0

    def ask(self, name: str, system: str, user: str, shape: type) -> TrialAnswers:
        self.calls += 1
        quote, answer = ("No glioma", "not_met") if "No glioma" in user else ("Glioma", "met")
        return TrialAnswers.model_validate(
            {
                "rules": [
                    {"quote": quote, "direction": "requirement", "answer": answer, "reason": "r"}
                ]
            }
        )


def client(tmp_path: Path, model: Any) -> TestClient:
    def loader() -> tuple[Any, Ledger]:
        graph = build(lambda note, k: list(TRIALS)[:k], TRIALS.__getitem__, model)
        return graph, Ledger(tmp_path / "spend.jsonl", 20.0)

    return TestClient(create_app(loader, tmp_path / "audit.jsonl"))


def test_search_only_never_calls_the_model_and_is_logged(tmp_path: Path) -> None:
    model = FakeModel(tmp_path)
    with client(tmp_path, model) as api:
        reply = api.post("/match", json={"note": NOTE}).json()
    assert model.calls == 0
    assert [t["verdict"] for t in reply["trials"]] == [None, None]
    logged = json.loads((tmp_path / "audit.jsonl").read_text())
    assert logged["id"] == reply["request_id"]
    assert NOTE not in json.dumps(logged)


def test_checked_trials_are_ordered_by_verdict(tmp_path: Path) -> None:
    with client(tmp_path, FakeModel(tmp_path)) as api:
        reply = api.post("/match", json={"note": NOTE, "check_eligibility": True}).json()
    assert [(t["nct_id"], t["verdict"]) for t in reply["trials"]] == [
        ("NCT00000002", "eligible"),
        ("NCT00000001", "excluded"),
    ]


def test_bad_requests_are_refused(tmp_path: Path) -> None:
    with client(tmp_path, FakeModel(tmp_path)) as api:
        assert api.post("/match", json={"note": "short"}).status_code == 422
        assert api.post("/match", json={"note": NOTE, "top": 500}).status_code == 422


def test_an_unanswered_rule_is_listed_to_confirm() -> None:
    rule = CheckedRule(
        quote="ECOG 0-1", direction="requirement", answer="unknown", reason="r", section="inclusion"
    )
    shown = explain("uncertain", [rule])
    assert shown["to_confirm"] == ["ECOG 0-1"]
    assert shown["summary"].startswith("no known barrier found; 1")
    assert explain("uncertain", [])["summary"] == "not every part of the criteria was checked"
