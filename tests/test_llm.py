from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.eligibility import TrialAnswers
from app.llm import CHEAP, STRONG, BadReply, Model
from app.spend import BudgetExceeded, Cache, Ledger


class FakeClient:
    def __init__(self, stop_reason: str = "end_turn") -> None:
        self.calls: list[dict[str, Any]] = []
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request: Any) -> SimpleNamespace:
        self.calls.append(request)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=100, output_tokens=200),
            content=[SimpleNamespace(type="text", text='{"rules": []}')],
        )


def build(tmp_path: Path, client: FakeClient, cap: float = 20.0) -> Model:
    return Model(Ledger(tmp_path / "spend.jsonl", cap), Cache(tmp_path / "cache"), client)


def test_same_question_is_paid_once(tmp_path: Path) -> None:
    client = FakeClient()
    model = build(tmp_path, client)
    for _ in range(2):
        assert model.ask(CHEAP, "s", "u", TrialAnswers).rules == []
    assert len(client.calls) == 1
    assert model.ledger.spent() > 0


def test_cap_stops_before_the_call(tmp_path: Path) -> None:
    client = FakeClient()
    with pytest.raises(BudgetExceeded):
        build(tmp_path, client, cap=0.001).ask(STRONG, "s", "u", TrialAnswers)
    assert client.calls == []


def test_bad_reply_is_billed_but_not_saved(tmp_path: Path) -> None:
    client = FakeClient("refusal")
    model = build(tmp_path, client)
    for _ in range(2):
        with pytest.raises(BadReply):
            model.ask(STRONG, "s", "u", TrialAnswers)
    assert len(client.calls) == 2
    assert client.calls[0]["fallbacks"] == "default"
    assert model.ledger.spent() > 0
