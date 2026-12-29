from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.llm import Model
from app.parse_patient import MAX_TURNS, parse_patient
from app.spend import Cache, Ledger

NOTE = "48 M with a history of hypertension. No diabetes."


def use(number: int, quote: str, name: str = "hypertension") -> SimpleNamespace:
    arguments = {"kind": "condition", "name": name, "negated": False, "quote": quote}
    return SimpleNamespace(type="tool_use", id=f"t{number}", input=arguments)


class FakeClient:
    def __init__(self, *turns: list[SimpleNamespace]) -> None:
        self.turns, self.calls = list(turns), 0
        self.sent: list[Any] = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request: Any) -> SimpleNamespace:
        self.sent = list(request["messages"])
        content = self.turns[min(self.calls, len(self.turns) - 1)]
        self.calls += 1
        return SimpleNamespace(
            stop_reason="tool_use" if content else "end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=10),
            content=content,
        )


def build(tmp_path: Path, client: FakeClient) -> Model:
    return Model(Ledger(tmp_path / "spend.jsonl", 20.0), Cache(tmp_path / "cache"), client)


def test_refused_quote_is_reported_and_can_be_fixed(tmp_path: Path) -> None:
    client = FakeClient([use(1, "high blood pressure")], [use(2, "hypertension")], [])
    profile = parse_patient(build(tmp_path, client), NOTE)
    assert [f.quote for f in profile.facts] == ["hypertension"]
    assert (profile.rejected, profile.complete) == (1, True)
    assert client.sent[2]["content"][0]["is_error"] is True


def test_loop_stops_at_the_turn_limit_and_is_cached(tmp_path: Path) -> None:
    client = FakeClient([use(1, "hypertension")])
    model = build(tmp_path, client)
    profile = parse_patient(model, NOTE)
    assert (client.calls, profile.complete, len(profile.facts)) == (MAX_TURNS, False, 1)
    parse_patient(model, NOTE)
    assert client.calls == MAX_TURNS
