from pathlib import Path

import pytest

from app.spend import BudgetExceeded, Cache, Ledger, cost


def test_cost_from_price_per_million() -> None:
    assert cost("claude-sonnet-5-6", 1_000_000, 100_000) == pytest.approx(3.0)


def test_ledger_adds_up_and_stops_at_the_cap(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "spend.jsonl", cap=0.05)
    ledger.check("claude-sonnet-5-6", 1_000, 1_000)
    ledger.add("claude-sonnet-5-6", 1_000, 4_000)
    assert ledger.spent() == pytest.approx(0.042)
    with pytest.raises(BudgetExceeded):
        ledger.check("claude-sonnet-5-6", 1_000, 1_000)


def test_cache_returns_only_the_same_question(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    cache.put("yes", "model-a", "question")
    assert cache.get("model-a", "question") == "yes"
    assert cache.get("model-b", "question") is None
