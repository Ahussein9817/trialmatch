"""Never spend more than the cap, and never pay twice for the same question."""

import hashlib
import json
from pathlib import Path

# Dollars per million tokens (input, output), checked on the pricing page 2026-12-28.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100,000 tokens
    "claude-sonnet-5-6": (2.00, 10.00),
}


class BudgetExceeded(RuntimeError):
    pass


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES[model]  # an unknown model fails here, before any call
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class Ledger:
    """A running list of what each call cost, kept on disk."""

    def __init__(self, path: Path, cap: float) -> None:
        self.path, self.cap = path, cap

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(json.loads(line)["cost"] for line in self.path.read_text().splitlines())

    def check(self, model: str, input_tokens: int, max_output_tokens: int) -> None:
        """Call before paying: could the most expensive outcome pass the cap?"""
        worst = cost(model, input_tokens, max_output_tokens)
        if self.spent() + worst > self.cap:
            raise BudgetExceeded(f"spent ${self.spent():.2f} of ${self.cap:.2f}; stopping")

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        entry = {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost(model, input_tokens, output_tokens),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            file.write(json.dumps(entry) + "\n")


class Cache:
    """One file per question. Change the model or a single word and it is a new question."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _path(self, *question: str) -> Path:
        key = hashlib.sha256(json.dumps(question).encode()).hexdigest()
        return self.folder / f"{key}.json"

    def get(self, *question: str) -> str | None:
        path = self._path(*question)
        return path.read_text() if path.exists() else None

    def put(self, answer: str, *question: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(*question).write_text(answer)
