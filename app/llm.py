"""Ask Claude a question and get back data in a fixed shape, within the spending cap."""

from typing import Any, TypeVar

import anthropic
from anthropic import transform_schema
from pydantic import BaseModel

from app.spend import Cache, Ledger

CHEAP = "claude-haiku-5-5"
STRONG = "claude-sonnet-5-6"
MAX_TOKENS = 8_000  # includes the model's thinking
EFFORT = "medium"

Shape = TypeVar("Shape", bound=BaseModel)


class BadReply(RuntimeError):
    """The model stopped early or refused. Nothing from this reply is used."""


class Model:
    def __init__(self, ledger: Ledger, cache: Cache, client: Any = None) -> None:
        self.ledger, self.cache = ledger, cache
        self._client = client  # tests pass a fake one

    @property
    def client(self) -> Any:
        # Created only when a real call is needed, so cached reruns need no key.
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    def send(
        self, model: str, system: str, messages: list[dict[str, Any]], **extra: Any
    ) -> Any:
        """One paid call: check the cap, call, record what it cost."""
        # Two characters per token over-counts, so the cap check errs on the safe side.
        sent = len(system) + len(str(messages)) + len(str(extra))
        self.ledger.check(model, sent // 2, MAX_TOKENS)
        extra.setdefault("output_config", {"effort": EFFORT})
        if model == STRONG:  # if it declines, the API retries on another Sonnet
            extra |= {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        response = self.client.beta.messages.create(
            model=model, max_tokens=MAX_TOKENS, system=system, messages=messages, **extra
        )
        # Record the cost first: a bad reply is still billed.
        self.ledger.add(model, response.usage.input_tokens, response.usage.output_tokens)
        return response

    def ask(self, model: str, system: str, user: str, shape: type[Shape]) -> Shape:
        schema = transform_schema(shape)
        question = (model, EFFORT, system, user, str(schema))
        saved = self.cache.get(*question)
        if saved is not None:
            return shape.model_validate_json(saved)

        output_config = {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}}
        response = self.send(
            model, system, [{"role": "user", "content": user}], output_config=output_config
        )
        if response.stop_reason != "end_turn":
            raise BadReply(f"{model} stopped with {response.stop_reason}")
        text = "".join(block.text for block in response.content if block.type == "text")
        result = shape.model_validate_json(text)
        self.cache.put(text, *question)
        return result
