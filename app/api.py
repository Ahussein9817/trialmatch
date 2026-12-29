"""Serve the matcher on this computer only: python -m app.api

Research decision support on synthetic patients. Not medical advice.
"""

import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app import audit
from app.graph import build
from app.llm import Model
from app.retrieval import load
from app.spend import BudgetExceeded, Cache, Ledger

CAP = 20.00
AUDIT = Path("data/audit.jsonl")
DISCLAIMER = "Research decision support on synthetic patients. Not medical advice."


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str = Field(min_length=10, max_length=5_000)
    top: int = Field(default=10, ge=1, le=10)
    check_eligibility: bool = False  # True calls the model and costs money


def load_service() -> tuple[Any, Ledger]:
    retriever, corpus = load(Path("data/raw"), Path("data/embeddings"))
    ledger = Ledger(Path("data/spend.jsonl"), CAP)
    model = Model(ledger, Cache(Path("cache/llm")))
    return build(retriever.search, corpus.get, model), ledger


def create_app(
    loader: Callable[[], tuple[Any, Ledger]] = load_service, audit_path: Path = AUDIT
) -> FastAPI:
    service: dict[str, Any] = {}
    one_at_a_time = threading.Lock()  # keeps each request's cost and log separate

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service["graph"], service["ledger"] = loader()
        yield

    api = FastAPI(title="TrialMatch", lifespan=lifespan)

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/match")
    def match(request: MatchRequest) -> dict[str, Any]:
        with one_at_a_time:
            ledger: Ledger = service["ledger"]
            before = ledger.spent()
            state = {"note": request.note, "top": request.top, "check": request.check_eligibility}
            try:
                result = service["graph"].invoke(state)
            except BudgetExceeded as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            entry = {
                "checked": request.check_eligibility,
                "cost": round(ledger.spent() - before, 6),
                "profile": result["profile"],
                "trials": result["trials"],
            }
            request_id = audit.record(audit_path, request.note, entry)
        return {"request_id": request_id, "disclaimer": DISCLAIMER, **entry}

    return api


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
