import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from database import init_db
from graph import app as graph_app


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(lifespan=lifespan)


class ClaimRequest(BaseModel):
    claim: str


class VerdictResponse(BaseModel):
    run_id: str
    claim: str
    verdict: str
    confidence: float
    reasoning: str
    iterations: int


@app.post("/check", response_model=VerdictResponse)
def check_claim(body: ClaimRequest):
    run_id = str(uuid.uuid4())
    result = graph_app.invoke({
        "run_id": run_id,
        "claim": body.claim,
        "search_queries": [],
        "raw_evidence": [],
        "retrieved_docs": [],
        "reasoning": "",
        "verdict": "",
        "confidence": 0.0,
        "iterations": 0
    })
    return VerdictResponse(
        run_id=run_id,
        claim=result["claim"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        reasoning=result["reasoning"],
        iterations=result["iterations"]
    )
