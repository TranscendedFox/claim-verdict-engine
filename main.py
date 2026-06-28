from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from database import init_db
from agent import run_agent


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
    result = run_agent(body.claim)
    return VerdictResponse(
        run_id=result["run_id"],
        claim=result["claim"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        reasoning=result["reasoning"],
        iterations=result["iterations"]
    )