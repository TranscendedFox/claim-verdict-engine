from typing import TypedDict

class AgentState(TypedDict):
    run_id: str                 # unique identifier for this run
    claim: str                  # never changes
    search_queries: list[str]   # planner writes, search reads
    raw_evidence: list[str]     # search writes, reasoner reads
    retrieved_docs: list[str]   # RAG writes, reasoner reads
    reasoning: str              # reasoner writes
    verdict: str                # verdict node writes
    confidence: float           # used by the router
    iterations: int             # loop guard