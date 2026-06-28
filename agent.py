import os
import json
import time
from dotenv import load_dotenv
import groq as groq_lib
from groq import Groq
import chromadb
import hashlib
from chromadb.utils import embedding_functions
from database import log_verdict, log_reasoning_trace
import uuid
from tavily import TavilyClient

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
llm = Groq(api_key=groq_api_key)

tavily_client = TavilyClient(api_key=os.getenv("TAVILY"))
chroma_client = chromadb.Client()

embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.get_or_create_collection(
    "evidence",
    embedding_function=embedder
)

def _llm_invoke(prompt: str, retries: int = 3, backoff: float = 2.0):
    for attempt in range(1, retries + 1):
        try:
            response = llm.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt == retries:
                raise
            wait = backoff ** attempt
            print(f"[groq] error on attempt {attempt}/{retries}, retrying in {wait:.0f}s...")
            time.sleep(wait)

def planner_node(state: dict) -> dict:
    claim = state["claim"]
    print(f"[planner] claim received: {claim}")
    
    prompt = f"""
        Given this claim: {claim}

        Generate 2-3 search queries to verify it.

        Return only a JSON object in this exact format, no explanation:
        {{"queries": ["query 1", "query 2", "query 3"]}}

    """
    response = _llm_invoke(prompt)
    search_queries = json.loads(response)["queries"]
    
    state["search_queries"] = search_queries
    return state

def search_node(state: dict) -> dict:
    search_queries = state["search_queries"]
    print("[search] queries:\n" + "\n".join(f"  - {q}" for q in search_queries))
    
    raw_evidence = []
    for query in search_queries:
        response = tavily_client.search(query)
        for result in response["results"]:
                content = result.get("content", "No content available")
                url = result.get("url", "No URL available")
                raw_evidence.append(f"Source: {url}\nContent: {content}")   

    state["raw_evidence"] = raw_evidence
    return state


def rag_node(state: dict) -> dict:
    raw_evidence = state["raw_evidence"]
    print(f"[RAG] {len(raw_evidence)} evidence item(s):")
    for e in raw_evidence:
        lines = e.split("\n", 1)
        url = lines[0].replace("Source: ", "")
        snippet = lines[1].replace("Content: ", "")[:120].replace("\n", " ") + "..." if len(lines) > 1 else ""
        print(f"  - {url}\n    {snippet}")

    for i, chunk in enumerate(raw_evidence):
        chunk_id = hashlib.md5(chunk.encode()).hexdigest()
        collection.add(
            documents=[chunk],
            metadatas=[{"source": f"result_{i}"}],
            ids=[chunk_id]
        )

    results = collection.query(
        query_texts=[state["claim"]],
        n_results=5)
    
    retrieved_docs = results["documents"][0]

    state["retrieved_docs"] = retrieved_docs
    return state

def reasoner_node(state: dict) -> dict:
    retrieved_docs = state["retrieved_docs"]
    print(f"[reasoner] processing {len(retrieved_docs)} retrieved doc(s)")

    claim = state["claim"]
    evidence = "\n\n".join(retrieved_docs)

    prompt = f"""
        Given this claim: {claim}

        and those evidences: {evidence}

        Return only a JSON object in this exact format, no explanation:
        {{"verdict": "True/False/Uncertain", "confidence": 0.0, "reasoning": "your reasoning here"}}

    """

    response = _llm_invoke(prompt)
    parsed = json.loads(response)    

    log_reasoning_trace(state['run_id'], state['iterations'], parsed["reasoning"], parsed["confidence"])

    state["verdict"] = parsed["verdict"]
    state["confidence"] = parsed["confidence"]
    state["reasoning"] = parsed["reasoning"]
    state["iterations"] = state["iterations"] + 1

    return state

def verdict_node(state: dict) -> dict:
    sources = [doc.split("\n")[0].replace("Source: ", "") for doc in state["retrieved_docs"]]
    log_verdict(state['run_id'], state['claim'], state['verdict'], state['confidence'], state['reasoning'], state['iterations'], sources)
    print(f"[verdict] final verdict: {state['verdict']}")
    print(f"[verdict] confidence: {state['confidence']}")
    print(f"[verdict] reasoning: {state['reasoning']}")
    return state

def run_agent(claim: str) -> dict:
    state = {
        "run_id": str(uuid.uuid4()),
        "claim": claim,
        "search_queries": [],
        "raw_evidence": [],
        "retrieved_docs": [],
        "reasoning": "",
        "verdict": "",
        "confidence": 0.0,
        "iterations": 0
    }

    try:
        state = planner_node(state)
    except Exception as e:
        print(f"[error] planner failed: {e}")
        state["verdict"] = "Uncertain"
        state["reasoning"] = "Agent failed at planning stage."
        return state

    while True:
        try:
            state = search_node(state)
            state = rag_node(state)
            state = reasoner_node(state)
        except Exception as e:
            print(f"[error] agent failed on iteration {state['iterations']}: {e}")
            state["verdict"] = "Uncertain"
            state["reasoning"] = f"Agent failed during research: {str(e)}"
            break

        if state["confidence"] >= 0.7 or state["iterations"] >= 3:
            break

    state = verdict_node(state)
    return state