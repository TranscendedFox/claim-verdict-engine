import os
import json
import time
from dotenv import load_dotenv
import groq as groq_lib
from langchain_groq import ChatGroq
from state import AgentState
from tavily import TavilyClient
import chromadb
from chromadb.utils import embedding_functions
import hashlib
from database import log_verdict, log_reasoning_trace

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_api_key)


def _llm_invoke(prompt: str, retries: int = 3, backoff: float = 2.0):
    for attempt in range(1, retries + 1):
        try:
            return llm.invoke(prompt)
        except groq_lib.InternalServerError as e:
            if e.status_code != 503 or attempt == retries:
                raise
            wait = backoff ** attempt
            print(f"[groq] 503 on attempt {attempt}/{retries}, retrying in {wait:.0f}s...")
            time.sleep(wait)
tavily_client = TavilyClient(api_key=os.getenv("TAVILY"))
chroma_client = chromadb.Client()

embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.get_or_create_collection(
    "evidence",
    embedding_function=embedder
)

def planner_node(state: AgentState) -> dict:
    claim = state["claim"]
    print(f"[planner] claim received: {claim}")
    
    prompt = f"""
        Given this claim: {claim}

        Generate 2-3 search queries to verify it.

        Return only a JSON object in this exact format, no explanation:
        {{"queries": ["query 1", "query 2", "query 3"]}}

    """
    response = _llm_invoke(prompt)
    search_queries = json.loads(response.content)["queries"]
    
    return {"search_queries": search_queries}


def search_node(state: AgentState) -> dict:
    search_queries = state["search_queries"]
    print("[search] queries:\n" + "\n".join(f"  - {q}" for q in search_queries))
    
    raw_evidence = []
    for query in search_queries:
        response = tavily_client.search(query)
        for result in response["results"]:
                content = result.get("content", "No content available")
                url = result.get("url", "No URL available")
                raw_evidence.append(f"Source: {url}\nContent: {content}")   

    return {"raw_evidence": raw_evidence}


def rag_node(state: AgentState) -> dict:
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
    
    return {"retrieved_docs": retrieved_docs}

def reasoner_node(state: AgentState) -> dict:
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
    parsed = json.loads(response.content)    

    log_reasoning_trace(state['run_id'], state['iterations'], parsed["reasoning"], parsed["confidence"])

    return {
        "verdict": parsed["verdict"],
        "confidence": parsed["confidence"],
        "reasoning": parsed["reasoning"],
        "iterations": state["iterations"] + 1
    }

def verdict_node(state: AgentState) -> dict:
    
    sources = [doc.split("\n")[0].replace("Source: ", "") for doc in state["retrieved_docs"]]
    log_verdict(state['run_id'], state['claim'], state['verdict'], state['confidence'], state['reasoning'], state['iterations'], sources)
    
    print(f"[verdict] final verdict: {state['verdict']}")
    print(f"[verdict] confidence: {state['confidence']}")
    print(f"[verdict] reasoning: {state['reasoning']}")
    return {}