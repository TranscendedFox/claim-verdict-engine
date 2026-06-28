# Claim Verdict Engine
 
An agentic AI system that takes a text claim, researches it using live web search, and returns a structured verdict — **True**, **False**, or **Uncertain** — with sources and reasoning.
 
Built as a portfolio project targeting Agentic AI Engineer roles.
 
---

## How it works
 
A user sends a claim to a Telegram bot. The agent researches it autonomously and replies with a verdict, confidence score, and reasoning chain.
 
```
Telegram message → FastAPI → LangGraph agent → verdict → Telegram reply
```

The agent runs a multi-step reasoning loop:
 
1. **Planner** — decomposes the claim into 2-3 targeted search queries (Groq/LLaMA-3.3-70b)
2. **Search** — runs each query against the live web (Tavily)
3. **RAG retrieval** — embeds results into a local vector store and retrieves the top-5 most relevant chunks (Chroma + all-MiniLM-L6-v2)
4. **Reasoner** — synthesizes evidence into a structured verdict with confidence score (Groq/LLaMA-3.3-70b)
5. **Router** — if confidence is below 0.7 and iterations < 3, loops back to search for more evidence
6. **Verdict** — exits the loop and logs the result to SQLite
---

## Tech stack

| Component | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM inference | Groq (LLaMA-3.3-70b-versatile) |
| Web search | Tavily |
| Vector store | Chroma + all-MiniLM-L6-v2 |
| Logging | SQLite |
| API layer | FastAPI |
| User interface | Telegram bot |
 
Everything runs locally.

---

## Project structure

```
Fact Check Agent/
├── state.py          # AgentState TypedDict — shared data contract
├── nodes.py          # All agent node functions
├── graph.py          # LangGraph graph definition and compilation
├── database.py       # SQLite logging (verdicts + reasoning trace)
├── main.py           # FastAPI app and /check endpoint
├── telegram_bot.py   # Telegram bot (polling-based)
└── requirements.txt
```

---

## Setup

**1. Clone the repo and install dependencies**

```bash
git clone https://github.com/GalMilon/claim-verdict-engine.git
cd claim-verdict-engine
pip install -r requirements.txt
```

**2. Create a `.env` file**

```
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
```

- Groq API key: [console.groq.com](https://console.groq.com)
- Tavily API key: [app.tavily.com](https://app.tavily.com)
- Telegram bot token: message [@BotFather](https://t.me/BotFather) on Telegram

**3. Run the FastAPI server**

```bash
uvicorn main:app --reload
```

**4. Run the Telegram bot**

```bash
python telegram_bot.py
```

---

## API

### `POST /check`

Accepts a claim and returns a structured verdict.

**Request:**
```json
{
  "claim": "The Great Wall of China is visible from space with the naked eye"
}
```

**Response:**
```json
{
  "run_id": "a3f8c2d1-4b5e-...",
  "claim": "The Great Wall of China is visible from space with the naked eye",
  "verdict": "False",
  "confidence": 0.95,
  "reasoning": "Multiple credible sources including NASA confirm that the Great Wall is not visible from space with the naked eye due to its narrow width. This is a widely debunked myth.",
  "iterations": 1
}
```

Interactive API docs available at `http://localhost:8000/docs`.

---

## Logging

Every claim check is persisted to `fact_check.db` with two tables:

- **`verdicts`** — one row per completed claim: claim, verdict, confidence, reasoning, sources, timestamp
- **`reasoning_trace`** — one row per reasoning iteration: useful for debugging agent behavior and confidence calibration

---

## Key design decisions

**Why LangGraph over a fixed pipeline?**
The agent needs to decide when it has enough evidence. A fixed pipeline always runs the same steps. LangGraph's conditional edges let the agent loop back for more search iterations when confidence is low — that's genuine agentic behavior.

**Why Chroma + MiniLM for RAG?**
Tavily returns up to 15 results per run. Passing all of them to the LLM is noisy and wastes context window. Embedding results and retrieving only the top-5 most semantically relevant chunks produces cleaner reasoning with less hallucination.

**Why SQLite?**
Lightweight, local, zero setup. The reasoning trace table provides full observability into how the agent reached its verdict — essential for debugging overconfidence and prompt tuning.

---

## Alternative implementation
 
The `no-framework` branch contains a reimplementation of the same agent without LangGraph or any agent orchestration library. It uses:
 
- **Raw Groq SDK** (`groq` Python package) instead of LangChain/LangGraph wrappers
- **Direct HTTP search calls** with `requests` instead of a search client library
- **A manual `while` loop** with an explicit iteration guard instead of a graph with conditional edges
- **Node-level error handling** with try/except blocks — something LangGraph abstracts away
The core agent logic collapses to ~30 lines. The exercise makes clear exactly what LangGraph provides: state merging, conditional routing, node-level failure isolation, and checkpointing.
 
```bash
git checkout no-framework
```
