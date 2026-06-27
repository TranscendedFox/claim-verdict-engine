from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import planner_node, search_node, rag_node, reasoner_node, verdict_node
import uuid

def router(state: AgentState) -> str:
    if state["confidence"] < 0.7 and state["iterations"] < 3:
        return "search"
    return "verdict"

graph = StateGraph(AgentState)
graph.add_node("planner", planner_node)
graph.add_node("search", search_node)
graph.add_node("rag", rag_node)
graph.add_node("reasoner", reasoner_node)
graph.add_node("verdict", verdict_node)

graph.add_edge("planner", "search")
graph.add_edge("search", "rag")
graph.add_edge("rag", "reasoner")

graph.add_conditional_edges(
    "reasoner",
    router,
    {"search": "search", "verdict": "verdict"}
)

graph.set_entry_point("planner")
app = graph.compile()