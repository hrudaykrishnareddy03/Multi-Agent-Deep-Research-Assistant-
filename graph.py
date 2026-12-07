from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from config import make_llm
from state import State
from agents import (make_rewriter, make_decider, route_decide, make_planner,
                    make_researcher, make_critic, make_writer, approve_all, route)

MEMORY = MemorySaver()   # keeps each chat's state in RAM; resets when the server restarts


def build_graph(api_key=None, use_critic=True, checkpointer=None):
    llm = make_llm(api_key)
    g = StateGraph(State)
    g.add_node("rewrite", make_rewriter(llm))
    g.add_node("decide", make_decider(llm))
    g.add_node("planner", make_planner(llm))
    g.add_node("researcher", make_researcher(llm))
    g.add_node("critic", make_critic(llm) if use_critic else approve_all)
    g.add_node("writer", make_writer(llm))

    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "decide")
    g.add_conditional_edges("decide", route_decide, {"planner": "planner", "writer": "writer"})
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "critic")
    g.add_conditional_edges("critic", route, {"researcher": "researcher", "writer": "writer"})
    g.add_edge("writer", END)
    return g.compile(checkpointer=checkpointer)