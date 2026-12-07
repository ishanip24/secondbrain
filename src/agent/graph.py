"""Compiled LangGraph CRAG workflow.

Shape:

    parse_query
        │ (is_in_scope?)
        ├── NO ──► abstain ─► END
        │
        ▼ YES
    retrieve ─► grade_documents
                     │
                     ├── relevant >= 2         ─► synthesize ─► END
                     ├── < 2 and retries < 2   ─► rewrite_query ─► retrieve
                     └── < 2 and retries >= 2  ─► abstain ─► END
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    abstain,
    grade_documents,
    parse_query,
    retrieve,
    rewrite_query,
    route_after_grading,
    synthesize,
)
from src.agent.state import AgentState


def _route_after_parse(state: AgentState) -> str:
    plan = state.get("query_plan")
    if plan and not plan.is_in_scope:
        return "abstain"
    return "retrieve"


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("parse_query", parse_query)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("synthesize", synthesize)
    g.add_node("abstain", abstain)

    g.add_edge(START, "parse_query")
    g.add_conditional_edges(
        "parse_query",
        _route_after_parse,
        {"retrieve": "retrieve", "abstain": "abstain"},
    )
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "synthesize": "synthesize",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("synthesize", END)
    g.add_edge("abstain", END)

    return g.compile()


@lru_cache(maxsize=1)
def get_compiled_graph():
    return build_graph()
