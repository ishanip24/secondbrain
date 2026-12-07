"""LangGraph state container for the CRAG workflow."""
from __future__ import annotations

from typing import Optional, TypedDict

from src.schemas import DiscoveryResponse, QueryPlan, ScoredChunk, TraceStep


class AgentState(TypedDict, total=False):
    # Inputs
    user_query: str

    # Parsed plan
    query_plan: QueryPlan

    # Retrieval / reranking state (mutated across loops)
    current_query: str          # possibly rewritten
    retries: int
    candidates: list[ScoredChunk]
    graded: list[ScoredChunk]   # subset of candidates with `.grade` filled

    # Terminal output
    response: Optional[DiscoveryResponse]
    abstained: bool

    # Observability
    trace: list[TraceStep]
