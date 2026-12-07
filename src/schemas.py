"""Pydantic v2 schemas shared across ingestion, retrieval, agent, API, and UI."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ============================================================================
# Ingestion / Storage
# ============================================================================

class RawCaption(BaseModel):
    """A single raw caption line as returned by youtube-transcript-api."""
    text: str
    start: float
    duration: float


class VideoMetadata(BaseModel):
    """Metadata attached to every chunk from the same video."""
    video_id: str
    episode_title: str
    channel_name: str
    published_year: Optional[int] = None
    url: str


class TranscriptChunk(BaseModel):
    """A timestamp-preserving chunk ready for embedding + indexing."""
    chunk_id: str
    video_id: str
    episode_title: str
    channel_name: str
    published_year: Optional[int] = None
    start_seconds: int
    end_seconds: int
    deep_link: str
    text: str

    @staticmethod
    def build_deep_link(video_id: str, start_seconds: int) -> str:
        return f"https://www.youtube.com/watch?v={video_id}&t={start_seconds}s"


# ============================================================================
# Agent — structured outputs
# ============================================================================

class QueryPlan(BaseModel):
    """Structured parse of the user's natural-language query."""
    semantic_query: str = Field(description="Core conceptual / vibe search string.")
    exact_keywords: list[str] = Field(
        default_factory=list,
        description="Specific quotes, proper nouns, or technical terms to hard-match.",
    )
    channel_filter: Optional[str] = Field(
        default=None,
        description="Optional speaker or channel/show name to filter on.",
    )
    year_filter: Optional[int] = Field(
        default=None,
        description="Optional publication-year filter.",
    )
    is_in_scope: bool = Field(
        description=(
            "False if the request is clearly not a podcast/talk-discovery question "
            "(e.g. code generation, live weather, arithmetic)."
        )
    )
    out_of_scope_reason: Optional[str] = None


class GraderOutput(BaseModel):
    """LLM-judge grade for a single retrieved chunk."""
    is_relevant: bool
    relevance_reason: str


class RewriteOutput(BaseModel):
    """Query rewrite proposal."""
    rewritten_query: str
    rationale: str


# ============================================================================
# Retrieval — scored candidates (passed to the UI inspector)
# ============================================================================

class ScoredChunk(BaseModel):
    """A chunk after hybrid search + reranking, with both scores preserved."""
    chunk: TranscriptChunk
    rrf_score: float
    rerank_score: Optional[float] = None
    grade: Optional[GraderOutput] = None


# ============================================================================
# Final product UI output
# ============================================================================

RelevanceBadge = Literal[
    "Exact Quote Match",
    "Conceptual Deep-Dive",
    "Supporting Context",
]


class ClipCard(BaseModel):
    """A single recommended clip rendered as a product card in the UI."""
    episode_title: str
    channel_name: str
    timestamp_formatted: str = Field(description="Human-readable timestamp, e.g. '24:15'.")
    deep_link: str
    why_it_matches: str = Field(description="One sentence explaining why this clip fits.")
    exact_quote: str = Field(description="Verbatim grounded excerpt from the transcript.")
    relevance_badge: RelevanceBadge


class DiscoveryResponse(BaseModel):
    """Structured output of the synthesize node and the final API response payload."""
    executive_summary: str
    recommended_clips: list[ClipCard]


# ============================================================================
# API-level response envelopes (includes agent trace for the UI sidebar)
# ============================================================================

class TraceStep(BaseModel):
    """A single step in the live agent trace streamed to the UI."""
    step: str
    detail: str
    data: Optional[dict] = None


class CandidateInspectorRow(BaseModel):
    """Row of the pre-rerank vs cross-encoder inspector table."""
    episode_title: str
    channel_name: str
    timestamp_formatted: str
    deep_link: str
    rrf_score: float
    rerank_score: Optional[float] = None
    passed_grade: Optional[bool] = None


class APIResponse(BaseModel):
    """The full /discover response: product payload + engineering X-ray."""
    status: Literal["ok", "abstained"]
    response: DiscoveryResponse
    trace: list[TraceStep]
    candidates: list[CandidateInspectorRow]
    query_plan: Optional[QueryPlan] = None
    retries: int = 0
