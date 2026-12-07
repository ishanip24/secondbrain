"""LangGraph nodes for the Corrective-RAG agent.

Each node is a pure `AgentState -> dict` transformation and emits a `TraceStep`
to `state["trace"]` so the UI sidebar can render the live execution timeline.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from openai import AsyncOpenAI, OpenAI

from src.agent.state import AgentState
from src.config import get_settings
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.reranker import rerank
from src.schemas import (
    ClipCard,
    DiscoveryResponse,
    GraderOutput,
    QueryPlan,
    RewriteOutput,
    ScoredChunk,
    TraceStep,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared singletons (cheap to reuse across requests)
# ---------------------------------------------------------------------------

_settings = get_settings()
_sync_client = OpenAI(api_key=_settings.openai_api_key)
_async_client = AsyncOpenAI(api_key=_settings.openai_api_key)
_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def _trace(state: AgentState, step: str, detail: str, data: dict | None = None) -> list[TraceStep]:
    existing = list(state.get("trace", []))
    existing.append(TraceStep(step=step, detail=detail, data=data))
    return existing


def _fmt_ts(seconds: int) -> str:
    m, s = divmod(int(seconds), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


# ---------------------------------------------------------------------------
# Node: parse_query
# ---------------------------------------------------------------------------

PARSE_SYSTEM = """You turn natural-language questions about podcasts, tech talks, and
YouTube videos into a strict JSON QueryPlan for a semantic+keyword search engine.

Rules:
- `semantic_query`: the conceptual/vibe search string — keep the user's intent intact.
- `exact_keywords`: proper nouns, verbatim quotes, technical terms. Empty list if none.
- `channel_filter`: a speaker or show name ONLY if the user clearly constrains to one
  (e.g., "Andrej Karpathy", "Lex Fridman", "Acquired").
- `year_filter`: an integer year if the user asks for a specific one, else null.
- `is_in_scope`: false for requests that aren't about discovering clips in a
  podcast/talk library (e.g., "write me a C++ compiler", "what's the weather",
  "what did they say about the 2026 World Cup final"). Fill `out_of_scope_reason`.
"""


def parse_query(state: AgentState) -> dict[str, Any]:
    user_query = state["user_query"]

    completion = _sync_client.beta.chat.completions.parse(
        model=_settings.llm_fast_model,
        temperature=0,
        messages=[
            {"role": "system", "content": PARSE_SYSTEM},
            {"role": "user", "content": user_query},
        ],
        response_format=QueryPlan,
    )
    plan: QueryPlan = completion.choices[0].message.parsed  # type: ignore[assignment]

    return {
        "query_plan": plan,
        "current_query": plan.semantic_query,
        "retries": 0,
        "trace": _trace(
            state,
            "parse_query",
            f"in_scope={plan.is_in_scope} | channel={plan.channel_filter} | year={plan.year_filter}",
            data=plan.model_dump(),
        ),
    }


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------

def retrieve(state: AgentState) -> dict[str, Any]:
    plan: QueryPlan = state["query_plan"]
    query = state["current_query"]

    retriever = _get_retriever()
    candidates = retriever.search(
        query,
        channel_filter=plan.channel_filter,
        year_filter=plan.year_filter,
        extra_keywords=plan.exact_keywords,
    )
    reranked = rerank(query, candidates)

    return {
        "candidates": reranked,
        "trace": _trace(
            state,
            "retrieve",
            f"hybrid+rerank returned {len(reranked)} candidates (from {len(candidates)} prefetched)",
            data={
                "top_ids": [c.chunk.chunk_id for c in reranked],
                "top_titles": [c.chunk.episode_title for c in reranked],
            },
        ),
    }


# ---------------------------------------------------------------------------
# Node: grade_documents (parallel LLM-judge)
# ---------------------------------------------------------------------------

GRADER_SYSTEM = """You judge whether a single transcript chunk is relevant to a user's
discovery query. Return strict JSON:
- `is_relevant`: true only if this chunk substantively addresses the query
  (not just topically adjacent).
- `relevance_reason`: one short sentence.
"""


async def _grade_one(query: str, chunk_text: str) -> GraderOutput:
    completion = await _async_client.beta.chat.completions.parse(
        model=_settings.llm_fast_model,
        temperature=0,
        messages=[
            {"role": "system", "content": GRADER_SYSTEM},
            {
                "role": "user",
                "content": f"User query: {query}\n\nTranscript chunk:\n{chunk_text}",
            },
        ],
        response_format=GraderOutput,
    )
    return completion.choices[0].message.parsed  # type: ignore[return-value]


def grade_documents(state: AgentState) -> dict[str, Any]:
    query = state["current_query"]
    candidates: list[ScoredChunk] = state["candidates"]

    async def _run() -> list[GraderOutput]:
        return await asyncio.gather(
            *(_grade_one(query, c.chunk.text) for c in candidates)
        )

    grades = asyncio.run(_run())
    for c, g in zip(candidates, grades):
        c.grade = g

    relevant = [c for c in candidates if c.grade and c.grade.is_relevant]
    return {
        "candidates": candidates,
        "graded": relevant,
        "trace": _trace(
            state,
            "grade_documents",
            f"{len(relevant)}/{len(candidates)} chunks passed the relevance grader",
            data={"relevant_ids": [c.chunk.chunk_id for c in relevant]},
        ),
    }


# ---------------------------------------------------------------------------
# Conditional edge
# ---------------------------------------------------------------------------

def route_after_grading(state: AgentState) -> str:
    relevant = state.get("graded", [])
    retries = state.get("retries", 0)
    if len(relevant) >= _settings.min_relevant_chunks:
        return "synthesize"
    if retries < _settings.max_retries:
        return "rewrite_query"
    return "abstain"


# ---------------------------------------------------------------------------
# Node: rewrite_query
# ---------------------------------------------------------------------------

REWRITE_SYSTEM = """You rewrite an underperforming podcast-search query to improve
retrieval. Translate colloquial/vibe phrasing into domain terminology, broaden
when too narrow, or narrow when too broad.

Rules:
- Preserve the user's core intent.
- Prefer concrete technical/domain vocabulary over abstract words.
- Return strict JSON with `rewritten_query` and a short `rationale`.
"""


def rewrite_query(state: AgentState) -> dict[str, Any]:
    original = state["user_query"]
    current = state["current_query"]
    retries = state.get("retries", 0) + 1

    completion = _sync_client.beta.chat.completions.parse(
        model=_settings.llm_fast_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Original user question: {original}\n"
                    f"Last tried query: {current}\n"
                    f"Attempt #: {retries}\n"
                    "Rewrite the query so it finds better transcript matches."
                ),
            },
        ],
        response_format=RewriteOutput,
    )
    rewrite: RewriteOutput = completion.choices[0].message.parsed  # type: ignore[assignment]

    return {
        "current_query": rewrite.rewritten_query,
        "retries": retries,
        "trace": _trace(
            state,
            "rewrite_query",
            f"attempt #{retries}: '{rewrite.rewritten_query}'",
            data=rewrite.model_dump(),
        ),
    }


# ---------------------------------------------------------------------------
# Node: synthesize
# ---------------------------------------------------------------------------

SYNTH_SYSTEM = """You are SecondBrain, an expert podcast / tech-talk discovery assistant.

You will receive a user's question and 2–5 graded transcript chunks that each
include: `episode_title`, `channel_name`, `start_seconds`, `end_seconds`,
`deep_link`, and `text`.

Return a DiscoveryResponse with:
- `executive_summary`: 2–4 sentences synthesising an answer across the clips. Be
  concrete and grounded; name speakers/channels where helpful. Do NOT invent
  details not present in the provided transcripts.
- `recommended_clips`: for EACH clip you reference, return a ClipCard with:
    - `episode_title`, `channel_name` copied from the chunk
    - `timestamp_formatted` (MM:SS or H:MM:SS) derived from `start_seconds`
    - `deep_link` copied from the chunk
    - `why_it_matches`: one sentence tying this clip to the user's question
    - `exact_quote`: a verbatim ≤ 2-sentence excerpt lifted DIRECTLY from the
      chunk's `text` (no paraphrasing — this is grounded evidence)
    - `relevance_badge`: one of "Exact Quote Match", "Conceptual Deep-Dive",
      or "Supporting Context"

Order clips strongest-match first. Prefer 3 strong clips over 5 weak ones.
"""


def _format_chunk_for_prompt(c: ScoredChunk) -> str:
    return (
        f"--- CLIP ---\n"
        f"episode_title: {c.chunk.episode_title}\n"
        f"channel_name: {c.chunk.channel_name}\n"
        f"start_seconds: {c.chunk.start_seconds}\n"
        f"end_seconds: {c.chunk.end_seconds}\n"
        f"timestamp_formatted: {_fmt_ts(c.chunk.start_seconds)}\n"
        f"deep_link: {c.chunk.deep_link}\n"
        f"text: {c.chunk.text}\n"
    )


def synthesize(state: AgentState) -> dict[str, Any]:
    user_query = state["user_query"]
    graded: list[ScoredChunk] = state.get("graded") or state.get("candidates", [])
    graded = graded[: _settings.top_k_rerank]

    joined = "\n\n".join(_format_chunk_for_prompt(c) for c in graded)
    user_msg = f"User question: {user_query}\n\nCandidate clips:\n{joined}"

    completion = _sync_client.beta.chat.completions.parse(
        model=_settings.llm_synth_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYNTH_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        response_format=DiscoveryResponse,
    )
    response: DiscoveryResponse = completion.choices[0].message.parsed  # type: ignore[assignment]

    # Defensive: ensure each returned clip has a valid timestamp_formatted
    # (model occasionally outputs odd strings). Replace with our formatter
    # when we can match the deep_link back to a chunk.
    by_link = {c.chunk.deep_link: c.chunk for c in graded}
    cleaned: list[ClipCard] = []
    for card in response.recommended_clips:
        chunk = by_link.get(card.deep_link)
        if chunk:
            card.timestamp_formatted = _fmt_ts(chunk.start_seconds)
        cleaned.append(card)
    response = DiscoveryResponse(
        executive_summary=response.executive_summary,
        recommended_clips=cleaned,
    )

    return {
        "response": response,
        "abstained": False,
        "trace": _trace(
            state,
            "synthesize",
            f"produced {len(response.recommended_clips)} clip cards",
        ),
    }


# ---------------------------------------------------------------------------
# Node: abstain
# ---------------------------------------------------------------------------

def abstain(state: AgentState) -> dict[str, Any]:
    plan: QueryPlan | None = state.get("query_plan")
    retries = state.get("retries", 0)

    if plan and not plan.is_in_scope:
        summary = (
            "This question is outside SecondBrain's scope — it's not a podcast/talk "
            "discovery query. "
            f"{plan.out_of_scope_reason or ''}"
        ).strip()
    else:
        summary = (
            "None of the indexed episodes appear to cover this topic. "
            f"The agent attempted {retries + 1} search variations and the top "
            "candidates didn't pass the relevance grader. Try broadening the "
            "question or indexing more sources."
        )

    response = DiscoveryResponse(executive_summary=summary, recommended_clips=[])
    return {
        "response": response,
        "abstained": True,
        "trace": _trace(state, "abstain", summary),
    }
