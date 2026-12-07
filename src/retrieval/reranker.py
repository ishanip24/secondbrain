"""Cross-encoder reranking with BAAI/bge-reranker-v2-m3.

The model is loaded once per process (lazy) and reused. Scores are attached to
each `ScoredChunk` so the UI inspector can show the pre-rerank RRF score and
the post-rerank cross-encoder score side by side.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

from src.config import get_settings
from src.schemas import ScoredChunk

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder  # lazy

    logger.info("loading cross-encoder: %s", model_name)
    return CrossEncoder(model_name, trust_remote_code=False)


def rerank(
    query: str,
    candidates: list[ScoredChunk],
    *,
    top_k: Optional[int] = None,
    model_name: Optional[str] = None,
) -> list[ScoredChunk]:
    """Score candidates with a cross-encoder and return the top-K."""
    s = get_settings()
    top_k = top_k or s.top_k_rerank
    model_name = model_name or s.reranker_model

    if not candidates:
        return []

    model = _get_cross_encoder(model_name)
    pairs = [(query, c.chunk.text) for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False, convert_to_numpy=True)

    for c, sc in zip(candidates, scores):
        c.rerank_score = float(sc)

    reranked = sorted(candidates, key=lambda x: x.rerank_score or 0.0, reverse=True)
    return reranked[:top_k]
