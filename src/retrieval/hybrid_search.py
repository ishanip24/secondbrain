"""Hybrid retrieval: Qdrant Prefetch + Reciprocal Rank Fusion (RRF).

Combines:
  - dense vector search (OpenAI text-embedding-3-small)
  - sparse BM25 search  (FastEmbed Qdrant/bm25)

With optional payload filtering on `channel_name` and `published_year`.
"""
from __future__ import annotations

import logging
from typing import Optional

from qdrant_client import QdrantClient, models

from src.config import get_settings
from src.ingestion.indexer import BM25Encoder, OpenAIEmbeddingProvider
from src.schemas import ScoredChunk, TranscriptChunk

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        embedder: Optional[OpenAIEmbeddingProvider] = None,
        sparse_encoder: Optional[BM25Encoder] = None,
    ) -> None:
        s = get_settings()
        self.settings = s
        self.client = client or QdrantClient(url=s.qdrant_url)
        self.embedder = embedder or OpenAIEmbeddingProvider(
            model=s.embedding_model, dim=s.embedding_dim, api_key=s.openai_api_key
        )
        self.sparse_encoder = sparse_encoder or BM25Encoder(s.sparse_model)

    # -- Dense-only path (used by evals as the "naive" baseline) --------
    def dense_only(
        self, query: str, *, top_k: Optional[int] = None,
    ) -> list[ScoredChunk]:
        s = self.settings
        top_k = top_k or s.top_k_retrieve
        [dense_vec] = self.embedder.embed([query])
        hits = self.client.query_points(
            collection_name=s.qdrant_collection,
            query=dense_vec,
            using="dense",
            limit=top_k,
            with_payload=True,
        ).points
        return [self._to_scored(h) for h in hits]

    # -- Full hybrid with RRF fusion -----------------------------------
    def search(
        self,
        query: str,
        *,
        channel_filter: Optional[str] = None,
        year_filter: Optional[int] = None,
        extra_keywords: Optional[list[str]] = None,
        top_k: Optional[int] = None,
    ) -> list[ScoredChunk]:
        s = self.settings
        top_k = top_k or s.top_k_retrieve

        # Append exact keywords to the sparse query text — boosts BM25 recall
        # for proper nouns & direct quotes without diluting dense semantics.
        sparse_text = query
        if extra_keywords:
            sparse_text = query + " " + " ".join(extra_keywords)

        [dense_vec] = self.embedder.embed([query])
        [sparse_vec] = self.sparse_encoder.encode([sparse_text])

        qfilter = _build_filter(channel_filter, year_filter)

        hits = self.client.query_points(
            collection_name=s.qdrant_collection,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=top_k * 2,
                    filter=qfilter,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using="bm25",
                    limit=top_k * 2,
                    filter=qfilter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        ).points

        return [self._to_scored(h) for h in hits]

    @staticmethod
    def _to_scored(hit) -> ScoredChunk:
        payload = hit.payload or {}
        chunk = TranscriptChunk(**payload)
        return ScoredChunk(chunk=chunk, rrf_score=float(hit.score))


def _build_filter(
    channel: Optional[str], year: Optional[int]
) -> Optional[models.Filter]:
    musts = []
    if channel:
        musts.append(
            models.FieldCondition(key="channel_name", match=models.MatchValue(value=channel))
        )
    if year:
        musts.append(
            models.FieldCondition(key="published_year", match=models.MatchValue(value=year))
        )
    if not musts:
        return None
    return models.Filter(must=musts)
