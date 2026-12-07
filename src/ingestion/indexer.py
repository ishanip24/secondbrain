"""Embed + index transcript chunks into Qdrant with dense & sparse vectors.

Uses a named-vectors collection:
  - "dense":  OpenAI text-embedding-3-small (1536 dims, cosine)
  - "bm25":   FastEmbed Qdrant/bm25 sparse vectors

This mirror layout lets us run Qdrant's `Prefetch + FusionQuery(RRF)` hybrid
search in `src/retrieval/hybrid_search.py`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Iterable, Protocol

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from src.config import PROJECT_ROOT, get_settings
from src.ingestion.chunker import chunk_captions
from src.ingestion.youtube_loader import (
    TranscriptUnavailable,
    fetch_transcript,
    load_seed_videos,
)
from src.schemas import TranscriptChunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding provider interface (so we can swap OpenAI -> BGE easily)
# ---------------------------------------------------------------------------

class EmbeddingProvider(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbeddingProvider:
    def __init__(self, model: str, dim: int, api_key: str) -> None:
        from openai import OpenAI  # lazy import
        self._client = OpenAI(api_key=api_key)
        self.name = model
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Batch within OpenAI's single-request limits (we chunk at the caller).
        resp = self._client.embeddings.create(model=self.name, input=texts)
        return [d.embedding for d in resp.data]


# ---------------------------------------------------------------------------
# Sparse (BM25 via FastEmbed)
# ---------------------------------------------------------------------------

class BM25Encoder:
    def __init__(self, model_name: str) -> None:
        from fastembed import SparseTextEmbedding  # lazy
        self.name = model_name
        self._model = SparseTextEmbedding(model_name=model_name)

    def encode(self, texts: list[str]) -> list[models.SparseVector]:
        out: list[models.SparseVector] = []
        for emb in self._model.embed(texts):
            out.append(
                models.SparseVector(
                    indices=emb.indices.tolist(),
                    values=emb.values.tolist(),
                )
            )
        return out


# ---------------------------------------------------------------------------
# Qdrant collection management
# ---------------------------------------------------------------------------

def _ensure_collection(client: QdrantClient, name: str, dense_dim: int) -> None:
    if client.collection_exists(name):
        return
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": models.VectorParams(size=dense_dim, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

    # Payload indexes for filterable metadata
    for field, schema in [
        ("channel_name", models.PayloadSchemaType.KEYWORD),
        ("video_id", models.PayloadSchemaType.KEYWORD),
        ("published_year", models.PayloadSchemaType.INTEGER),
    ]:
        try:
            client.create_payload_index(
                collection_name=name, field_name=field, field_schema=schema
            )
        except Exception as e:  # noqa: BLE001  — idempotent create
            logger.debug("payload index already exists for %s: %s", field, e)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def batched(it: list, size: int) -> Iterable[list]:
    for i in range(0, len(it), size):
        yield it[i : i + size]


def index_chunks(
    chunks: list[TranscriptChunk],
    *,
    client: QdrantClient | None = None,
    embedder: EmbeddingProvider | None = None,
    sparse_encoder: BM25Encoder | None = None,
    batch_size: int = 64,
) -> int:
    """Embed and upsert chunks. Returns the number of points written."""
    s = get_settings()

    client = client or QdrantClient(url=s.qdrant_url)
    embedder = embedder or OpenAIEmbeddingProvider(
        model=s.embedding_model, dim=s.embedding_dim, api_key=s.openai_api_key
    )
    sparse_encoder = sparse_encoder or BM25Encoder(s.sparse_model)

    _ensure_collection(client, s.qdrant_collection, embedder.dim)

    total = 0
    for batch in tqdm(list(batched(chunks, batch_size)), desc="indexing", unit="batch"):
        texts = [c.text for c in batch]
        dense_vecs = embedder.embed(texts)
        sparse_vecs = sparse_encoder.encode(texts)

        points = []
        for chunk, dense, sparse in zip(batch, dense_vecs, sparse_vecs):
            # Stable UUIDv5 so re-indexing the same chunk upserts in place
            # (Python's built-in hash() is randomised per-process -> unsafe).
            point_id = str(
                uuid.UUID(hashlib.md5(chunk.chunk_id.encode("utf-8")).hexdigest())
            )
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"dense": dense, "bm25": sparse},
                    payload=chunk.model_dump(),
                )
            )
        client.upsert(collection_name=s.qdrant_collection, points=points, wait=True)
        total += len(points)

    logger.info("indexed %d chunks into %s", total, s.qdrant_collection)
    return total


# ---------------------------------------------------------------------------
# Script entrypoint:  `python -m src.ingestion.indexer`
# ---------------------------------------------------------------------------

def _run_full_pipeline(seed_path: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s  %(message)s")
    videos = load_seed_videos(seed_path)
    logger.info("loaded %d seed videos", len(videos))

    all_chunks: list[TranscriptChunk] = []
    failures: list[dict] = []
    for v in videos:
        try:
            caps = fetch_transcript(v.video_id, sleep_between=0.5)
        except TranscriptUnavailable as e:
            logger.warning("skip %s: %s", v.video_id, e)
            failures.append({"video_id": v.video_id, "reason": str(e)})
            continue
        except Exception as e:  # noqa: BLE001
            logger.warning("error on %s: %s", v.video_id, e)
            failures.append({"video_id": v.video_id, "reason": repr(e)})
            continue
        chunks = chunk_captions(caps, v)
        logger.info("  -> %s: %d chunks", v.video_id, len(chunks))
        all_chunks.extend(chunks)

    if failures:
        with open(PROJECT_ROOT / "data" / "ingestion_failures.json", "w") as f:
            json.dump(failures, f, indent=2)

    if not all_chunks:
        logger.error(
            "no chunks produced. YouTube may be rate-limiting. "
            "Re-run later or use the Hugging Face fallback (see youtube_loader.fetch_hf_podcast_dataset)."
        )
        return

    count = index_chunks(all_chunks)
    logger.info("done. %d chunks indexed.", count)


if __name__ == "__main__":
    _run_full_pipeline(PROJECT_ROOT / "data" / "seed_videos.json")
