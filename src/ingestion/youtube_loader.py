"""Fetch public YouTube transcripts with timestamps + metadata.

Primary path:  youtube-transcript-api (free, no API key).
Fallback:      Hugging Face podcast datasets (network-less in CI).

Transcripts are cached to `data/transcripts/{video_id}.json` so re-running the
indexer is instant.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import TRANSCRIPTS_DIR
from src.schemas import RawCaption, VideoMetadata

logger = logging.getLogger(__name__)


class TranscriptUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_seed_videos(seed_path: Path) -> list[VideoMetadata]:
    """Parse `data/seed_videos.json` into VideoMetadata records."""
    with open(seed_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [VideoMetadata(**v) for v in raw]


def cached_transcript_path(video_id: str) -> Path:
    return TRANSCRIPTS_DIR / f"{video_id}.json"


def load_cached(video_id: str) -> Optional[list[RawCaption]]:
    p = cached_transcript_path(video_id)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [RawCaption(**c) for c in raw]


def save_cached(video_id: str, captions: list[RawCaption]) -> None:
    p = cached_transcript_path(video_id)
    with open(p, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in captions], f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# YouTube loader
# ---------------------------------------------------------------------------

@retry(
    reraise=True,
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1.5, min=2, max=30),
)
def _fetch_youtube(video_id: str) -> list[RawCaption]:
    """Low-level call wrapped in retry/backoff for rate-limits & transient errors."""
    # Lazy import so the module still loads when the lib isn't installed yet.
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (
        NoTranscriptFound,
        TranscriptsDisabled,
        VideoUnavailable,
    )

    langs = ["en", "en-US", "en-GB"]
    try:
        # v1.x API (instance-based).
        if hasattr(YouTubeTranscriptApi, "fetch"):
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=langs)
            snippets = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)
        else:
            # v0.6.x API (classmethod returns list of dicts).
            snippets = YouTubeTranscriptApi.get_transcript(video_id, languages=langs)
    except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable) as e:
        raise TranscriptUnavailable(str(e)) from e

    return [
        RawCaption(text=s["text"], start=float(s["start"]), duration=float(s.get("duration", 0.0)))
        for s in snippets
        if s.get("text", "").strip()
    ]


def fetch_transcript(
    video_id: str,
    *,
    use_cache: bool = True,
    sleep_between: float = 0.0,
) -> list[RawCaption]:
    """Fetch a transcript (cached-first)."""
    if use_cache:
        cached = load_cached(video_id)
        if cached is not None:
            logger.info("cache hit: %s (%d captions)", video_id, len(cached))
            return cached

    logger.info("fetching transcript from YouTube: %s", video_id)
    captions = _fetch_youtube(video_id)
    save_cached(video_id, captions)
    if sleep_between:
        time.sleep(sleep_between)
    return captions


# ---------------------------------------------------------------------------
# Hugging Face fallback
# ---------------------------------------------------------------------------

def fetch_hf_podcast_dataset(
    dataset_name: str = "MongoDB/subset_arxiv_papers_with_embeddings",
    *,
    limit: int = 10,
) -> list[tuple[VideoMetadata, list[RawCaption]]]:
    """Fallback — load a HuggingFace podcast-style dataset when YouTube is blocked.

    The default dataset name is only a safe placeholder; override via CLI to
    e.g. `huggingface/transcripts-podcast` or similar. Transcripts are
    synthesised into fake 10-second caption windows for chunking.
    """
    from datasets import load_dataset  # lazy import

    ds = load_dataset(dataset_name, split="train", streaming=True)
    out: list[tuple[VideoMetadata, list[RawCaption]]] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        text: str = row.get("text") or row.get("transcript") or ""
        if not text.strip():
            continue
        words = text.split()
        captions: list[RawCaption] = []
        t = 0.0
        step = 20  # words per fake caption
        for j in range(0, len(words), step):
            seg = " ".join(words[j : j + step])
            captions.append(RawCaption(text=seg, start=t, duration=10.0))
            t += 10.0
        meta = VideoMetadata(
            video_id=f"hf_{dataset_name.replace('/', '_')}_{i}",
            episode_title=(row.get("title") or f"HF Item {i}")[:120],
            channel_name=dataset_name,
            url="https://huggingface.co/datasets/" + dataset_name,
        )
        out.append((meta, captions))
    return out
