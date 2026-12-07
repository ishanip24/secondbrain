"""Timestamp-aware sliding-window chunker.

Merges raw caption lines (which are typically 1–5 seconds long) into coherent
~60-second chunks with ~15-second overlap, preserving exact start/end second
boundaries. Boundaries are allowed to extend slightly past the target length to
avoid cutting mid-sentence.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

from src.config import get_settings
from src.schemas import RawCaption, TranscriptChunk, VideoMetadata


_SENTENCE_ENDERS = (".", "?", "!")


def _clean(text: str) -> str:
    return " ".join(text.replace("\n", " ").split())


def _stable_id(video_id: str, start: int, end: int) -> str:
    digest = hashlib.sha1(f"{video_id}:{start}:{end}".encode("utf-8")).hexdigest()
    return f"{video_id}_{start}_{end}_{digest[:8]}"


def chunk_captions(
    captions: list[RawCaption],
    metadata: VideoMetadata,
    *,
    target_seconds: int | None = None,
    overlap_seconds: int | None = None,
) -> list[TranscriptChunk]:
    """Sliding-window merge into timestamped chunks."""
    settings = get_settings()
    target = target_seconds or settings.target_chunk_seconds
    overlap = overlap_seconds or settings.overlap_seconds

    if not captions:
        return []

    # Sort defensively; most sources are already ordered.
    cap = sorted(captions, key=lambda c: c.start)

    chunks: list[TranscriptChunk] = []
    i = 0
    n = len(cap)
    while i < n:
        window_start = cap[i].start
        window_end = window_start
        pieces: list[str] = []
        j = i
        while j < n:
            c = cap[j]
            c_end = c.start + max(c.duration, 0.0)
            # Always include at least one caption. Then stop when we've hit the
            # target length and we're at a sentence boundary, OR when we're
            # well past the target.
            pieces.append(c.text)
            window_end = c_end
            elapsed = window_end - window_start
            if elapsed >= target:
                last_text = c.text.rstrip()
                at_sentence_end = last_text.endswith(_SENTENCE_ENDERS)
                if at_sentence_end or elapsed >= target * 1.4:
                    j += 1
                    break
            j += 1

        start_s = int(window_start)
        end_s = max(int(window_end), start_s + 1)
        text = _clean(" ".join(pieces))
        if text:
            chunks.append(
                TranscriptChunk(
                    chunk_id=_stable_id(metadata.video_id, start_s, end_s),
                    video_id=metadata.video_id,
                    episode_title=metadata.episode_title,
                    channel_name=metadata.channel_name,
                    published_year=metadata.published_year,
                    start_seconds=start_s,
                    end_seconds=end_s,
                    deep_link=TranscriptChunk.build_deep_link(metadata.video_id, start_s),
                    text=text,
                )
            )

        if j >= n:
            break

        # Slide back by `overlap` seconds for continuity.
        target_restart_time = window_end - overlap
        k = j
        while k > i and cap[k - 1].start > target_restart_time:
            k -= 1
        i = max(k, i + 1)

    return chunks


def chunk_many(
    pairs: Iterable[tuple[VideoMetadata, list[RawCaption]]],
) -> list[TranscriptChunk]:
    out: list[TranscriptChunk] = []
    for meta, caps in pairs:
        out.extend(chunk_captions(caps, meta))
    return out
