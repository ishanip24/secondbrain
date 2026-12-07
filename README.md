# 🧠 SecondBrain

**Perplexity for podcasts & tech talks.** A timestamped semantic + quote
discovery engine over real public YouTube transcripts, with a **Corrective-RAG
(CRAG) LangGraph agent**, hybrid retrieval, cross-encoder reranking, and
live Arize Phoenix observability — all behind a clean Streamlit product UI.

---

## Architecture

```
          ┌──────────────────────────────────────────────────────────────┐
          │                      Streamlit UI (ui/app.py)                │
          │  Main canvas: clip cards • chips • "▶ Watch at 24:15"        │
          │  Sidebar  : live CRAG trace + RRF vs Cross-encoder inspector │
          └───────────────────────────┬──────────────────────────────────┘
                                      │  POST /discover[/stream] (SSE)
                                      ▼
          ┌──────────────────────────────────────────────────────────────┐
          │                    FastAPI  (src/api/main.py)                │
          └───────────────────────────┬──────────────────────────────────┘
                                      ▼
                     ┌────────── LangGraph CRAG ──────────┐
                     │ parse_query (gpt-4o-mini, parsed)  │
                     │        │                           │
                     │  is_in_scope? ─ no ─► abstain      │
                     │        │ yes                       │
                     │        ▼                           │
                     │  retrieve (hybrid RRF + rerank)    │
                     │        ▼                           │
                     │  grade_documents (parallel judge)  │
                     │        │                           │
                     │ relevant≥2 ─► synthesize (gpt-4o)  │
                     │ <2 & retries<2 ─► rewrite ─► retrieve
                     │ <2 & retries≥2 ─► abstain          │
                     └────────────┬───────────────────────┘
                                  │
         ┌────────────────────────┴────────────────────────┐
         ▼                                                 ▼
 ┌─────────────────┐                             ┌──────────────────┐
 │  Qdrant (hybrid)│ ◄── index_chunks ───────────│ Ingestion        │
 │  dense + BM25   │                             │  youtube_loader  │
 │  named vectors  │                             │  chunker (60s/15s│
 │  + payload idx  │                             │  overlap, times) │
 └─────────────────┘                             └──────────────────┘

 (Spans from OpenAI + LangChain stream to Arize Phoenix @ localhost:6006)
```

Key design points (the four senior patterns being demoed):

| # | Pattern | Where it lives |
|---|---|---|
| 1 | Timestamp-preserving semantic chunking | `src/ingestion/chunker.py` (sliding 60s / 15s overlap, sentence-boundary aware, exact `start_seconds` / `end_seconds` / `deep_link`) |
| 2 | Hybrid search + cross-encoder reranking | `src/retrieval/hybrid_search.py` (Qdrant `Prefetch` + `FusionQuery(RRF)` across `dense` + `bm25` named vectors) and `src/retrieval/reranker.py` (`BAAI/bge-reranker-v2-m3`) |
| 3 | Corrective-RAG state machine | `src/agent/{state,nodes,graph}.py` (parse → retrieve → parallel-grade → rewrite ≤ 2× → synthesize / abstain) |
| 4 | Automated eval + live observability | `src/evals/run_eval.py` (Naive Vector vs Hybrid+Rerank vs CRAG) and Phoenix @ `http://localhost:6006` |

---

## Tech stack

- **Python 3.11+**, **Pydantic v2** everywhere (strict state + structured LLM outputs)
- **LangGraph** for the CRAG state machine
- **Qdrant** for dense + sparse hybrid search
- **FastEmbed** (`Qdrant/bm25`) for sparse vectors
- **OpenAI** `text-embedding-3-small` (abstracted behind `EmbeddingProvider`
  so you can swap in `BAAI/bge-m3`)
- **sentence-transformers** cross-encoder `BAAI/bge-reranker-v2-m3`
- **OpenAI** `gpt-4o-mini` (parse / grade / rewrite) and `gpt-4o` (synthesize),
  using **native Pydantic `.parse()`** structured outputs
- **FastAPI + sse-starlette** for live streaming
- **Streamlit** for the product UI
- **Arize Phoenix** + `openinference-instrumentation-{langchain,openai}` for traces

---

## Project layout

```
secondbrain/
├── docker-compose.yml          # Qdrant + Phoenix
├── pyproject.toml
├── .env.example
├── data/
│   ├── seed_videos.json        # 25 curated real talks
│   ├── transcripts/            # cached raw transcripts
│   └── golden_dataset.json     # 30 ground-truth queries
├── src/
│   ├── config.py               # Pydantic Settings
│   ├── schemas.py              # TranscriptChunk, QueryPlan, GraderOutput,
│   │                           # DiscoveryResponse, ClipCard, APIResponse
│   ├── ingestion/
│   │   ├── youtube_loader.py   # youtube-transcript-api + HF fallback
│   │   ├── chunker.py          # 60s/15s sliding chunks, sentence-aware
│   │   └── indexer.py          # OpenAI + BM25 -> Qdrant (named vectors)
│   ├── retrieval/
│   │   ├── hybrid_search.py    # Prefetch + RRF with payload filters
│   │   └── reranker.py         # bge-reranker-v2-m3
│   ├── agent/
│   │   ├── state.py
│   │   ├── nodes.py            # parse / retrieve / grade / rewrite /
│   │   │                       # synthesize / abstain
│   │   └── graph.py            # compiled LangGraph
│   ├── api/main.py             # /discover and /discover/stream (SSE)
│   └── evals/run_eval.py       # naive_vector vs hybrid_rerank vs crag
└── ui/app.py                   # Streamlit product UI + "AI Engineering X-Ray"
```

---

## 🚀 Test It Out (~5 minutes)

### 1. Boot infra

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY

docker compose up -d        # starts Qdrant @ :6333 and Phoenix @ :6006
```

### 2. Install

Pick one. `uv` is recommended for speed:

```bash
uv venv && source .venv/bin/activate
uv pip install -e .

# or with pip
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 3. Ingest ~25 real tech-talk transcripts

```bash
python -m src.ingestion.indexer
```

This fetches captions via `youtube-transcript-api`, caches them to
`data/transcripts/`, and upserts dense + BM25 vectors into Qdrant. If YouTube
rate-limits you, re-run — cached transcripts are picked up automatically, and
`youtube_loader.fetch_hf_podcast_dataset()` is available as a fallback.

### 4. Start the API

```bash
uvicorn src.api.main:app --reload --port 8000
```

- `GET  /health`
- `POST /discover`            → `APIResponse` (sync)
- `POST /discover/stream`     → text/event-stream (one SSE per node tick)

Visit Phoenix at <http://localhost:6006> to watch live LLM + retriever spans.

### 5. Start the product UI

```bash
streamlit run ui/app.py
```

Click any demo chip, or try one of these:

- *Exact Quote:* `"Find the exact moment Andrej Karpathy talks about tokenization being at the root of LLM weirdness"`
- *Abstract Vibe:* `"Conversations about why great engineering teams move fast without heavy bureaucracy"`
- *Multi-Hop / Filtered:* `"How do transformers handle memory bottlenecks during inference?"`
- *Guardrail Test:* `"What did they say about the 2026 World Cup final?"` — watch the agent **abstain**.

### 6. Run the benchmark

```bash
python -m src.evals.run_eval
# writes data/eval_report.json and prints a pretty Rich table:
```

Example shape (your numbers will vary based on which transcripts were
available at ingest time):

| Strategy | n | Hit@5 | Window-Hit@5 | MRR@5 | Abstain-Acc |
|---|---:|---:|---:|---:|---:|
| naive_vector   | 27 | 0.63 | 0.52 | 0.44 | — |
| hybrid_rerank  | 27 | 0.81 | 0.74 | 0.69 | — |
| crag           | 27 | **0.89** | **0.81** | **0.76** | **1.00** |

---

## Notes

- **Transcripts can be rate-limited** by YouTube. The loader retries with
  exponential backoff and caches aggressively. If you're blocked, use the
  `fetch_hf_podcast_dataset` fallback and then call `index_chunks` directly.
- **Embedding provider is pluggable.** `OpenAIEmbeddingProvider` implements
  the `EmbeddingProvider` Protocol; add a BGE one and swap in `indexer.py` and
  `hybrid_search.py` — no other changes required.
- **Phoenix is optional.** If the collector isn't running, tracing silently
  degrades; everything else keeps working.
- **CRAG abstains cleanly.** Out-of-scope (`is_in_scope=False`) short-circuits
  to `abstain`; in-scope-but-no-hits retries up to `MAX_RETRIES=2` rewrites
  before abstaining with a helpful explanation.
