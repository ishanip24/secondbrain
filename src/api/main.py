"""FastAPI entrypoint.

Endpoints
---------
GET  /health
POST /discover              -> full APIResponse (sync)
POST /discover/stream       -> text/event-stream; one SSE event per node tick,
                               final event is `event: result` with the full APIResponse
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from src.agent.graph import get_compiled_graph
from src.agent.state import AgentState
from src.schemas import (
    APIResponse,
    CandidateInspectorRow,
    DiscoveryResponse,
    ScoredChunk,
    TraceStep,
)

logger = logging.getLogger("secondbrain.api")


# ---------------------------------------------------------------------------
# Phoenix tracing — initialised once at startup, best-effort (never fatal)
# ---------------------------------------------------------------------------

def _init_phoenix() -> None:
    try:
        import phoenix as px  # noqa: F401
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from openinference.instrumentation.openai import OpenAIInstrumentor
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        from src.config import get_settings

        s = get_settings()
        resource = Resource.create({"service.name": s.phoenix_project_name})
        provider = TracerProvider(resource=resource)
        # Phoenix OTLP gRPC collector default: localhost:4317
        exporter = OTLPSpanExporter(endpoint="http://localhost:4317", insecure=True)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)

        OpenAIInstrumentor().instrument()
        LangChainInstrumentor().instrument()
        logger.info("Phoenix tracing initialised (project=%s)", s.phoenix_project_name)
    except Exception as e:  # noqa: BLE001
        logger.warning("Phoenix tracing disabled: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s  %(message)s")
    _init_phoenix()
    # Warm up the compiled graph so the first request isn't slow.
    get_compiled_graph()
    yield


app = FastAPI(title="SecondBrain", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DiscoverRequest(BaseModel):
    query: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_ts(seconds: int) -> str:
    m, s = divmod(int(seconds), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _candidates_table(candidates: list[ScoredChunk]) -> list[CandidateInspectorRow]:
    rows: list[CandidateInspectorRow] = []
    for c in candidates:
        rows.append(
            CandidateInspectorRow(
                episode_title=c.chunk.episode_title,
                channel_name=c.chunk.channel_name,
                timestamp_formatted=_fmt_ts(c.chunk.start_seconds),
                deep_link=c.chunk.deep_link,
                rrf_score=c.rrf_score,
                rerank_score=c.rerank_score,
                passed_grade=(c.grade.is_relevant if c.grade else None),
            )
        )
    return rows


def _finalise(state: AgentState) -> APIResponse:
    response: DiscoveryResponse = state.get("response") or DiscoveryResponse(
        executive_summary="", recommended_clips=[]
    )
    trace_: list[TraceStep] = state.get("trace", [])
    candidates = state.get("candidates", [])
    return APIResponse(
        status="abstained" if state.get("abstained") else "ok",
        response=response,
        trace=trace_,
        candidates=_candidates_table(candidates),
        query_plan=state.get("query_plan"),
        retries=state.get("retries", 0),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/discover", response_model=APIResponse)
async def discover(req: DiscoverRequest) -> APIResponse:
    graph = get_compiled_graph()
    final_state: AgentState = await graph.ainvoke({"user_query": req.query, "trace": []})
    return _finalise(final_state)


@app.post("/discover/stream")
async def discover_stream(req: DiscoverRequest):
    graph = get_compiled_graph()

    async def _event_stream() -> AsyncGenerator[dict, None]:
        last_state: AgentState = {"user_query": req.query, "trace": []}
        trace_emitted = 0
        try:
            async for event in graph.astream(
                {"user_query": req.query, "trace": []},
                stream_mode="values",
            ):
                last_state = event  # type: ignore[assignment]
                trace: list[TraceStep] = last_state.get("trace", [])
                # Emit any new trace steps since the last tick.
                for step in trace[trace_emitted:]:
                    yield {
                        "event": "trace",
                        "data": json.dumps(step.model_dump()),
                    }
                trace_emitted = len(trace)

            final = _finalise(last_state)
            yield {"event": "result", "data": final.model_dump_json()}
        except Exception as e:  # noqa: BLE001
            logger.exception("stream error")
            yield {"event": "error", "data": json.dumps({"message": str(e)})}

    return EventSourceResponse(_event_stream())
