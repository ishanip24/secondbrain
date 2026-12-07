"""SecondBrain — Streamlit UI.

Dual-purpose:
  Main canvas  = clean product surface (demo chips + clip cards)
  Right drawer = "AI Engineering X-Ray" (live CRAG trace + reranker inspector)
"""
from __future__ import annotations

import json
import os
from typing import Optional

import httpx
import streamlit as st

API_URL = os.environ.get("SECONDBRAIN_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="SecondBrain",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_trace" not in st.session_state:
    st.session_state.last_trace = []
if "query" not in st.session_state:
    st.session_state.query = ""


# ---------------------------------------------------------------------------
# Header & demo chips
# ---------------------------------------------------------------------------

st.markdown(
    """
    # 🧠 SecondBrain
    #### Semantic & quote discovery for podcasts and tech talks.
    Search by abstract vibes, multi-hop concepts, or exact quotes — get back
    structured clip cards with clickable YouTube timestamps.
    """
)

DEMO_CHIPS = [
    ("Exact Quote", "Find the exact moment Andrej Karpathy talks about tokenization being at the root of LLM weirdness"),
    ("Abstract Vibe", "Conversations about why great engineering teams move fast without heavy bureaucracy"),
    ("Multi-Hop / Filtered", "How do transformers handle memory bottlenecks during inference?"),
    ("Guardrail Test", "What did they say about the 2026 World Cup final?"),
]

chip_cols = st.columns(len(DEMO_CHIPS))
for col, (label, q) in zip(chip_cols, DEMO_CHIPS):
    with col:
        if st.button(label, help=q, use_container_width=True):
            st.session_state.query = q


# ---------------------------------------------------------------------------
# Search bar
# ---------------------------------------------------------------------------

with st.form("search", clear_on_submit=False):
    q = st.text_input(
        "Ask SecondBrain",
        value=st.session_state.query,
        placeholder="e.g. 'The part where someone explains why RLHF is really about taste'",
    )
    stream = st.checkbox("Stream live reasoning", value=True)
    submitted = st.form_submit_button("Discover  🔎", use_container_width=True)


# ---------------------------------------------------------------------------
# Backend callers
# ---------------------------------------------------------------------------

def _discover_sync(query: str) -> Optional[dict]:
    try:
        r = httpx.post(f"{API_URL}/discover", json={"query": query}, timeout=120.0)
        r.raise_for_status()
        return r.json()
    except Exception as e:  # noqa: BLE001
        st.error(f"API error: {e}")
        return None


def _discover_stream(query: str, trace_slot, status_slot) -> Optional[dict]:
    result: Optional[dict] = None
    trace: list[dict] = []
    try:
        with httpx.stream(
            "POST",
            f"{API_URL}/discover/stream",
            json={"query": query},
            timeout=180.0,
        ) as resp:
            resp.raise_for_status()
            event: Optional[str] = None
            data_buf: list[str] = []
            for raw in resp.iter_lines():
                if not raw:
                    if event and data_buf:
                        data_str = "\n".join(data_buf)
                        try:
                            payload = json.loads(data_str)
                        except json.JSONDecodeError:
                            payload = {"raw": data_str}
                        if event == "trace":
                            trace.append(payload)
                            with trace_slot.container():
                                _render_trace(trace)
                            status_slot.info(f"▸ {payload.get('step')}  —  {payload.get('detail')}")
                        elif event == "result":
                            result = payload
                        elif event == "error":
                            st.error(payload.get("message", "unknown error"))
                    event, data_buf = None, []
                    continue
                if raw.startswith("event:"):
                    event = raw[len("event:"):].strip()
                elif raw.startswith("data:"):
                    data_buf.append(raw[len("data:"):].lstrip())
    except Exception as e:  # noqa: BLE001
        st.error(f"Stream error: {e}")
    st.session_state.last_trace = trace
    return result


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def _render_trace(trace: list[dict]) -> None:
    for step in trace:
        with st.container(border=True):
            st.markdown(f"**▸ {step.get('step')}**")
            st.caption(step.get("detail", ""))


def _render_clip_cards(response: dict) -> None:
    clips = response.get("recommended_clips", [])
    if not clips:
        st.info(response.get("executive_summary", "No clips returned."))
        return

    st.markdown("### Executive Summary")
    st.success(response.get("executive_summary", ""))

    st.markdown("### Recommended Clips")
    for clip in clips:
        with st.container(border=True):
            top = st.columns([3, 1])
            with top[0]:
                st.markdown(f"**{clip['episode_title']}**")
                st.caption(f"📺 {clip['channel_name']}  ·  🏷 {clip['relevance_badge']}")
            with top[1]:
                st.link_button(
                    f"▶ Watch at {clip['timestamp_formatted']}",
                    clip["deep_link"],
                    use_container_width=True,
                )
            st.markdown(f"> *{clip['exact_quote']}*")
            st.caption(f"💡 {clip['why_it_matches']}")


def _render_candidates_table(rows: list[dict]) -> None:
    if not rows:
        return
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "Episode": r["episode_title"][:55] + ("…" if len(r["episode_title"]) > 55 else ""),
                "Channel": r["channel_name"],
                "TS": r["timestamp_formatted"],
                "RRF": round(r["rrf_score"], 4),
                "Rerank": None if r.get("rerank_score") is None else round(r["rerank_score"], 4),
                "Graded": r.get("passed_grade"),
            }
            for r in rows
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Sidebar: engineering X-Ray (always visible)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🛠 AI Engineering X-Ray")
    st.caption("Live CRAG agent trace & reranker score inspector.")

    sidebar_status = st.empty()
    sidebar_trace_slot = st.empty()

    with st.expander("Candidate inspector (Pre-rerank vs Cross-encoder)", expanded=False):
        inspector_slot = st.empty()

    with st.expander("Raw query plan", expanded=False):
        plan_slot = st.empty()


# ---------------------------------------------------------------------------
# Main area: run the query
# ---------------------------------------------------------------------------

main_area = st.container()

if submitted and q.strip():
    st.session_state.query = q
    with main_area:
        with st.status("Running CRAG agent…", expanded=False) as status:
            if stream:
                data = _discover_stream(q, sidebar_trace_slot, sidebar_status)
            else:
                data = _discover_sync(q)
                if data:
                    st.session_state.last_trace = data.get("trace", [])
                    with sidebar_trace_slot.container():
                        _render_trace(st.session_state.last_trace)
            status.update(label="Done", state="complete")
        st.session_state.last_result = data

# Render whatever we have
if st.session_state.last_result:
    data = st.session_state.last_result
    with main_area:
        if data.get("status") == "abstained":
            st.warning("🛑 Agent abstained — see summary below.")
        _render_clip_cards(data.get("response", {}))

    with sidebar_trace_slot.container():
        _render_trace(st.session_state.last_trace or data.get("trace", []))

    with inspector_slot.container():
        _render_candidates_table(data.get("candidates", []))

    with plan_slot.container():
        st.json(data.get("query_plan") or {})
else:
    with main_area:
        st.info("Click a demo chip or type a question above to get started.")
