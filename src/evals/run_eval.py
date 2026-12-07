"""Benchmark three retrieval configurations on the golden dataset.

Configurations
--------------
1. **naive_vector**  — dense-only search, top-5 (no reranker, no agent)
2. **hybrid_rerank** — RRF hybrid + cross-encoder rerank, top-5
3. **crag**          — full LangGraph CRAG agent (parse -> retrieve -> grade ->
                        rewrite (≤2) -> synthesize / abstain)

Metrics
-------
- **Hit@5**: ground-truth `video_id` appears among the top-5 returned clips.
- **Timestamp Window Hit@5**: at least one returned clip from the correct video
  overlaps the ground-truth `[start_seconds, end_seconds]` window.
- **MRR@5**: 1/rank of the first correct video, 0 if missing.
- **Abstention Accuracy** (CRAG only): correctly abstains on out-of-scope rows.

Run:
    python -m src.evals.run_eval
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.agent.graph import get_compiled_graph
from src.config import PROJECT_ROOT
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.reranker import rerank
from src.schemas import ScoredChunk

logger = logging.getLogger("secondbrain.evals")


@dataclass
class GoldenRow:
    id: str
    question: str
    expected_video_id: Optional[str]  # None for out-of-scope rows
    expected_start: Optional[int]
    expected_end: Optional[int]
    out_of_scope: bool = False


@dataclass
class EvalResult:
    strategy: str
    hits_at_5: float
    window_hits_at_5: float
    mrr_at_5: float
    abstention_accuracy: Optional[float]
    n: int
    per_row: list[dict]


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _hit(expected_vid: Optional[str], results_vids: list[str]) -> int:
    if expected_vid is None:
        return 0
    return int(expected_vid in results_vids)


def _window_hit(row: GoldenRow, results: list[dict]) -> int:
    if not row.expected_video_id or row.expected_start is None or row.expected_end is None:
        return 0
    for r in results:
        if r["video_id"] != row.expected_video_id:
            continue
        if r["end_seconds"] >= row.expected_start and r["start_seconds"] <= row.expected_end:
            return 1
    return 0


def _mrr(expected_vid: Optional[str], results_vids: list[str]) -> float:
    if not expected_vid:
        return 0.0
    for i, v in enumerate(results_vids, start=1):
        if v == expected_vid:
            return 1.0 / i
    return 0.0


# ---------------------------------------------------------------------------
# Strategy runners
# ---------------------------------------------------------------------------

def _chunks_to_results(cs: Iterable[ScoredChunk]) -> list[dict]:
    return [
        {
            "video_id": c.chunk.video_id,
            "episode_title": c.chunk.episode_title,
            "start_seconds": c.chunk.start_seconds,
            "end_seconds": c.chunk.end_seconds,
            "deep_link": c.chunk.deep_link,
            "rrf_score": c.rrf_score,
            "rerank_score": c.rerank_score,
        }
        for c in cs
    ]


def run_naive(row: GoldenRow, retriever: HybridRetriever) -> dict:
    hits = retriever.dense_only(row.question, top_k=5)
    results = _chunks_to_results(hits)
    return {
        "results": results,
        "abstained": False,
    }


def run_hybrid_rerank(row: GoldenRow, retriever: HybridRetriever) -> dict:
    hits = retriever.search(row.question)
    reranked = rerank(row.question, hits, top_k=5)
    return {"results": _chunks_to_results(reranked), "abstained": False}


async def run_crag(row: GoldenRow) -> dict:
    graph = get_compiled_graph()
    final = await graph.ainvoke({"user_query": row.question, "trace": []})
    cards = (final.get("response").recommended_clips if final.get("response") else []) or []
    # Map cards back by deep_link to the scored candidates for video_id/start_seconds.
    candidates = final.get("candidates") or []
    by_link = {c.chunk.deep_link: c for c in candidates}
    results = []
    for card in cards:
        c = by_link.get(card.deep_link)
        if c is None:
            # Model synthesised a link not in candidates — skip.
            continue
        results.append({
            "video_id": c.chunk.video_id,
            "episode_title": c.chunk.episode_title,
            "start_seconds": c.chunk.start_seconds,
            "end_seconds": c.chunk.end_seconds,
            "deep_link": c.chunk.deep_link,
            "rrf_score": c.rrf_score,
            "rerank_score": c.rerank_score,
        })
    return {"results": results, "abstained": bool(final.get("abstained"))}


# ---------------------------------------------------------------------------
# Eval loop
# ---------------------------------------------------------------------------

def _score_strategy(name: str, per_row: list[dict]) -> EvalResult:
    scored = [r for r in per_row if not r["row"].out_of_scope]
    oos = [r for r in per_row if r["row"].out_of_scope]

    hits = [r["hit"] for r in scored]
    window_hits = [r["window_hit"] for r in scored]
    mrrs = [r["mrr"] for r in scored]

    abst = None
    if oos:
        abst = sum(1 for r in oos if r.get("abstained")) / len(oos)

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return EvalResult(
        strategy=name,
        hits_at_5=_mean(hits),
        window_hits_at_5=_mean(window_hits),
        mrr_at_5=_mean(mrrs),
        abstention_accuracy=abst,
        n=len(scored),
        per_row=per_row,
    )


def _load_golden(path: Path) -> list[GoldenRow]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows: list[GoldenRow] = []
    for r in raw:
        rows.append(
            GoldenRow(
                id=r["id"],
                question=r["question"],
                expected_video_id=r.get("expected_video_id"),
                expected_start=r.get("expected_start_seconds"),
                expected_end=r.get("expected_end_seconds"),
                out_of_scope=bool(r.get("out_of_scope", False)),
            )
        )
    return rows


def run(golden_path: Path, output_path: Path, strategies: list[str]) -> dict:
    rows = _load_golden(golden_path)
    retriever = HybridRetriever()
    results: dict[str, EvalResult] = {}

    for strat in strategies:
        logger.info("running strategy: %s", strat)
        per_row = []
        for row in rows:
            try:
                if strat == "naive_vector":
                    out = run_naive(row, retriever)
                elif strat == "hybrid_rerank":
                    out = run_hybrid_rerank(row, retriever)
                elif strat == "crag":
                    out = asyncio.run(run_crag(row))
                else:
                    raise ValueError(f"unknown strategy {strat}")
            except Exception as e:  # noqa: BLE001
                logger.warning("row %s failed on %s: %s", row.id, strat, e)
                out = {"results": [], "abstained": False, "error": str(e)}

            vids = [r["video_id"] for r in out["results"]]
            per_row.append(
                {
                    "row": row,
                    "strategy": strat,
                    "hit": _hit(row.expected_video_id, vids),
                    "window_hit": _window_hit(row, out["results"]),
                    "mrr": _mrr(row.expected_video_id, vids),
                    "abstained": out.get("abstained", False),
                    "results": out["results"],
                }
            )
        results[strat] = _score_strategy(strat, per_row)

    # Write a JSON report (per-row for inspection).
    report = {
        "summary": {
            name: {
                "n": r.n,
                "hit@5": round(r.hits_at_5, 4),
                "window_hit@5": round(r.window_hits_at_5, 4),
                "mrr@5": round(r.mrr_at_5, 4),
                "abstention_accuracy": (
                    None if r.abstention_accuracy is None else round(r.abstention_accuracy, 4)
                ),
            }
            for name, r in results.items()
        },
        "per_row": {
            name: [
                {
                    "id": pr["row"].id,
                    "question": pr["row"].question,
                    "out_of_scope": pr["row"].out_of_scope,
                    "hit": pr["hit"],
                    "window_hit": pr["window_hit"],
                    "mrr": pr["mrr"],
                    "abstained": pr["abstained"],
                    "top_results": pr["results"][:5],
                }
                for pr in r.per_row
            ]
            for name, r in results.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    _print_summary(report["summary"])
    return report


def _print_summary(summary: dict) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="SecondBrain — Retrieval Benchmark")
        table.add_column("Strategy", style="bold cyan")
        table.add_column("n", justify="right")
        table.add_column("Hit@5", justify="right")
        table.add_column("Window-Hit@5", justify="right")
        table.add_column("MRR@5", justify="right")
        table.add_column("Abstain-Acc", justify="right")
        for name, m in summary.items():
            table.add_row(
                name,
                str(m["n"]),
                f"{m['hit@5']:.3f}",
                f"{m['window_hit@5']:.3f}",
                f"{m['mrr@5']:.3f}",
                "—" if m["abstention_accuracy"] is None else f"{m['abstention_accuracy']:.3f}",
            )
        console.print(table)
    except Exception:  # noqa: BLE001
        print(json.dumps(summary, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s  %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(PROJECT_ROOT / "data" / "golden_dataset.json"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "eval_report.json"))
    ap.add_argument(
        "--strategies",
        nargs="+",
        default=["naive_vector", "hybrid_rerank", "crag"],
        choices=["naive_vector", "hybrid_rerank", "crag"],
    )
    args = ap.parse_args()
    run(Path(args.golden), Path(args.out), args.strategies)


if __name__ == "__main__":
    main()
