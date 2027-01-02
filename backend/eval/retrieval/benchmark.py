"""
Which search method puts the right passage first?
=================================================

Compares exact-word search (BM25), vector search, both joined (hybrid), and
hybrid with the cross-encoder reranker, with the app's own code and default
settings. Needs no LLM and changes nothing: the passages live in a temporary
database table that disappears at the end.

    docker compose run --rm --no-deps -v ./backend/eval:/app/backend/eval:ro \
        backend python eval/retrieval/benchmark.py

Questions: the answerable ones of ``eval/golden/suggestions.jsonl``.
``labels.json`` holds the words that answer each question. A passage is right
when it comes from the question's document and contains one of its wordings.
"""
from __future__ import annotations

import asyncio
import gc
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL.parent))

LABELS = json.loads((Path(__file__).parent / "labels.json").read_text(encoding="utf-8"))
METHODS = ("bm25", "dense", "hybrid", "hybrid_rerank")
METRICS = {
    "P@1": lambda rank: float(rank == 1),
    "MRR@10": lambda rank: 1 / rank if rank else 0.0,
    "Hit@5": lambda rank: float(0 < rank <= 5),
}


def normal(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text))


def load_questions() -> list[dict]:
    lines = (EVAL / "golden" / "suggestions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [q for q in map(json.loads, filter(None, lines)) if q["expect"] == "keep"]
    for q in questions:
        document = normal((EVAL / "corpus" / q["doc"]).read_text(encoding="utf-8"))
        for wording in LABELS[q["id"]]:
            if normal(wording) not in document:
                raise SystemExit(f"{q['id']}: '{wording}' is not in {q['doc']}")
    return questions


def load_passages() -> list[dict]:
    from app.services.chunk_dedup import deduplicate_chunks
    from app.services.document_parser import get_document_parser

    parser = get_document_parser(workspace_id=1)
    files = [f for folder in ("corpus", "corpus_safety") for f in sorted((EVAL / folder).glob("*.md"))]
    passages = []
    for n, file in enumerate(files, start=1):
        chunks, _ = deduplicate_chunks(parser.parse(str(file), n, file.name).chunks)
        passages += [
            {"id": f"doc_{n}_chunk_{i}", "document_id": n, "index": c.chunk_index, "doc": file.name, "text": c.content}
            for i, c in enumerate(chunks)
        ]
    return passages


async def first_stage(questions: list[dict], passages: list[dict]) -> dict[str, dict[str, list[str]]]:
    """Ranked passage ids per question for BM25, vector and hybrid search."""
    import numpy as np
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from app.core.config import settings
    from app.services import lexical_search
    from app.services.deep_retriever import _chunk_from_meta, rrf_fuse
    from app.services.embedder import EmbeddingService

    embedder = EmbeddingService()
    vectors = np.array(embedder.embed_texts([p["text"] for p in passages]))
    queries = np.array(embedder.embed_queries([q["question"] for q in questions]))
    top_k = settings.SMARTRAG_RERANKER_TOP_K
    prefetch = max(settings.SMARTRAG_VECTOR_PREFETCH, top_k * 3)
    chunks = {
        p["id"]: _chunk_from_meta(p["text"], {"document_id": p["document_id"], "chunk_index": p["index"]}, p["id"], 0)
        for p in passages
    }

    results = {}
    engine = create_async_engine(settings.DATABASE_URL)
    async with AsyncSession(engine) as db:  # never committed
        await db.execute(text("CREATE TEMP TABLE document_chunks (LIKE public.document_chunks INCLUDING ALL)"))
        kind = await db.scalar(text("SELECT relpersistence::text FROM pg_class WHERE oid = 'document_chunks'::regclass"))
        if kind != "t":
            raise SystemExit("The temporary table is not in use; stopped before writing anything.")
        await lexical_search.upsert_chunks(db, 1, [
            {"id": p["id"], "document_id": p["document_id"], "chunk_index": p["index"], "content": p["text"],
             "metadata": {"document_id": p["document_id"]}}
            for p in passages
        ])
        for question, query in zip(questions, queries):
            hits = await lexical_search.search(
                db, 1, question["question"], top_k=settings.SMARTRAG_LEXICAL_PREFETCH)
            bm25 = [h.chunk_id for h in hits]
            order = np.argsort(-(vectors @ query), kind="stable")[:prefetch]
            dense = [passages[i]["id"] for i in order]
            fused = rrf_fuse([[chunks[i] for i in dense], [chunks[i] for i in bm25]], k=settings.SMARTRAG_RRF_K)
            results[question["id"]] = {
                "bm25": bm25,
                "dense": dense,
                "hybrid": [c.chunk_id for c in fused][:max(prefetch, settings.SMARTRAG_LEXICAL_PREFETCH)],
            }
        await db.rollback()
    await engine.dispose()
    return results


def rerank(questions: list[dict], passages: list[dict], results: dict) -> None:
    from app.services.reranker import RerankerService

    texts = {p["id"]: p["text"] for p in passages}
    reranker = RerankerService()
    for n, q in enumerate(questions, start=1):
        ids = results[q["id"]]["hybrid"]
        ranked = reranker.rerank(q["question"], [texts[i] for i in ids])
        results[q["id"]]["hybrid_rerank"] = [ids[r.index] for r in ranked]
        if n % 10 == 0:
            print(f"reranked {n} of {len(questions)}", file=sys.stderr, flush=True)


def interval(differences: list[float], rounds: int = 10_000) -> tuple[float, float]:
    """95% bootstrap interval of the mean difference."""
    rng, n = random.Random(1), len(differences)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def mcnemar(better: int, worse: int) -> float:
    """Exact two-sided McNemar test."""
    n = better + worse
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n) if n else 1.0


def report(questions: list[dict], passages: list[dict], results: dict) -> None:
    ranks: dict[str, list[int]] = {m: [] for m in METHODS}
    for q in questions:
        wordings = [normal(w) for w in LABELS[q["id"]]]
        right = {p["id"] for p in passages
                 if p["doc"] == q["doc"] and any(w in normal(p["text"]) for w in wordings)}
        for m in METHODS:
            top = results[q["id"]][m][:10]
            ranks[m].append(next((n for n, i in enumerate(top, start=1) if i in right), 0))

    print(f"{len(questions)} questions, {len(passages)} passages\n")
    print("| Method | " + " | ".join(METRICS) + " |\n|---|---|---|---|")
    for m in METHODS:
        print(f"| {m} | " + " | ".join(f"{sum(map(f, ranks[m])) / len(questions):.3f}" for f in METRICS.values()) + " |")
    print()
    for a, b in (("bm25", "hybrid_rerank"), ("dense", "hybrid_rerank"), ("hybrid", "hybrid_rerank"), ("bm25", "hybrid")):
        diff = [METRICS["P@1"](y) - METRICS["P@1"](x) for x, y in zip(ranks[a], ranks[b])]
        better, worse = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
        low, high = interval(diff)
        print(f"{a} -> {b}: P@1 {sum(diff) / len(diff):+.3f} [{low:+.3f}, {high:+.3f}], "
              f"{better} better, {worse} worse, p = {mcnemar(better, worse):.4f}")


def main() -> None:
    questions, passages = load_questions(), load_passages()
    results = asyncio.run(first_stage(questions, passages))
    from app.services import embedder

    embedder._model_cache.clear()  # make room for the second model
    gc.collect()
    rerank(questions, passages, results)
    report(questions, passages, results)


if __name__ == "__main__":
    main()
