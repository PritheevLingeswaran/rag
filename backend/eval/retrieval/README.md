# Which search method puts the right passage first?

Exact-word search, vector search, both joined, and both joined with the reranker, compared on the same 101 questions.

| Method | P@1 | MRR@10 | Hit@5 |
|---|---|---|---|
| BM25 (exact words) | 0.911 | 0.952 | 1.000 |
| Dense (`bge-m3`) | 0.822 | 0.874 | 0.950 |
| Hybrid (both, Reciprocal Rank Fusion) | 0.851 | 0.913 | 0.990 |
| Hybrid + small reranker (`mmarco-mMiniLMv2-L12`, set in `.env.example`) | 0.911 | 0.942 | 0.990 |
| **Hybrid + large reranker** (`bge-reranker-v2-m3`, slower) | **0.931** | **0.964** | **1.000** |

P@1 is how often the right passage comes first.

- **Both rerankers help hybrid search.** Small: P@1 +0.059, 95% interval +0.020 to +0.109, p = 0.03 (6 questions better, 0 worse). Large: +0.079, +0.020 to +0.139, p = 0.02 (9 better, 1 worse).
- **Neither is proven better than BM25 here.** Large against BM25: +0.020, -0.030 to +0.069, p = 0.69. Small: no difference.

## How it was measured

- **Questions:** the 101 answerable ones in [`suggestions.jsonl`](../golden/suggestions.jsonl), 67 in English and 34 in Vietnamese. None was left out.
- **Documents:** the 9 made-up ones in `corpus` and `corpus_safety`, cut by the app into 50 passages.
- **Right passage:** it comes from the question's document and contains the words that answer it ([`labels.json`](labels.json)). The labels were written before the first run.
- **Settings:** the app's own code with the values of `.env.example`. Nothing was tuned.

## Limits

- The document set is very small, and many questions repeat words from the documents, which favours BM25. Larger collections can behave differently.
- The labels were drafted with AI help.
- The knowledge graph and query rewriting need an LLM and are not part of this test. The online demo has no reranker, so these numbers are for the full version.

## Run it

Start the app once first, so that the models and the database exist. It needs 10 to 20 minutes on a laptop, no API key, and changes nothing in the app.

```bash
docker compose run --rm --no-deps -v ./backend/eval:/app/backend/eval:ro backend python eval/retrieval/benchmark.py
```

It uses the reranker from your `.env`. For the large one, add `-e SMARTRAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3` before `backend`.
